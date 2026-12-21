"""Several LoRA runs through one copy of a frozen denoiser, in lockstep.

Each run's forward pass runs on its own thread, but only one thread runs at a time: a run
holds the turn until it has passed a block (``passed``, called by each streamed block), then the
next run passes the same block. So a block is loaded once a step for all runs, and each run's
math is the math it would do alone: the same tensors, the same operations, in the same order.
``Lockstep(n, on_turn)``: ``on_turn(i)`` puts run ``i``'s adapter in the model when its turn
begins.
"""

from __future__ import annotations

import threading

_LOCAL = threading.local()


def passed():
    """A run in lockstep passed a block: hand the turn on and wait for the next one."""
    step = getattr(_LOCAL, "step", None)
    if step is not None:
        step._hand_on(_LOCAL.index)


class Lockstep:
    def __init__(self, n, on_turn):
        self.n, self.on_turn = n, on_turn
        self._cond = threading.Condition()
        self._turn = 0
        self._done = set()

    def _next(self, index):
        for k in range(1, self.n + 1):
            j = (index + k) % self.n
            if j not in self._done:
                return j
        return None

    def _wait(self, index):  # holding the condition
        self._cond.wait_for(lambda: self._turn == index)
        self.on_turn(index)

    def _hand_on(self, index):
        with self._cond:
            nxt = self._next(index)
            if nxt == index:
                return
            self._turn = nxt
            self._cond.notify_all()
            self._wait(index)

    def run(self, calls, device=None):
        """Call ``calls[i]()`` for every run in lockstep; their results in order. The first
        error is raised once every run has stopped."""
        import torch

        results, errors = [None] * self.n, [None] * self.n
        grad = torch.is_grad_enabled()

        def work(index):
            _LOCAL.step, _LOCAL.index = self, index
            try:
                if device is not None and device.type == "cuda":
                    torch.cuda.set_device(device.index or 0)
                with self._cond:
                    self._wait(index)
                with torch.set_grad_enabled(grad):
                    results[index] = calls[index]()
            except BaseException as exc:  # noqa: BLE001 -- raised on the caller's thread
                errors[index] = exc
            finally:
                _LOCAL.step = None
                with self._cond:
                    self._done.add(index)
                    nxt = self._next(index)
                    if nxt is not None:
                        self._turn = nxt
                    self._cond.notify_all()

        threads = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(self.n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self._done, self._turn = set(), 0
        for exc in errors:
            if exc is not None:
                raise exc
        return results

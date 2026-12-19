"""A media run's resume point (``checkpoint_every``): beside its output, every N steps, the step,
the adapter, the optimizer and every random state the loop draws from, so running the same
command again continues bit for bit. It is removed once the run is published."""

from __future__ import annotations

import random
from pathlib import Path

import torch

from poros.core.errors import PorosConfigError


def stamped(rows):
    """Each row's asset path, caption or text, and the asset's size and modification time: a
    file replaced at the same path no longer matches the resume point."""
    return [[str(a), c, *_stamp(a)] for a, c in rows]


def _stamp(path):
    try:
        st = Path(path).stat()
    except OSError:
        return [None, None]
    return [st.st_size, st.st_mtime_ns]


class Resume:
    def __init__(self, output, identity, every):
        output = Path(output)
        self.path = output.with_name(f".{output.name}.resume.pt")
        self.identity, self.every = identity, every

    def load(self):
        """The saved point (its random states restored), or None."""
        if not self.path.exists():
            return None
        point = torch.load(self.path, weights_only=True)
        if point["identity"] != self.identity:
            raise PorosConfigError(f"{self.path} belongs to a run with other settings or data. "
                                   "Delete it, or choose another output.")
        _restore(point["rng"])
        return point

    def due(self, step):
        return bool(self.every) and (step + 1) % self.every == 0

    def save(self, step, **state):
        tmp = self.path.with_suffix(".tmp")
        torch.save({"identity": self.identity, "step": step + 1, "rng": _rng(), **state}, tmp)
        tmp.replace(self.path)

    def clear(self):
        self.path.unlink(missing_ok=True)


def _rng():
    import numpy as np

    _, keys, pos, gauss, cached = np.random.get_state()
    return {"torch": torch.get_rng_state(), "python": random.getstate(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
            "mps": torch.mps.get_rng_state() if torch.backends.mps.is_available() else None,
            "numpy": [torch.from_numpy(keys.astype("int64")), int(pos), int(gauss), float(cached)]}


def _restore(state):
    import numpy as np

    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
    if state["mps"] is not None:
        torch.mps.set_rng_state(state["mps"])
    keys, pos, gauss, cached = state["numpy"]
    np.random.set_state(("MT19937", keys.numpy().astype("uint32"), pos, gauss, cached))

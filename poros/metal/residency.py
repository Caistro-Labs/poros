"""``UnifiedBlockManager``: one pool, so a block is one layer, and loading it moves a pointer."""

from __future__ import annotations

from poros.core.residency import BlockManager
from poros.metal.nf4 import Nf4Linear


class UnifiedBlockManager(BlockManager):
    """Points a layer's linears at bytes ``model.poros_source`` holds, and reads the next ahead.

    The read order is known, so it is written down: a microstep goes up the layers and back down,
    or, for a decoder that runs some layers more than once a forward, through its visits and back
    (``follow``).
    """

    def __init__(self, model, **kwargs):
        super().__init__(model, **kwargs)
        self.source = model.poros_source
        self._linears = [
            [m for m in layer.modules() if isinstance(m, Nf4Linear)]
            for _, layer in self.transformer_layers
        ]
        self._order = [*range(self.num_layers), *reversed(range(self.num_layers))]
        self._at = -1
        self.at_first_use = None  # what a run does once, before its first block (poros.metal.keep)

    def offload_all_to_cpu(self) -> None:
        pass

    def follow(self, visits: list[int]) -> None:
        """A forward that reads ``visits`` in that order, a layer once per visit (a looped
        decoder's schedule): a microstep reads them so, then in reverse. Only what is read ahead
        changes, never which bytes a layer computes with."""
        self._order = [*visits, *reversed(visits)]
        self._at = -1

    def _next_read(self, block_id: int) -> int:
        self._at = (self._at + 1) % len(self._order)
        if self._order[self._at] != block_id:  # off the schedule, as an evaluation is: back on it
            self._at = self._order.index(block_id)  # up and down: block_id itself
        ahead, kept = 1, getattr(self.source, "kept", None)
        # past the layers the source keeps (FileLayers.keep), which no read brings: none kept,
        # the next in order
        while kept and ahead < len(self._order) and (
                self._order[(self._at + ahead) % len(self._order)] in kept):
            ahead += 1
        return self._order[(self._at + ahead) % len(self._order)]

    def keep(self, layers: list[int]) -> list[int]:
        """Hold ``layers`` on the device for the whole run where the source can (the SSD store's
        ``FileLayers.keep``); returns those it holds. Only where bytes come from changes."""
        keep = getattr(self.source, "keep", None)
        if keep is None or not layers:
            return []
        return keep(list(layers))

    def load_block_for_inference(self, block_id, device=None, stream=None) -> None:
        if self.at_first_use is not None:
            first, self.at_first_use = self.at_first_use, None
            first()
        slab = self.source.acquire(block_id)
        for linear in self._linears[block_id]:
            linear.slab = slab
        self.source.prefetch(self._next_read(block_id))

    def release_block(self, block_id: int) -> None:
        for linear in self._linears[block_id]:
            linear.slab = None

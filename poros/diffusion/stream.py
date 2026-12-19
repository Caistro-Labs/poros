"""Stage frozen media blocks in native forward order while adapters remain trainable."""

from __future__ import annotations

from contextlib import contextmanager

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from poros.core.residency import BlockManager, resident_block_ids
from poros.diffusion.multirun import passed


def _ancestors(path):
    while "." in path:
        path = path.rsplit(".", 1)[0]
        yield path


def denoiser_blocks(model):
    """A denoiser's blocks in forward order: (dotted name, module)."""
    decoder = getattr(getattr(model, "model", None), "decoder", None)
    if isinstance(getattr(decoder, "layers", None), nn.ModuleList):
        return [(f"model.decoder.layers.{i}", layer) for i, layer in enumerate(decoder.layers)]

    if isinstance(getattr(model, "transformer_blocks", None), nn.ModuleList):
        # FLUX.2 runs its joint image/text blocks first, then its single-stream stack.
        stacks = ["transformer_blocks"]
        if isinstance(getattr(model, "single_transformer_blocks", None), nn.ModuleList):
            stacks.append("single_transformer_blocks")
    elif isinstance(getattr(model, "blocks", None), nn.ModuleList):
        stacks = ["blocks"]  # Wan video
    else:
        return [
            *((f"down_blocks.{i}", m) for i, m in enumerate(model.down_blocks)),
            ("mid_block", model.mid_block),
            *((f"up_blocks.{i}", m) for i, m in enumerate(model.up_blocks)),
        ]
    return [
        (f"{name}.{i}", block)
        for name in stacks
        for i, block in enumerate(getattr(model, name))
    ]


class _Stages(BlockManager):
    def __init__(self, model, *, block_paths=None, **kwargs):
        self.block_paths = block_paths
        super().__init__(model, **kwargs)

    def _explicit_layers(self):
        paths = self.block_paths
        selected = set(paths)
        if not paths or len(selected) != len(paths):
            raise ValueError("Give one or more distinct block paths")
        layers = []
        for path in paths:
            if not isinstance(path, str) or not path or any(
                parent in selected for parent in _ancestors(path)
            ):
                raise ValueError(f"Block paths must be non-empty and disjoint: {path!r}")
            try:
                stage = self.model.get_submodule(path)
            except AttributeError as exc:
                raise ValueError(f"Unknown block path: {path!r}") from exc
            if not any(not p.requires_grad for p in stage.parameters()):
                raise ValueError(f"Freeze the base weights of {path!r} before streaming")
            layers.append((path, stage))
        # A frozen parameter parked by one block must never empty storage used by another
        # module. Check all names, including aliases outside the chosen blocks, before mutation.
        storage = {}
        for name, param in self.model.named_parameters(remove_duplicate=False):
            if param.device.type != "cpu":
                raise ValueError("Start custom block streaming with model parameters on CPU")
            if not param.numel():
                continue
            managed = not param.requires_grad and any(p in selected for p in _ancestors(name))
            ptr = param.untyped_storage().data_ptr()
            if ptr in storage and (managed or storage[ptr]):
                raise ValueError(f"Shared frozen parameter storage at {name!r} cannot be streamed")
            storage[ptr] = managed
        return layers

    # -- the block engine: load on entry, copy ahead on a side stream, release after the runs --

    def start(self, device, prefetch, runs):
        if prefetch < 0 or runs < 1:
            raise ValueError("prefetch must be 0 or more and runs 1 or more")
        self.ahead = prefetch if device.type == "cuda" else 0  # host memory needs no copy
        self.runs = runs
        self._side = torch.cuda.Stream(device) if self.ahead else None
        self._pending = set()  # blocks whose copy the side stream holds
        self._passes = {}
        self._last, self._way = None, 1
        self.saved = None  # a probe's {block: activation bytes} (poros.diffusion.plan)

    def stop(self):
        if self._side is not None:
            torch.cuda.current_stream(self._side.device).wait_stream(self._side)
        self._pending = set()

    def enter(self, index, device, dtype):
        """Block ``index`` is on ``device`` (waiting for its read-ahead), and the next
        ``ahead`` blocks in the direction of travel start their copies."""
        if index in self._pending:
            torch.cuda.current_stream(device).wait_stream(self._side)
            self._pending.clear()  # the wait covers every copy queued before it
        self.load_block_for_inference(index, device, dtype=dtype)
        last, n = self._last, self.num_blocks
        # forward climbs, backward descends: after the last block, the next one is below it
        way = -1 if index == n - 1 else 1 if index == 0 and last in (0, None) else (
            self._way if last == index else (1 if index > last else -1))
        self._last, self._way = index, way
        nxt = index
        for _ in range(self.ahead):
            nxt += way
            while 0 <= nxt < n and nxt in self.resident_block_ids:
                nxt += way
            if not 0 <= nxt < n:
                break
            if not self.is_block_loaded(nxt, device):
                self.load_block_for_inference(nxt, device, self._side, dtype=dtype)
                self._pending.add(nxt)

    def leave(self, index):
        """A run passed block ``index``: once every run in lockstep has, it is released."""
        count = self._passes.get(index, 0) + 1
        self._passes[index] = count % self.runs
        if not self._passes[index]:
            self.release_block(index)

    def _discover_layers(self):
        if self.block_paths is not None:
            return self._explicit_layers()
        return denoiser_blocks(self.model)


class _Window(nn.Module):
    def __init__(self, stage, manager, index, device, stage_dtype):
        super().__init__()
        self.stage = stage
        self.manager = manager
        self.index = index
        self.device = device
        self.stage_dtype = stage_dtype

    def __getattr__(self, name):
        # Diffusers inspects stage attributes such as resnets and has_cross_attention.
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("stage"), name)

    def _run(self, trainable, *args, **kwargs):
        try:
            self.manager.enter(self.index, self.device, self.stage_dtype)
            # A rematerialized convolution can save its frozen weight for backward. Give it
            # a view of this load's storage: release_block empties the Parameter object.
            frozen = {
                name: p.detach() for name, p in self.stage.named_parameters() if not p.requires_grad
            }
            seen = self.manager.saved
            if seen is None or not torch.is_grad_enabled():
                return torch.func.functional_call(self.stage, {**frozen, **trainable}, args,
                                                  kwargs)
            before = torch.cuda.memory_allocated(self.device)
            out = torch.func.functional_call(self.stage, {**frozen, **trainable}, args, kwargs)
            # what this block holds for backward (its recompute's, the larger of the two calls)
            seen[self.index] = max(seen.get(self.index, 0),
                                   torch.cuda.memory_allocated(self.device) - before)
            return out
        finally:
            self.manager.leave(self.index)

    def forward(self, *args, **kwargs):
        # The adapter tensors in place now: a recompute in backward uses the same ones, whichever
        # run's (poros.diffusion.multirun) the module holds by then.
        trainable = {n: p for n, p in self.stage.named_parameters() if p.requires_grad}
        try:
            if torch.is_grad_enabled():
                return checkpoint(self._run, trainable, *args, use_reentrant=False, **kwargs)
            return self._run(trainable, *args, **kwargs)
        finally:
            passed()  # several runs in lockstep: the next run's turn through this block


@contextmanager
def execution(unet, device, streamed, *, stage_dtype=None, resident_modules=(), resident_blocks=0,
              block_paths=None, prefetch=1, runs=1, store=None):
    """Optionally cast frozen weights on each streamed load, retaining their host storage dtype.

    One block engine: ``resident_blocks`` blocks stay on the device after their first load
    (all of them: resident), the rest stream from page-locked host memory, ``prefetch`` blocks
    ahead copied on a side stream while the current one computes. ``runs`` runs in lockstep
    pass each block before it is released (poros.diffusion.multirun). With an
    SSD ``store`` (poros.sss.dense, bound to the blocks' frozen weights), blocks are read from it
    instead of host memory, and they stay there after the context."""
    if device.type == "cuda" and device.index is None:  # loaded tensors report their index
        device = torch.device("cuda", torch.cuda.current_device())
    if not streamed:
        unet.to(device)
        yield None
        return

    def managed(name, parameter):
        return not parameter.requires_grad and not any(
            part in resident_modules for part in name.split(".")
        )

    manager = _Stages(
        unet,
        block_paths=block_paths,
        block_size=1,
        freeze_embeddings=False,
        freeze_lm_head=False,
        managed_parameter_filter=managed,
        train_managed_parameters=False,
    )
    # Park the base before moving adapters, buffers and the small boundary layers.
    if not 0 <= resident_blocks <= manager.num_blocks:
        raise ValueError(f"resident_blocks must be between 0 and {manager.num_blocks}")
    if store is not None:
        manager.attach_store(store)
    manager.offload_all_to_cpu()
    if device.type == "cuda":
        if resident_blocks < manager.num_blocks:  # kept blocks copy up once: no need
            _lock_host_copies(manager)
        if all(t.dtype == stage_dtype for store in manager._cpu_weight_store.values()
               for t in store.values() if t.is_floating_point()):
            stage_dtype = None  # already the stage precision: a block crosses in one copy
    resident = set(resident_block_ids(manager.num_blocks, resident_blocks))
    # Keep these blocks at their transfer precision after the first forward. The
    # immutable host mapping remains available for exact restoration at context exit.
    manager.resident_block_ids = resident
    manager.start(device, prefetch, runs)
    try:
        unet.to(device)
        for idx, (name, stage) in enumerate(manager.transformer_layers):
            unet.set_submodule(name, _Window(stage, manager, idx, device, stage_dtype))
        yield manager
    finally:
        manager.stop()
        manager.resident_block_ids = set()
        for idx in range(manager.num_blocks):
            manager.release_block(idx)
        for idx, (name, stage) in enumerate(manager.transformer_layers):
            unet.set_submodule(name, stage)
            if store is None:  # the host copies back in place; a store keeps its own
                manager.load_block_for_inference(idx, torch.device("cpu"))


def block_bytes(manager):
    """Each block's frozen bytes on the device: its host copies', or its SSD store slab's."""
    store = manager.ssd_store
    out = []
    for b in manager.blocks:
        host = manager._cpu_weight_store.get(b.block_id, {}).values()
        views = [] if store is None else [store.view(p)
                                          for p in manager.get_block_parameters(b.block_id)]
        out.append(sum(t.numel() * t.element_size() for t in host)
                   + sum(v.nbytes for v in views if v is not None))
    return out


def _lock_host_copies(manager):
    """Page-lock the host copies a model loaded in host memory kept (the block manager locks
    only the ones it copies off the device), so a block's copy to the GPU runs beside compute
    on the side stream. The same bytes. Only what the host can spare is locked (its available
    RAM less max(4 GiB, 15%), as poros.sss.pinning budgets it); the rest stays pageable."""
    from poros.sss.pinning import PinnedArena, _ram_budget

    stores = manager._cpu_weight_store.values()
    spare = _ram_budget()
    arena = PinnedArena(min(spare, sum(t.numel() * t.element_size() for store in stores
                                       for t in store.values() if not t.is_pinned())),
                        release_on_free=True)
    for store in stores:
        for name, t in store.items():
            nbytes = t.numel() * t.element_size()
            if not t.is_pinned() and nbytes <= spare:
                store[name] = arena.pin(t)
                spare -= nbytes


def placements(net, device, execution):
    """The placements to try in order. `auto` keeps the module on the card when its weights leave
    a quarter of the card free, else streams it; `resident` falls back only to
    gradient checkpointing."""
    if execution == "streamed":
        return ["streamed"]
    if execution == "resident" or device.type != "cuda":
        return ["resident", "checkpointed"]
    free, total = torch.cuda.mem_get_info(device)
    weights = sum(p.numel() * p.element_size() for p in net.parameters())
    return (["resident", "checkpointed"] if weights + total // 4 < free else []) + ["streamed"]


def _checkpointing(net, on):
    """Turn a Diffusers or Transformers module's gradient checkpointing on or off."""
    names = (("enable_gradient_checkpointing", "gradient_checkpointing_enable") if on else
             ("disable_gradient_checkpointing", "gradient_checkpointing_disable"))
    switch = next((getattr(net, n) for n in names if hasattr(net, n)), None)
    if switch is not None:
        switch()
    return switch is not None


def train_placed(net, device, execution_setting, body, context=None, order=None, **kwargs):
    """Run ``body(manager, updated)`` under the first placement that holds: an out-of-memory
    error before the first update (``updated`` still empty) moves to the next one. Returns the
    placement that ran and the body's result. ``context(net, device, streamed)`` replaces
    ``execution`` for a trainer that stages its own weights. ``order``: the placements to try,
    each (name, streamed, execution options), a memory plan's first (poros.diffusion.plan)."""
    if order is None:
        order = [(p, p == "streamed", {}) for p in placements(net, device, execution_setting)
                 if p != "checkpointed" or _checkpointing(net, False)]
    for i, (placement, streamed, extra) in enumerate(order):
        if placement == "checkpointed" and not streamed:
            _checkpointing(net, True)
        updated = []
        try:
            place = context or (lambda n, d, s: execution(n, d, s, **kwargs, **extra))
            with place(net, device, streamed) as manager:
                return placement, body(manager, updated)
        except torch.OutOfMemoryError:
            if updated or i == len(order) - 1:
                raise
        finally:
            _checkpointing(net, False)
        # Out of the handler, whose traceback held the failed attempt's activations; its
        # gradients go too, so the next placement's first update starts from none.
        for p in net.parameters():
            p.grad = None
        net.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)  # report the placement that runs

"""BlockManager: blockwise GPU residency, prefetch, and offload.

Partitions transformer layers into blocks, manages CPU/GPU residency,
async prefetch on dedicated CUDA streams, pinned memory, and offload.

INV-2: Cross-stream record_stream safety. When a block is loaded on a
non-default CUDA stream (prefetch path), every transferred tensor MUST
call tensor.record_stream(default_stream) so the caching allocator does
not reuse its storage while the default stream is still reading.

INV-5: Layer discovery handles nested / VLM layouts via the expanded
root and path candidates (delegated to core.arch_registry.discover_layers).
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn

from poros.sss.pinning import PinnedArena, pinned_size

logger = logging.getLogger(__name__)


def resident_block_ids(num_blocks: int, n: int) -> List[int]:
    """The ``n`` blocks kept on the device for a whole run, spread evenly so each streamed
    block's copy overlaps a resident block's compute."""
    n = min(int(n), num_blocks)
    return sorted({(k + 1) * num_blocks // n - 1 for k in range(n)}) if n > 0 else []


def resident_layer_names(model: nn.Module, block_size: int, n: int) -> List[str]:
    """Dotted names of the decoder layers in the ``n`` resident blocks of ``model`` (a
    loaded model or a loader's skeleton: the same discovery as ``BlockManager``)."""
    from poros.core.arch_registry import discover_named_layers

    names = [name for name, _ in discover_named_layers(model)]
    blocks = resident_block_ids(-(-len(names) // block_size), n)
    return [names[i] for b in blocks
            for i in range(b * block_size, min((b + 1) * block_size, len(names)))]


@dataclass
class BlockInfo:
    """Metadata for a single block of transformer layers."""

    block_id: int
    layer_indices: List[int]
    param_count: int
    weight_size_bytes: int
    module_names: List[str]
    is_frozen: bool = True


class BlockManager:
    """Partition a decoder stack into blocks and move blocks between CPU and GPU.

    The manager is intentionally conservative on CPU-only systems: pinned-memory
    transfers become regular CPU copies so that the same code path still works
    for correctness tests and smoke tests.

    Args:
        model: The full model (nn.Module).
        block_size: Number of transformer layers per block.
        freeze_embeddings: Freeze the embedding layer(s).
        freeze_lm_head: Freeze the LM head.
        managed_parameter_filter: Optional callable to filter which parameters
            are managed (offloaded). Signature: (full_name, param) -> bool.
        train_managed_parameters: Whether managed parameters should have
            requires_grad=True when activated on GPU.
    """

    def __init__(
        self,
        model: nn.Module,
        block_size: int = 4,
        freeze_embeddings: bool = True,
        freeze_lm_head: bool = True,
        managed_parameter_filter: Optional[Callable[[str, nn.Parameter], bool]] = None,
        train_managed_parameters: bool = True,
    ):
        self.model = model
        self.block_size = block_size
        self.freeze_embeddings = freeze_embeddings
        self.freeze_lm_head = freeze_lm_head
        self._pin_memory_enabled = torch.cuda.is_available()
        self._managed_parameter_filter = managed_parameter_filter
        self._train_managed_parameters = train_managed_parameters

        self.transformer_layers = self._discover_layers()
        self.num_layers = len(self.transformer_layers)

        self.blocks = self._partition_blocks()
        self.num_blocks = len(self.blocks)
        self.active_block_id: Optional[int] = None
        self._block_params: Dict[int, List[tuple]] = {}  # get_block_named_parameters' walks

        # Maps block_id -> full parameter name -> CPU tensor.
        self._cpu_weight_store: Dict[int, Dict[str, torch.Tensor]] = {}

        # store: ssd (poros.sss.dense): the frozen layers' bytes on an SSD, read a layer's slab
        # at a time; None: every block's host copy is in _cpu_weight_store.
        self.ssd_store: Optional[Any] = None
        # store: ssd: blocks whose disk reads a read-ahead load started, by the stream it named
        self._read_ahead: Dict[int, Any] = {}

        # Transfer metrics: total host-to-device bytes / copy calls issued by
        # block loads.
        self.h2d_bytes_total: int = 0
        self.h2d_copy_count: int = 0

        if self.freeze_embeddings:
            self._freeze_embeddings()
        if self.freeze_lm_head:
            self._freeze_lm_head()

        logger.info(
            "BlockManager initialized: %s layers -> %s blocks (block_size=%s)",
            self.num_layers,
            self.num_blocks,
            block_size,
        )

    def attach_store(self, store: Any) -> None:
        """Read the frozen tensors ``store`` holds (``poros.sss.dense.DenseStore``) from it, a
        layer's slab at a time, instead of from host copies. Every tensor it holds must be one
        this manager streams."""
        managed = {id(p) for b in self.blocks for p in self.get_block_parameters(b.block_id)}
        stray = store.bound() - managed
        if stray:
            raise RuntimeError(f"{len(stray)} tensors of the SSD store are not in a streamed block")
        self.ssd_store = store

    @property
    def pin_memory_enabled(self) -> bool:
        return self._pin_memory_enabled

    # ------------------------------------------------------------------
    # Layer discovery -- INV-5
    # ------------------------------------------------------------------

    def _discover_layers(self) -> List[Tuple[str, nn.Module]]:
        """Introspect the model to find the transformer layer stack.

        Delegates to the shared discovery in `arch_registry` (INV-5), so the
        root/path candidates -- including nested VLM layouts (Gemma/GPT-OSS) --
        live in exactly one place. Add a new layout there, not here.
        """
        from poros.core.arch_registry import discover_named_layers

        layers = discover_named_layers(self.model)
        logger.info("Found %s transformer layers", len(layers))
        return layers

    # ------------------------------------------------------------------
    # Partitioning
    # ------------------------------------------------------------------

    def _partition_blocks(self) -> List[BlockInfo]:
        blocks: List[BlockInfo] = []
        for block_id, start in enumerate(
            range(0, self.num_layers, self.block_size)
        ):
            end = min(start + self.block_size, self.num_layers)
            layer_slice = self.transformer_layers[start:end]
            managed_params = [
                param
                for layer_name, layer in layer_slice
                for _, param in self._managed_named_parameters(layer_name, layer)
            ]
            param_count = sum(param.numel() for param in managed_params)
            weight_bytes = sum(
                param.numel() * param.element_size() for param in managed_params
            )
            blocks.append(
                BlockInfo(
                    block_id=block_id,
                    layer_indices=list(range(start, end)),
                    param_count=param_count,
                    weight_size_bytes=weight_bytes,
                    module_names=[name for name, _ in layer_slice],
                )
            )
        return blocks

    # ------------------------------------------------------------------
    # Freezing
    # ------------------------------------------------------------------

    def _freeze_embeddings(self) -> None:
        embedding_attrs = [
            "model.embed_tokens",
            "gpt_neox.embed_in",
            "transformer.wte",
        ]
        for attr_path in embedding_attrs:
            try:
                module: Any = self.model
                for attr in attr_path.split("."):
                    module = getattr(module, attr)
                for param in module.parameters():
                    param.requires_grad = False
                logger.info("Froze embeddings at '%s'", attr_path)
                return
            except AttributeError:
                continue

    def _freeze_lm_head(self) -> None:
        head_attrs = ["lm_head", "embed_out"]
        for attr in head_attrs:
            try:
                module = getattr(self.model, attr)
                for param in module.parameters():
                    param.requires_grad = False
                logger.info("Froze LM head at '%s'", attr)
                return
            except AttributeError:
                continue

    # ------------------------------------------------------------------
    # Parameter helpers
    # ------------------------------------------------------------------

    def _block_layer_items(
        self, block_id: int
    ) -> List[Tuple[str, nn.Module]]:
        return [
            self.transformer_layers[i]
            for i in self.blocks[block_id].layer_indices
        ]

    def _managed_named_parameters(
        self,
        layer_name: str,
        layer: nn.Module,
    ) -> Iterator[Tuple[str, nn.Parameter]]:
        for param_name, param in layer.named_parameters(recurse=True):
            full_name = f"{layer_name}.{param_name}"
            if (
                self._managed_parameter_filter is not None
                and not self._managed_parameter_filter(full_name, param)
            ):
                continue
            yield full_name, param

    def get_block_modules(self, block_id: int) -> List[nn.Module]:
        return [layer for _, layer in self._block_layer_items(block_id)]

    def get_block_named_parameters(
        self, block_id: int
    ) -> Iterator[Tuple[str, nn.Parameter]]:
        """The block's managed parameters by fully qualified name. Its modules are walked once and
        again when a parameter found then is no longer its module's (a walk is some 170 modules,
        several times a block a pass)."""
        found = self._block_params.get(block_id)
        if found is None or any(owner.get(key) is not p for owner, key, _, p in found):
            owners = {id(p): (module._parameters, key)
                      for _, layer in self._block_layer_items(block_id)
                      for module in layer.modules() for key, p in module._parameters.items()}
            found = self._block_params[block_id] = [
                (*owners[id(p)], name, p) for layer_name, layer in self._block_layer_items(block_id)
                for name, p in self._managed_named_parameters(layer_name, layer)]
        return iter([(name, p) for _, _, name, p in found])

    def get_block_parameters(self, block_id: int) -> Iterator[nn.Parameter]:
        for _, param in self.get_block_named_parameters(block_id):
            yield param

    # ------------------------------------------------------------------
    # CPU buffer allocation
    # ------------------------------------------------------------------

    def _host_copy(self, tensor: torch.Tensor, arena: PinnedArena) -> torch.Tensor:
        """A host copy of a device tensor: page-locked from ``arena`` (slabs shared by many
        tensors, so torch's power-of-two rounding locks nothing extra) while the budget
        (poros.sss.pinning) allows, else pageable."""
        cpu_tensor = tensor.detach().to("cpu")
        if self._pin_memory_enabled:
            cpu_tensor = arena.pin(cpu_tensor)
            if arena.refused:
                self._pin_memory_enabled = False
                logger.warning(
                    "Pinned-memory allocation is unavailable in this environment; "
                    "falling back to regular CPU tensors."
                )
        return cpu_tensor

    # ------------------------------------------------------------------
    # Offload / activate / deactivate
    # ------------------------------------------------------------------

    def offload_all_to_cpu(self, keep: Tuple[int, ...] = ()) -> None:
        """Give every block a host store and release it from the device; blocks in
        ``keep`` (resident, see ``keep_resident``) are left where they are, with no host copy."""
        moving = [b.block_id for b in self.blocks if b.block_id not in keep]
        # release_on_free: the store lives as long as this manager; when it goes (the trainer
        # closed or dropped), its pages unlock and its grant returns to the budget
        arena = PinnedArena(sum(p.data.numel() * p.data.element_size() for b in moving
                                for _, p in self.get_block_named_parameters(b)
                                if p.data.device.type != "cpu"), release_on_free=True)
        for block_id in moving:
            self._offload_block(block_id, copy_back=True, arena=arena)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info(
            "Offloaded all %s blocks to CPU storage", self.num_blocks
        )

    def _offload_block(
        self, block_id: int, copy_back: bool = True, arena: Optional[PinnedArena] = None
    ) -> None:
        """Offload a block to CPU storage.

        When ``copy_back`` is False, we only release the device tensors and
        keep the already-saved CPU copy. This is useful after an asynchronous
        writeback has already been launched.
        """
        block_store = self._cpu_weight_store.setdefault(block_id, {})
        released_cuda_tensors = False
        if arena is None:
            arena = PinnedArena(sum(p.data.numel() * p.data.element_size()
                                    for _, p in self.get_block_named_parameters(block_id)
                                    if p.data.device.type != "cpu"), release_on_free=True)

        for full_name, param in self.get_block_named_parameters(block_id):
            tensor = param.data
            if tensor.numel() == 0:
                continue

            if copy_back:
                if tensor.device.type == "cpu":
                    block_store[full_name] = tensor.detach()
                else:
                    released_cuda_tensors = True
                    cpu_tensor = block_store.get(full_name)
                    if (
                        cpu_tensor is None
                        or cpu_tensor.shape != tensor.shape
                        or cpu_tensor.dtype != tensor.dtype
                    ):
                        block_store[full_name] = self._host_copy(tensor, arena)
                    else:
                        cpu_tensor.copy_(tensor.detach(), non_blocking=False)

            param.data = torch.empty(0, dtype=tensor.dtype, device="cpu")

        self.blocks[block_id].is_frozen = True
        if released_cuda_tensors and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def is_block_loaded(
        self,
        block_id: int,
        device: Optional[torch.device] = None,
    ) -> bool:
        params = list(self.get_block_parameters(block_id))
        if not params:
            return False
        if any(param.data.numel() == 0 for param in params):
            return False
        if device is None:
            return True
        return all(param.data.device == device for param in params)

    # ------------------------------------------------------------------
    # Inference loading with INV-2: cross-stream record_stream safety
    # ------------------------------------------------------------------

    def load_block_for_inference(
        self,
        block_id: int,
        device: torch.device = torch.device("cuda:0"),
        stream: Optional[torch.cuda.Stream] = None,
        *,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        """Load a frozen block to ``device`` for forward-only or frozen-gradient use.

        When ``stream`` is a non-default CUDA stream (prefetch path), the
        resulting tensor must be marked as consumed by the default stream via
        ``record_stream``. Otherwise the caching allocator only tracks
        ``stream``'s lifetime and may reuse the tensor's storage on a
        subsequent prefetch while the default stream is still reading from it,
        causing a silent data race that manifests as nondeterministic losses
        once prefetch and compute actually overlap.

        INV-2: This is the cross-stream safety invariant. Do not remove the
        record_stream call. An optional ``dtype`` casts the floating-point device copies; the
        frozen host weights keep their dtype and storage.

        With the SSD store (``attach_store``), a load on ``stream`` (read-ahead) only starts the
        block's disk reads and returns: the caller queues the current block's compute instead
        of waiting on the disk. The load that asks for the block (no ``stream``) then copies it
        on that stream, and the current stream waits for the copy. The same bytes, later.
        """
        if self.ssd_store is not None and stream is not None:
            keys = self._unread_slabs(block_id, device)
            if keys:
                self.ssd_store.prefetch(keys)
                self._read_ahead[block_id] = stream
                return
        ahead = self._read_ahead.pop(block_id, None) if stream is None else None
        if ahead is not None and device.type == "cuda" and torch.cuda.is_available():
            self._copy_block(block_id, device, ahead, dtype)  # asked for: copied on its stream
            torch.cuda.current_stream(device).wait_stream(ahead)
            return
        self._copy_block(block_id, device, stream, dtype)

    def _copy_block(self, block_id: int, device: torch.device,
                    stream: Optional[torch.cuda.Stream],
                    dtype: Optional[torch.dtype] = None) -> None:
        """``load_block_for_inference``'s copy: every frozen tensor of the block not on
        ``device`` yet, on ``stream`` where it is a CUDA stream (INV-2)."""
        block_store = self._cpu_weight_store.get(block_id, {})
        use_non_blocking = self._pin_memory_enabled and device.type == "cuda"
        use_stream_ctx = (
            stream is not None
            and device.type == "cuda"
            and torch.cuda.is_available()
        )
        ctx = torch.cuda.stream(stream) if use_stream_ctx else nullcontext()
        default_stream = (
            torch.cuda.default_stream(device) if use_stream_ctx else None
        )

        store = self.ssd_store
        slabs: Dict[Any, torch.Tensor] = {}  # store: ssd: this block's layer slabs, read once
        with ctx:
            named = list(self.get_block_named_parameters(block_id))
            spanned = (self._copy_spans(named, block_store, device, use_non_blocking,
                                        default_stream)
                       if store is None and dtype is None and use_non_blocking else set())
            for full_name, param in named:
                already_loaded = (
                    param.data.numel() > 0 and param.data.device == device
                    and (dtype is None or not param.is_floating_point() or param.dtype == dtype)
                )
                view = store.view(param) if store is not None and not already_loaded else None
                if view is not None:
                    slab = slabs.get(view.key)
                    if slab is None:
                        slab = slabs[view.key] = store.read(view.key, device)
                        if device.type == "cuda":
                            self.h2d_bytes_total += slab.numel()
                            self.h2d_copy_count += 1
                        if default_stream is not None:
                            slab.record_stream(default_stream)  # INV-2: the slab its views share
                    param.data = view.of(slab)
                    if dtype is not None and param.is_floating_point():
                        param.data = param.data.to(dtype)
                elif not already_loaded and full_name in block_store and id(param) not in spanned:
                    src = block_store[full_name]
                    new_tensor = src.to(
                        device, dtype=dtype if src.is_floating_point() else None,
                        non_blocking=use_non_blocking,
                    )
                    if device.type == "cuda":
                        self.h2d_bytes_total += (
                            src.numel() * src.element_size()
                        )
                        self.h2d_copy_count += 1
                    if default_stream is not None:
                        # INV-2: Tell the caching allocator that the default
                        # stream will also consume this tensor's storage, so
                        # it is not freed for reuse on ``stream`` until the
                        # default stream has caught up.
                        new_tensor.record_stream(default_stream)
                    param.data = new_tensor
                param.requires_grad = False

        self.blocks[block_id].is_frozen = True

    def _copy_spans(self, named, block_store, device, non_blocking, default_stream) -> set:
        """Copy a block's page-locked host tensors that lie back to back in one host storage
        (``PinnedArena`` carves a block's tensors one after another, ``ALIGN`` apart) with one copy
        per run into one device buffer, each parameter a view of its bytes: a block's dozen
        weights cross in one or two copies instead of a dozen, each with its own allocation and
        stream record. The same bytes land; only how many copies carry them changes. Returns the
        ids of the parameters loaded here (the rest go one by one)."""
        items = []
        for full_name, param in named:
            src = block_store.get(full_name)
            if (src is None or (param.data.numel() > 0 and param.data.device == device)
                    or src.numel() == 0 or not src.is_contiguous() or not src.is_pinned()):
                continue
            items.append((src.data_ptr(), src, param))
        items.sort(key=lambda it: it[0])
        runs: List[List[Any]] = []
        end = storage = None
        for ptr, src, param in items:
            here = src.untyped_storage().data_ptr()
            if (runs and here == storage and 0 <= ptr - end < PinnedArena.ALIGN
                    and (ptr - runs[-1][0][0]) % src.element_size() == 0):
                runs[-1].append((ptr, src, param))
            else:
                runs.append([(ptr, src, param)])
            end, storage = ptr + src.numel() * src.element_size(), here
        done: set = set()
        for run in runs:
            if len(run) < 2:
                continue
            start, first = run[0][0], run[0][1]
            last_ptr, last = run[-1][0], run[-1][1]
            total = last_ptr + last.numel() * last.element_size() - start
            storage = first.untyped_storage()
            host = torch.empty(0, dtype=torch.uint8).set_(
                storage, start - storage.data_ptr(), (total,))
            buf = torch.empty(total, dtype=torch.uint8, device=device)
            buf.copy_(host, non_blocking=non_blocking)
            if default_stream is not None:
                buf.record_stream(default_stream)  # INV-2: the buffer every view shares
            for ptr, src, param in run:
                n = src.numel() * src.element_size()
                param.data = buf[ptr - start:ptr - start + n].view(src.dtype).view(src.shape)
                done.add(id(param))
                if device.type == "cuda":
                    self.h2d_bytes_total += n
            if device.type == "cuda":
                self.h2d_copy_count += 1
        return done

    def _unread_slabs(self, block_id: int, device: torch.device) -> List[Any]:
        """The SSD store's slabs of ``block_id`` not on ``device`` yet, in layer order."""
        keys: List[Any] = []
        for _, param in self.get_block_named_parameters(block_id):
            if param.data.numel() > 0 and param.data.device == device:
                continue
            view = self.ssd_store.view(param)
            if view is not None and view.key not in keys:
                keys.append(view.key)
        return keys

    # ------------------------------------------------------------------
    # Release
    # ------------------------------------------------------------------

    def keep_resident(self, block_ids: List[int], device: torch.device) -> int:
        """Keep ``block_ids`` on ``device`` for good, with no host copy.

        The device tensors are the block's only store: later loads find them
        already there (no copy) and ``release_block`` skips them, so only the
        H2D traffic and where the bytes live change, never a value. A block a
        loader left on the device stays as it is; one still in host RAM moves
        up, and its host copy is dropped (``_repack_host`` gives its RAM back).
        A block whose copy runs out of device memory stays streamed, as it was,
        and so do the ones after it. Returns the blocks kept.
        """
        resident = getattr(self, "resident_block_ids", set())
        kept = 0
        for block_id in block_ids:
            if self.ssd_store is not None:  # read from the SSD store once, kept from then on
                self.load_block_for_inference(block_id, device)
            store = self._cpu_weight_store.get(int(block_id), {})
            moves = []
            try:  # every copy made before any is taken: a block moves whole or not at all
                for full_name, param in self.get_block_named_parameters(block_id):
                    src = param.data if param.data.numel() > 0 else store.get(full_name)
                    if src is not None and (src is not param.data or src.device != device):
                        moves.append((param, src.to(device)))
            except torch.OutOfMemoryError:
                del moves
                break
            for param, copy in moves:
                param.data = copy
            for _, param in self.get_block_named_parameters(block_id):
                param.requires_grad = False
            self._cpu_weight_store.pop(int(block_id), None)
            self.blocks[block_id].is_frozen = True
            resident.add(int(block_id))
            kept += 1
        self.resident_block_ids = resident
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            src = store = None  # the last block's host copies: their slab goes too
            self._repack_host()
        return kept

    def _repack_host(self) -> None:
        """Give back the page-locked slabs ``keep_resident`` left part empty: a slab is freed only
        once nothing lies in it, so what streamed blocks still keep in one moves to new slabs. A
        slab at a time, and the old one freed before a new one is locked: host RAM holds one
        slab's moved bytes twice, never a slab more. The same bytes, in their order."""
        held: Dict[int, List[Any]] = {}  # storage -> (address, a block's store, name)
        size: Dict[int, int] = {}
        for store in self._cpu_weight_store.values():
            for name, t in store.items():
                if t.is_pinned():
                    at = t.untyped_storage().data_ptr()
                    held.setdefault(at, []).append((t.data_ptr(), store, name))
                    size[at] = t.untyped_storage().nbytes()
        t = None  # the last one's slab is freed with the others
        for p in self.model.parameters():  # a tower's weights may lie in a slab too: it stays
            if p.device.type == "cpu" and p.numel() > 0:
                held.pop(p.data.untyped_storage().data_ptr(), None)
        used = {at: sum(store[n].numel() * store[n].element_size() for _, store, n in items)
                for at, items in held.items()}
        sparse = sorted((at for at in held if used[at] < size[at] * 7 // 8),
                        key=lambda at: (-size[at], at))  # each new slab in the room of an old one
        total = sum(used[at] for at in sparse)
        slabs, tail = divmod(total, PinnedArena.SLAB)
        locked = slabs * PinnedArena.SLAB + (pinned_size(tail) if tail else 0)
        if sum(size[at] for at in sparse) - locked < PinnedArena.SLAB // 4:
            return  # too little to gain
        arena = PinnedArena(total, release_on_free=True)
        for at in sparse:
            moving = sorted(held.pop(at), key=lambda it: it[0])
            for _, store, name in moving:
                store[name] = store[name].clone()
            for _, store, name in moving:
                store[name] = arena.pin(store[name])

    def stream_again(self, block_ids: List[int]) -> int:
        """Blocks ``keep_resident`` kept are streamed again: each gets its host copy back and
        leaves the device, so later loads copy it up as before (the same values; only where the
        bytes live changes). Returns the device bytes freed."""
        resident = getattr(self, "resident_block_ids", set())
        freed = 0
        for block_id in map(int, block_ids):
            if block_id not in resident:
                continue
            freed += sum(p.data.numel() * p.data.element_size()
                         for _, p in self.get_block_named_parameters(block_id)
                         if p.data.device.type != "cpu")
            resident.discard(block_id)
            self._offload_block(block_id, copy_back=True)
        return freed

    def block_bytes(self) -> int:
        """The most device bytes a streamed block's copy takes (``PinnedArena``'s gaps too)."""
        return max((sum(-(-t.numel() * t.element_size() // PinnedArena.ALIGN) * PinnedArena.ALIGN
                        for t in store.values()) for store in self._cpu_weight_store.values()),
                   default=0)

    def hold_block(self, block_id: int, place: torch.Tensor) -> None:
        """Move a loaded block's device bytes into ``place`` (uint8, ``block_bytes`` of it), on the
        current stream: left loaded there for the next pass."""
        moved: Dict[int, torch.Tensor] = {}
        at = 0
        for _, param in self.get_block_named_parameters(block_id):
            data = param.data
            key = data.untyped_storage().data_ptr()
            if key not in moved:
                old = torch.empty(0, dtype=torch.uint8, device=data.device).set_(
                    data.untyped_storage())
                moved[key] = place[at:at + old.numel()].copy_(old)
                at += -(-old.numel() // PinnedArena.ALIGN) * PinnedArena.ALIGN
            start = data.storage_offset() * data.element_size()
            param.data = moved[key][start:start + data.numel() * data.element_size()].view(
                data.dtype).view(data.shape)

    def release_block(self, block_id: int) -> None:
        """Release a frozen block from device memory without copying back."""
        if block_id == self.active_block_id:
            raise ValueError(
                "release_block cannot be used on the active block"
            )
        if block_id in getattr(self, "resident_block_ids", ()):
            return

        for _, param in self.get_block_named_parameters(block_id):
            tensor = param.data
            if tensor.numel() == 0:
                continue
            param.data = torch.empty(0, dtype=tensor.dtype, device="cpu")
            param.requires_grad = False

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summary(self) -> str:
        lines = [
            "Poros Block Manager Summary",
            "=" * 50,
            f"Total layers: {self.num_layers}",
            f"Block size: {self.block_size}",
            f"Number of blocks: {self.num_blocks}",
            "",
        ]
        for block in self.blocks:
            if block.block_id == self.active_block_id:
                status = "ACTIVE"
            elif self.is_block_loaded(block.block_id):
                status = "LOADED"
            else:
                status = "FROZEN"
            lines.append(
                f"  Block {block.block_id:3d}: "
                f"layers {block.layer_indices[0]:3d}"
                f"-{block.layer_indices[-1]:3d} | "
                f"{block.param_count / 1e6:8.1f}M params | "
                f"{block.weight_size_bytes / 1e9:6.2f} GB | "
                f"[{status}]"
            )
        return "\n".join(lines)

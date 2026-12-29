"""PorosTrainer: the main training orchestrator for blockwise residency.

This module owns startup: ``from_pretrained`` (the preflight is ``poros.preflight``), the model's
load and the blockwise setup (dense, MoE, the Mac), ``train`` and ``evaluate``, and the
process's allocator settings. The rest of the class is mixed in from one module per job:

* ``poros.train.loop`` (``_Loop``): an update through the sequential loop or block-major, the
  optimizer and its schedule, the non-finite stop, batches and the dataloader;
* ``poros.train.forward`` (``_Forward``): the decoder inputs and each block's layers, the
  backbone's modules, where the static modules and the adapters live;
* ``poros.train.head`` (``_Head``): the final norm, the LM head and the loss
  (``DeviceHead.loss`` chooses which a step takes);
* ``poros.train.checkpointing`` (``_Checkpointing``): checkpoints, resume, the saved adapter;
* ``poros.train.progress`` (``_Progress``): step events, metrics, progress lines;
* ``poros.train.datasets``: the synthetic tokens and the dataset loaders.

The 5-line example must work verbatim:

    from poros import PorosTrainer, PorosConfig
    trainer = PorosTrainer.from_pretrained(
        "Qwen/Qwen2.5-32B", quantization="nf4",
        lora_rank=16, lora_alpha=32, block_size=4,
    )
    trainer.train("OpenAssistant/oasst1", steps=200, seq_len=512)
    trainer.save("./poros-qwen32b-lora")
"""

from __future__ import annotations

import dataclasses
import logging
import os
import sys
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from poros import metal
from poros.core import template_guard
from poros.core.arch_registry import (
    blockwise_arch_check,
    registry_type,
    run_startup_parity_selfcheck,
    should_run_startup_selfcheck,
    text_unreached,
)
from poros.core.config import (
    PorosConfig,
    train_path,
    trains_block_major,
)
from poros.core.determinism import enforce_determinism
from poros.core.env import configure_torch_threads
from poros.core.errors import (
    PorosConfigError,
)
from poros.core.events import EventWriter, PorosEvent
from poros.core.residency import BlockManager, resident_block_ids
from poros.core.sequential_rng import KeyedRng
from poros.train.checkpointing import _Checkpointing
from poros.train.forward import _Forward
from poros.train.head import _Head
from poros.train.loop import _Loop
from poros.train.model import PorosModel
from poros.train.progress import RunHistory, _Progress
from poros.train.reporting import Reporter

logger = logging.getLogger(__name__)


def _set_allocator_settings(settings: str) -> None:
    """torch's process-wide allocator settings. torch has no public call for it (2.14 included):
    torch.cuda.memory._set_allocator_settings, deprecated since 2.10, only calls the one its
    warning names, called here directly, so the result is the same without the warning."""
    setter = getattr(torch._C, "_accelerator_setAllocatorSettings", None)
    (setter or torch.cuda.memory._set_allocator_settings)(settings)


# expandable_segments as this process last set it (apply_expandable_segments); None: never set.
_EXPANDABLE_SET: Optional[bool] = None


def _allocator_env_expandable() -> Optional[bool]:
    """None unless the environment configures torch's allocator (PYTORCH_ALLOC_CONF or
    PYTORCH_CUDA_ALLOC_CONF, its older name, not empty), whose choice then wins; else whether
    expandable segments are on in what torch reads: the first of its variables that is set."""
    from poros.core.compute import allocator_env_expandable

    return allocator_env_expandable()  # the plan's coverage reads the same


def apply_expandable_segments(config: PorosConfig, device: torch.device) -> None:
    """``cuda_expandable_segments`` on CUDA, and afterwards the field says what this process's
    allocator runs with, so a run's records (recorded_config) say it too. Off CUDA nothing is
    done or changed.

    Expandable allocator segments for this process, unless the environment already configures
    the allocator (that choice wins, and is what is recorded). A driver that cannot map them (no
    CUDA VMM, as through some GPU-sharing layers) refuses the first allocation in one: one is
    made here, and on a refusal the default allocator stays (same values). A process that
    already holds CUDA memory keeps its allocator as it is: the check's allocation could come
    from a segment it holds and prove nothing. Once set, a later call keeps what was set."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return
    config.cuda_expandable_segments = _expandable_segments(config.cuda_expandable_segments,
                                                           device)


def _expandable_segments(wanted: bool, device: torch.device) -> bool:
    """What apply_expandable_segments leaves the allocator running with: True for expandable
    segments, False for torch's default."""
    global _EXPANDABLE_SET
    said = _allocator_env_expandable()
    if said is not None:
        return said
    if not wanted or _EXPANDABLE_SET is not None:
        return bool(_EXPANDABLE_SET)
    torch.cuda.empty_cache()  # cached free blocks would serve the check
    if torch.cuda.memory_reserved(device):
        logger.info("expandable_segments: this process already holds CUDA memory; its "
                    "allocator is left as it is")
        return False
    try:
        _set_allocator_settings("expandable_segments:True")
    except Exception as exc:  # pragma: no cover - platform without expandable segments
        logger.info("expandable_segments unavailable here (%s); default allocator kept", exc)
        return False
    _EXPANDABLE_SET = True
    try:
        torch.empty(1, device=device)
    except Exception as exc:  # noqa: BLE001 -- any failure: the check could not be made
        # No CUDA VMM ("CUDA driver error: operation not supported"), or no CUDA allocation at
        # all (a torch built without CUDA raises AssertionError): either way nothing proves
        # expandable segments work here, so the default allocator, which always does, is kept.
        _set_allocator_settings("expandable_segments:False")
        _EXPANDABLE_SET = False
        logger.warning(
            "expandable_segments: the first allocation in one failed (%s: %s); the default "
            "allocator is used instead, same results (PYTORCH_ALLOC_CONF="
            "expandable_segments:False skips this check)", type(exc).__name__, exc)
    torch.cuda.empty_cache()  # the allocator holds nothing from the check
    return _EXPANDABLE_SET


class PorosTrainer(_Checkpointing, _Loop, _Forward, _Head, _Progress):
    """Main training orchestrator for Poros blockwise residency.

    Implements the blockwise forward/backward loop with per-block RNG
    save/restore (INV-1), cross-stream record_stream safety (INV-2),
    determinism protocol (INV-3), and architecture validation (INV-4).
    """

    def __init__(self, config: PorosConfig) -> None:
        self.config = config
        template_guard.run_date(config)  # the run's text renders at its start, for good
        configure_torch_threads()
        self.device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        # A gate, not a preference: every entry path lands here, so on a Mac a run
        # is on mps or refused. Falling to CPU-like branches on mps is a wrong gradient.
        self._metal = self.device.type == "cpu" and sys.platform == "darwin"
        if self._metal:
            metal.require(config)
            self.device = torch.device("mps")

        self.model: Optional[nn.Module] = None
        self.block_manager: Optional[BlockManager] = None
        from poros.train.compute import RunCompute
        from poros.train.head import DeviceHead

        # what computes the run, recorded beside the settings (poros.train.compute)
        self.compute = RunCompute(self)

        # the LM head: the loss from the final decoder output in both loops (poros.train.head)
        self.head = DeviceHead(self)
        self.optimizer: Optional[optim.Optimizer] = None

        self._poros_model: Optional[PorosModel] = None
        self._peft_model: Optional[nn.Module] = None
        # Machine-local path the base was actually loaded from, when it
        # differs from the portable id save() writes (provenance).
        self._resolved_base_path: Optional[str] = None
        self._adapter_backend: Optional[str] = None
        self._adapter_summary: Optional[Dict[str, Any]] = None
        self.static_trainable_params: List[Tuple[str, nn.Parameter]] = []
        # Static adapters on submodules a text-only forward never runs (text_unreached): they
        # must get no gradient; checked once, after the first update.
        self._unreached_params: List[Tuple[str, nn.Parameter]] = []
        self.block_trainable_params: Dict[int, List[Tuple[str, nn.Parameter]]] = {}
        self.trainable_parameters: List[nn.Parameter] = []
        self.trainable_parameter_names: List[str] = []

        self.global_step = 0
        self.epoch = 0
        self._total_optimizer_steps = 0  # run length, for the progress display
        self._resume_step = 0  # first step index to run (>0 when resuming)
        self._adapter_loaded = False  # load_checkpoint ran: a run that goes on, not a new one
        # the run its checkpoints are stamped with (poros.core.checkpoints.RUN_MARKER); a resume
        # adopts its checkpoint's, so pruning and "newest" read this run's alone
        import uuid

        self._run_id = uuid.uuid4().hex[:16]
        # a looped decoder's attention: what this construction was given to decide it from (an
        # argument of from_pretrained, never the config), and its one decision
        self._attention_start = AttentionStart()
        self._inkling_choice: Optional[Dict[str, Any]] = None
        self._is_setup = False
        self.history = RunHistory()  # what the run has done so far (poros.train.progress)
        # A front end's progress sink (poros.train.reporting). None = the
        # plain stdout progress lines below, unchanged.
        self.reporter: Optional[Reporter] = None
        self._retained_forward_blocks: List[int] = []
        self._remat_event_log: List[Tuple[str, int]] = []
        self._lr_scheduler: Optional[Any] = None
        self._signature_cache: Dict[type, Any] = {}
        self._event_writer: Optional[EventWriter] = None
        self._prefetch_stream: Optional[torch.cuda.Stream] = None
        # Solid State Streaming (store="ssd"): the expert source, or a dense model's layers,
        # told when each forward+backward ends (schedule replay).
        self._sss_source: Optional[Any] = None
        self._sss_probe: Optional[Any] = None
        self._sss_tuned = False
        # the SSD store's sequential loop: this update's micro-batch shapes, which size the
        # device expert cache once its optimizer step ran (RunCompute.cache_after_update)
        self._sss_pass_shapes: List[tuple[int, int]] = []
        # NF4's frozen embedding table and LM head that k-bit preparation left in their load
        # dtype (PorosModel.uncast_tables), until placed; and, once kept compact in host RAM,
        # the dtype each computes in (id(param) -> dtype, poros.core.tables).
        self._uncast_tables: List[nn.Parameter] = []
        self._compact_tables: Dict[int, torch.dtype] = {}
        self._witness: Optional[Any] = None
        # the on-card check's record (poros.moe.card_check), for a carried MoE family asserted
        self.card_check: Optional[Dict[str, Any]] = None
        # the model_type of a carried MoE family built without that check: it takes no update
        self._card_check_due: Optional[str] = None
        # the asserted carried family the route read before the download (preflight.start.route)
        self._routed_asserted: Optional[str] = None
        # A looped decoder's visits on the Mac's layer manager (_setup_moe_on_metal); None for
        # every other model, whose block loop runs each layer once a forward.
        self._visit_runner: Optional[Any] = None
        # Block-major accumulation's walk of the sequential loop's random states: the CUDA
        # offset one dropout draw of a size moves on this device (poros.core.sequential_rng).
        self._rng_memo: Dict[Any, int] = {}
        # A MoE model's random states: every decoder layer's forward keyed by (seed, update,
        # micro-batch, layer) in either loop (_setup_moe); None for a dense one, whose
        # block-major updates walk the sequential loop's stream.
        self.keyed_rng: Optional[KeyedRng] = None
        # Which loop the updates ran: None before the first, then whether any ran block-major
        # (ran_path, the records' "ran_path").
        self._block_major_ran: Optional[bool] = None
        # set by the block-major driver as its backward begins: an adapter's gradient can be
        # written from then on (poros.Run resets it at each forward_backward and reads it)
        self._adapter_grads_began = False
        # Block-major given up for the run: a draw its walk cannot follow (block_major.update).
        self._block_major_off = False
        # path: efficient's host slabs for block inputs, made by the first update that needs them
        # (the sequential loop's saved inputs share them: offload_suffix_inputs_to_cpu)
        self._boundary_offload: Optional[Any] = None
        # the sequential loop's parked inputs by block, and the ones fetched a block ahead
        self._seq_parked: Dict[int, Any] = {}
        self._seq_fetched: Dict[int, Any] = {}
        # a looped decoder's visit-major waiting gradients' host slabs (poros.train.visit_major)
        self._visit_major_arena: Optional[Any] = None
        self._watchdog: Optional[Any] = None
        # The newest held-out score: (updates done when it was scored, its numbers). The
        # checkpoint saved after that many updates keeps it in eval.json (poros.train.evals).
        self._held_score: Optional[Tuple[int, Dict[str, Any]]] = None
        # The run's first held-out score, of the model it started from; a resume reads it from
        # its checkpoint, and every checkpoint keeps it (poros.train.evals.read_start). None: not
        # known (no held-out rows, or a checkpoint from before checkpoints kept it).
        self._held_start: Optional[Dict[str, Any]] = None
        self._held_changed = False  # the start dropped: the held-out rows changed since then

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        *,
        quantization: Literal["nf4"] = "nf4",
        lora_rank: int = 16,
        lora_alpha: int = 32,
        lora_dropout: Optional[float] = None,
        lora_target_modules: Optional[Union[List[str], str]] = None,
        block_size: Optional[int] = None,
        config: Optional[PorosConfig] = None,
        check_host_ram: bool = True,
        check_fit: bool = True,
        store: str = "ram",
        store_path: Optional[str] = None,
        for_training: bool = True,
        attention: Optional["AttentionStart"] = None,
        **kwargs: Any,
    ) -> "PorosTrainer":
        """Load model + attach LoRA + set up blockwise residency.

        Args:
            model_name_or_path: HuggingFace model ID or local path.
            quantization: How the frozen base is stored: "nf4", the only value
                (any other is refused, PorosConfigError).
            lora_rank: LoRA rank.
            lora_alpha: LoRA alpha scaling.
            lora_dropout: LoRA dropout rate. None: the config's (0.05).
            lora_target_modules: Target modules for LoRA (None = auto).
            block_size: Layers resident per block (None = validated default 4, which the
                check lowers to 2 or 1 as its last step where the run would not leave the
                GPU's headroom, saying why; a value you set is kept; memory<->speed knob, never
                affects parity).
            config: Full PorosConfig (overrides individual args).
            store: Where the frozen 4-bit weights live (a MoE model's experts, a dense
                model's decoder layers on CUDA): ``"ram"`` (pinned host RAM, default) or
                ``"ssd"`` (a ``.sss`` file under ``store_path``, streamed from the SSD;
                written on the first run, reused after). Bit-identical training either way.
                Any other name is a store an installed package provides
                (``poros.stores``; e.g. a different expert codec).
            store_path: Directory on a local SSD for ``store="ssd"`` (a plugin
                store's own path otherwise).
            output_dir (in ``**kwargs``): where the run writes. One that cannot be created
                or written is refused here, before the download (``PorosConfigError``,
                ``PorosDiskError``); a ``config``'s is checked when ``train()`` starts.
            check_host_ram: On CUDA, refuse before the download when the plan's
                peak host RAM exceeds what is available (``PorosHostRamError``): a MoE
                model's, or a dense NF4 run whose frozen layers alone outgrow it. False
                skips the check (``poros train --force``).
            check_fit: On CUDA, refuse before the download when the plan says the
                run cannot fit the GPU on any path it could take (``PorosVramError``, with
                what would fit). False skips the check (``poros train --force``).
            for_training: Whether this trainer will train. A carried MoE family run on its
                user's assertion takes the on-card check first (``poros.moe.card_check``);
                built with False (an evaluation, an export) it takes none and refuses an update.
            **kwargs: Additional config overrides.

        Returns:
            Configured PorosTrainer ready for training.
        """
        if config is None:
            if "output_dir" in kwargs:  # named for this run: refused now, not after the download
                from poros.preflight.disk import require_output_dir

                require_output_dir(kwargs["output_dir"])
            config = PorosConfig(
                model_name_or_path=model_name_or_path,
                quantization=quantization,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                **({} if lora_dropout is None else {"lora_dropout": lora_dropout}),
                lora_target_modules=lora_target_modules,
                block_size=block_size,
                store=store,
                store_path=store_path,
                **kwargs,
            )
            from poros.core.checkpoints import fresh_run_clash

            # named for this run: refused now, not after the download. Not where the output
            # folder holds a run's checkpoints: no new run starts there (train() refuses one),
            # so this is a resume, which reads its own checkpoint, not the adapter it began from
            # (that folder may be gone by now)
            if config.init_adapter and not fresh_run_clash(config.output_dir):
                from poros.preflight.resume import require_start

                require_start(config)
        else:
            # config= is authoritative (documented: it overrides the individual
            # args), so the model load below must read from it -- otherwise a
            # supplied config's adapter/quantization settings are silently
            # replaced by the keyword defaults.
            quantization = config.quantization
            lora_rank = config.lora_rank
            lora_alpha = config.lora_alpha
            lora_dropout = config.lora_dropout
            lora_target_modules = config.lora_target_modules
            # EXCEPT the model id: the weights come from the positional
            # argument, so the config must record what was actually loaded.
            # A config built without model_name_or_path keeps the class
            # default ("Qwen/Qwen2.5-7B"), and that default must never end
            # up stamped on artifacts trained on a different model -- it
            # also drives the tokenizer fetch and adapter_config.json.
            if config.model_name_or_path != model_name_or_path:
                logger.warning(
                    "config.model_name_or_path=%r differs from the model "
                    "being loaded (%r); using the loaded one.",
                    config.model_name_or_path, model_name_or_path,
                )
                config.model_name_or_path = model_name_or_path

        config.tell_head("chunked")  # train()'s classic loop, unless its caller said otherwise
        trainer = cls(config)
        trainer._for_training = for_training
        if attention is not None:  # what a looped decoder's attention is decided from
            trainer._attention_start = attention
        from poros import preflight
        from poros.core.env import quiet_hub_notice

        quiet_hub_notice()  # the load's own requests: the same notice, on every run

        # The GPU fit is a question about a length: with max_seq_length not set, the load plans
        # its path and tables as before, and the verdict (a warning, or a refusal) waits for
        # train(), which knows the length it trains at (seq_len=, or the config's) and asks then.
        # Before the download, only a run that fits at no length is refused (fit.at_no_length).
        explicit_seq = "max_seq_length" in config.model_fields_set
        trainer._fit_check = check_fit
        trainer._fit_host = check_host_ram
        trainer._fit_deferred = check_fit and not explicit_seq
        trainer._planned_seq = config.max_seq_length
        load_fit = check_fit and explicit_seq
        start = preflight.start.Startup()
        if trainer.device.type == "cuda":  # CUDA's own defaults, the card, the arch, the fit
            start = preflight.start.on_cuda(config, trainer.device, model_name_or_path,
                                            check_fit=load_fit, check_host_ram=check_host_ram,
                                            at_any_length=trainer._fit_deferred)
        elif trainer._metal:  # the Mac's branch (poros.preflight.mac)
            preflight.mac.before_download(config, check_fit=check_fit,
                                          check_host_ram=check_host_ram)
        lora_dropout = config.lora_dropout

        # Enforce determinism (INV-3) only when requested (the default). The bit-exact
        # guarantee is stated and checked with it on (math-only SDPA + deterministic
        # algorithms); opting out trades it for torch's faster nondeterministic kernels.
        if config.deterministic:
            enforce_determinism(
                # The Mac keeps torch's fill: its receipts ran with it.
                fill_uninitialized=trainer._metal
                or bool(getattr(config, "fill_uninitialized_memory", False)),
            )
        apply_expandable_segments(config, trainer.device)
        trainer.compute.allocator_note()

        # Seed RNG for reproducibility
        torch.manual_seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed)

        routed = preflight.start.route(trainer, model_name_or_path, start)
        trainer._fit_entry = "moe" if routed == "moe" else "dense"
        if routed == "moe":
            trainer._setup_moe(check_host_ram, load_fit)
            return trainer
        if routed == "metal_moe":
            trainer._setup_moe(check_host_ram)
            return trainer

        # store: ssd on CUDA: the frozen layers stream from a .sss file (poros.sss.dense)
        dense_store = None
        if config.store == "ssd" and trainer.device.type == "cuda" and not trainer._metal:
            from poros.sss.dense import DenseStore, dense_file_path

            build = getattr(config, "_store_build_path", None)
            dense_store = DenseStore(dense_file_path(config.store_path, model_name_or_path),
                                     ssd_options=trainer._ssd_options(), build_path=build)

        # Load model + attach adapters via PorosModel
        from poros.train.streamed_load import load_attempt

        # one load attempt, one resolved commit: the snapshot poros train fetched for it (its
        # decision at the load) or this load's own fetch, and never another attempt's
        with load_attempt(model_name_or_path) as attempt:
            revision = _load_revision(config, attempt)
            poros_model = PorosModel.from_pretrained(
                model_name_or_path,
                quantization=quantization,
                torch_dtype=config.torch_dtype,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                lora_target_modules=lora_target_modules,
                lora_bias=config.lora_bias,
                adapter_backend=config.adapter_backend,
                revision=revision,
                trust_remote_code=config.trust_remote_code,
                attn_implementation=config.attn_implementation,
                nf4_load_strategy=getattr(config, "nf4_load_strategy", "auto"),
                loader=trainer._load_on_metal if trainer._metal else None,
                # resident blocks are quantized straight onto the GPU and never take host RAM
                resident=((config.block_size or _DEFAULT_BLOCK_SIZE, config.resident_blocks)
                          if config.resident_blocks and trainer.device.type == "cuda" else None),
                defer_table_cast=True,  # the tables are cast where they are placed (exact)
                dense_store=dense_store,
            )
        if dense_store is not None and dense_store.build_path is not None \
                and dense_store.path.parent == dense_store.build_path:
            config.store_path = str(dense_store.build_path)  # where it was built is recorded
        # what the loader that succeeded read: the streamed load's snapshot; none for the
        # standard loader, whose commit the revision pinned below records
        trainer._loaded_snapshot = attempt.loaded
        # Record the RESOLVED base revision for provenance: transformers
        # stamps the commit hash it actually loaded onto the config, which
        # covers the normal Hub-id path (the cache-snapshot path below also
        # sets it via the resolved path). Same-shaped later revisions pass
        # every key/shape check, so this pin is what eval/export re-load.
        if config.model_revision is None:
            sha = getattr(
                getattr(poros_model.model, "config", None), "_commit_hash", None
            )
            if (isinstance(sha, str) and len(sha) == 40
                    and all(c in "0123456789abcdef" for c in sha)):
                config.model_revision = sha

        trainer._poros_model = poros_model
        trainer.model = poros_model.model
        trainer._uncast_tables = list(getattr(poros_model, "uncast_tables", []))
        trainer._peft_model = poros_model.peft_model
        trainer._adapter_backend = poros_model.adapter_backend
        trainer._adapter_summary = poros_model.adapter_summary
        if trainer._metal and hasattr(trainer.model, "poros_lora_targets"):
            trainer._peft_model.peft_config["default"].target_modules = (
                trainer.model.poros_lora_targets
            )

        # Architecture check (INV-4)
        model_config = getattr(trainer.model, "config", None)
        if model_config is not None:
            # A Gemma 4 with its MoE block is gemma4_moe: never the dense engine's.
            model_type = registry_type(model_config) or "unknown"
            blockwise_arch_check(model_type, mode=config.blockwise_arch_check)

        # Resolve block_size to the validated default if not provided. We do
        # NOT guess it from free VRAM (untested per-machine heuristic that can
        # OOM); block_size is a memory<->speed knob the user overrides.
        if trainer._metal:  # one pool holds everything, so a block is one layer
            config.block_size = 1
        if config.block_size is None:
            config.block_size = _DEFAULT_BLOCK_SIZE
            logger.info(
                "Using validated default block_size=%s "
                "(override to trade speed vs memory)",
                config.block_size,
            )

        # Set up blockwise residency
        trainer._setup_blockwise_training()
        trainer.compute.install_dense()
        trainer.compute.install_head_loss()
        trainer.compute.install_attention()
        trainer.compute.install_run_head()
        trainer.compute.install_linear_attention()
        trainer.compute.install_precision()

        # Startup parity self-check. OFF by default -- the validated archs are
        # already validated 0.00e+00, so this is an internal regression tool
        # only. Enable with startup_parity_selfcheck="always" or
        # POROS_STARTUP_SELFCHECK=always (internal parity testing).
        run_selfcheck = should_run_startup_selfcheck(config.startup_parity_selfcheck)
        if run_selfcheck and trainer.block_manager is not None:
            if torch.cuda.is_available():
                def _selfcheck_forward(m: Any, input_ids: Any) -> Any:
                    return trainer._forward_selfcheck(m, input_ids)

                def _selfcheck_resident(m: Any, input_ids: Any) -> Any:
                    return trainer._forward_selfcheck_resident(m, input_ids)

                # NF4 is bitwise: the self-check's tolerance is zero.
                _atol, _rtol = 0.0, 0.0
                # Opt-in (internal parity testing): a failure is a hard signal,
                # so let run_startup_parity_selfcheck raise rather than swallow it.
                # Observationally neutral: the probe runs forwards that
                # consume RNG, so snapshot and restore CPU+CUDA state around
                # it. Without this, enabling the check silently changes the
                # weights it exists to validate (grad_norm at step 0 differs,
                # loss diverges by step 2, final adapter hash changes).
                _cpu_rng = torch.get_rng_state()
                _cuda_rng = (
                    torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available()
                    else None
                )
                try:
                    selfcheck_result = run_startup_parity_selfcheck(
                        trainer.model,
                        trainer.block_manager,
                        _selfcheck_forward,
                        resident_forward_fn=_selfcheck_resident,
                        atol=_atol,
                        rtol=_rtol,
                    )
                finally:
                    torch.set_rng_state(_cpu_rng)
                    if _cuda_rng is not None:
                        torch.cuda.set_rng_state_all(_cuda_rng)
                logger.info(
                    "Startup parity self-check passed: %s", selfcheck_result
                )
                # Audible: this is the instrument behind the headline claim,
                # so say it ran rather than hiding it behind logging config.
                if trainer._progress_enabled():
                    trainer._progress_print(
                        f"startup parity self-check passed ({selfcheck_result})"
                    )
            else:
                logger.info(
                    "Startup parity self-check skipped (no CUDA device available)"
                )

        return trainer

    def table_adapters(self) -> list:
        """The embedding table or LM head a LoRA was placed on, however it was named: nothing
        trains it (``poros.preflight.start.tables_refusal``)."""
        tables = {id(self._get_input_embeddings()), id(self._get_lm_head())}
        return [name.removeprefix("base_model.model.") for name, m in self.model.named_modules()
                if id(m) in tables and any("lora_" in n for n, _ in m.named_parameters())]

    def refuse_table_adapters(self) -> None:
        """Refuse ``table_adapters``, for a new run: an earlier release's run holds such an
        adapter at its starting values, and goes on."""
        if placed := self.table_adapters():
            from poros.preflight.start import tables_refusal

            raise tables_refusal(placed)

    def _load_on_metal(self, check: Optional[Callable[[Any], None]] = None) -> nn.Module:
        """``check``: called with the resolved snapshot's folder (its small files), after its
        revision is pinned and before the pack (the Mac MoE setup's: a looped decoder's bound)."""
        from poros.metal.load import fetch, load

        # poros_config.json keeps it, so a resume or a merged export can tell the base has moved.
        files, _, self.config.model_revision = fetch(self.config)
        if check is not None:  # the same snapshot the load below packs: its revision is pinned
            check(files)
        model = load(self.config, self.device)
        from poros.metal.chunked import install

        install(self, model)  # long rows: attention and the loss a chunk at a time, or as before
        if hasattr(model.poros_source, "mark_step"):  # the SSD store: recorded as CUDA's is
            self._sss_source = model.poros_source
        return model

    def _setup_blockwise_training(self) -> None:
        """Set up the block manager, optimizer, scheduler, and prefetch stream."""
        config = self.config
        assert self.model is not None

        # Identify adapter parameter IDs (they stay on GPU always)
        adapter_param_ids = {
            id(param)
            for _, param in self.model.named_parameters()
            if param.requires_grad
        }

        # Create block manager, filtering out adapter params from offloading
        manager = BlockManager
        if self._metal:
            from poros.metal.residency import UnifiedBlockManager as manager
        self.block_manager = manager(
            self.model,
            block_size=config.block_size or 4,
            freeze_embeddings=config.freeze_embeddings,
            freeze_lm_head=config.freeze_lm_head,
            managed_parameter_filter=lambda _name, param: (
                id(param) not in adapter_param_ids
            ),
            train_managed_parameters=False,
        )
        dense_store = getattr(self.model, "_poros_dense_store", None)
        if dense_store is not None:  # store: ssd: the frozen layers are read from the SSD
            self.block_manager.attach_store(dense_store)
            self._sss_source = dense_store.source
        # Blocks that stay on the device for the whole run: the same tensors,
        # never streamed again (load is then a no-op, release skips them), so
        # the math is unchanged and only H2D traffic drops. They keep no host
        # copy: each trades its weights' bytes of host RAM for as much VRAM.
        resident = (resident_block_ids(self.block_manager.num_blocks, config.resident_blocks or 0)
                    if self.device.type == "cuda" else [])
        if resident:
            self.block_manager.offload_all_to_cpu(keep=tuple(resident))
        else:
            self.block_manager.offload_all_to_cpu()

        # Move static modules (embeddings, norms, head) to device
        self._move_static_modules_to_device(self.device)

        # Move trainable adapter params to device
        self._move_trainable_parameters_to_device()

        # Partition trainable parameters by block
        self.block_trainable_params, self.static_trainable_params = (
            self._partition_trainable_parameters_by_block()
        )
        # Adapters on a tower a text-only forward never runs (a VLM's vision tower, under the
        # all-linear default) train nothing on either loop: checked after the first update.
        towers = text_unreached(getattr(getattr(self.model, "config", None), "model_type", None))
        self._unreached_params = [(n, p) for n, p in self.static_trainable_params
                                  if towers and set(n.split(".")) & set(towers)]
        outside = [n for n, p in self.static_trainable_params
                   if not any(p is q for _, q in self._unreached_params)]
        if trains_block_major(config) and outside:
            self.refuse_table_adapters()
            # block-major trains the blocks' adapters; sequential_reason names the usual cases
            raise PorosConfigError(
                f"path: {config.path} trains block-major, which trains the decoder blocks' "
                "adapters only, and these train outside them: " + ", ".join(outside[:5]),
                remediation="Set path: sequential.",
            )

        # Initialize optimizer
        self._initialize_optimizer()
        if placed := self.table_adapters():  # whatever loop trains it (a new run's is refused)
            logger.warning("%s: its adapter does not train; it stays as it is", ", ".join(placed))

        # Set up prefetch stream
        if config.enable_prefetch and self.device.type == "cuda":
            self._prefetch_stream = torch.cuda.Stream(device=self.device)

        if resident:
            self.block_manager.keep_resident(resident, self.device)

        # Set up event writer
        self._event_writer = EventWriter(config.output_dir)

        if self._metal:
            from poros.metal import glimmer, keep, table

            if (self.model.config.model_type in table.KEEPING and self.device.type == "mps"):
                glimmer.install(layer for _, layer in self.block_manager.transformer_layers)
                keep.install(self)

            from poros.metal.witness import RematWitness

            self._witness = RematWitness(
                [layer for _, layer in self.block_manager.transformer_layers],
                self._event_writer,
                config.output_dir,
            )

        self._is_setup = True

        # Log setup summary
        logger.info(
            "Poros blockwise training initialized: "
            "%s layers -> %s blocks (block_size=%s), "
            "%s trainable params, backend=%s",
            self.block_manager.num_layers,
            self.block_manager.num_blocks,
            config.block_size,
            len(self.trainable_parameters),
            self._adapter_backend,
        )

    # What close() lets go of: by name, set to None, [] or {} (anything it does not name it leaves).
    _CLOSE_NONE = ("_boundary_offload", "block_manager", "optimizer", "_lr_scheduler", "model",
                   "_peft_model", "_poros_model", "_sss_source", "_sss_probe", "keyed_rng",
                   "_witness", "_prefetch_stream", "head", "compute", "_watchdog",
                   "_visit_runner", "_frozen_keep", "_down_keep")
    _CLOSE_LISTS = ("trainable_parameters", "static_trainable_params", "trainable_parameter_names",
                    "_retained_forward_blocks", "_uncast_tables", "_unreached_params",
                    "_sss_pass_shapes", "_remat_event_log")
    _CLOSE_DICTS = ("block_trainable_params", "_compact_tables", "_rng_memo", "_signature_cache",
                    "_seq_parked", "_seq_fetched")

    def close(self) -> None:
        """Free what this trainer holds, now: an SSD store's reader threads, file descriptors and
        page-locked ring (its ``close``), the block store's page-locked host copies and the
        boundary slabs (their grants return to the process's pin budget, POROS_PIN_BUDGET), the
        LM head's pinned and eval copies, the model and every list of its parameters, the
        optimizer and the GPU's cache. Dropping a trainer frees the same once it is collected;
        ``close`` (or ``with PorosTrainer...``) frees it at once, so a second trainer in the
        process gets what the first had. Safe to call twice; the trainer cannot train after."""
        import gc

        model = getattr(self, "model", None)
        sources = [getattr(self, "_sss_source", None),
                   getattr(getattr(model, "_poros_moe_store", None), "source", None),
                   getattr(model, "poros_source", None)]
        closed = set()
        for source in sources:  # each once: the trainer and its model may name the same one
            if source is not None and id(source) not in closed and callable(
                    getattr(source, "close", None)):
                closed.add(id(source))
                source.close()
        head = getattr(self, "head", None)
        for name in ("_pinned", "_eval_weight", "weight_device", "_stream", "_trainer"):
            if head is not None and hasattr(head, name):
                setattr(head, name, None)
        if head is not None and isinstance(getattr(head, "_uploads", None), list):
            head._uploads.clear()
        bm = getattr(self, "block_manager", None)
        if bm is not None:
            getattr(bm, "_cpu_weight_store", {}).clear()
        compute = getattr(self, "compute", None)
        if compute is not None and hasattr(compute, "_t"):
            compute._t = None  # its back-reference to this trainer
        for name in self._CLOSE_NONE:
            if hasattr(self, name):
                setattr(self, name, None)
        for name in self._CLOSE_LISTS:
            if hasattr(self, name):
                setattr(self, name, [])
        for name in self._CLOSE_DICTS:
            if hasattr(self, name):
                setattr(self, name, {})
        self._is_setup = False
        graphs = sys.modules.get("poros.core.fused.layer_graphs")
        if graphs is not None:  # and their slab: another trainer's calls capture again, and a
            graphs.clear()  # backward still waiting keeps its own
        del model, sources, head, bm, compute
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __enter__(self) -> "PorosTrainer":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _fit_at_length(self, resume_from: Optional[str] = None) -> None:
        """The fit at ``max_seq_length`` as train() runs it: asked where the load deferred it (no
        length was set) or planned another length, decided as the load decides it. A path the
        run left to Poros is chosen again at this length (the path a load at this length
        picks: the loop is chosen per run, and efficient's slabs are made by its first update);
        the tables stay where the load put them (they are placed). A warning where the plan
        puts the run past the card on an estimate; ``PorosVramError`` (with what would fit) or
        ``PorosHostRamError`` where it cannot fit, each on the load's own flag, before any data
        is read. CUDA only (a Mac's plan is its table's)."""
        if (not getattr(self, "_fit_check", False) or self._metal
                or getattr(self, "device", None) is None or self.device.type != "cuda"):
            return
        seq = self.config.max_seq_length
        if not getattr(self, "_fit_deferred", False) and seq == getattr(self, "_planned_seq", seq):
            return
        self._fit_deferred, self._planned_seq = False, seq
        from pathlib import Path

        from poros.core.arch_registry import registry_type
        from poros.plan.configs import read_config, read_model_config
        from poros.preflight import fit

        cfg = self.config
        # the model's shape as this trainer's own load read it: the snapshot it fetched, not a
        # cache's older file nor another load's; else the revision the load pinned
        held = getattr(self, "_loaded_snapshot", None)
        model_json = (read_config(Path(held) / "config.json") if held is not None
                      else read_model_config(cfg.model_name_or_path, cfg.model_revision))
        tables = (cfg.offload_embeddings_and_head, cfg.offload_reason)
        # a looped decoder's decided attention, given to its check; any other run: as before
        looped = ({"attention": self._attention_for_checks(resume_from)}
                  if getattr(self, "_inkling_choice", None) is not None else {})
        try:
            found = fit.check(cfg, fit.planner_here(
                registry_type(model_json) if model_json else None, model_json,
                entry=getattr(self, "_fit_entry", None), **looped), may_lower_block=False)
        finally:  # placed at the load: whatever the check would choose now
            cfg.offload_embeddings_and_head, cfg.offload_reason = tables
        # the same said set as the gate before the download (the tables stay where the load put
        # them: none decided here)
        fit.tell(found, cfg, logger.warning, check_host_ram=getattr(self, "_fit_host", True),
                 tables_said=cfg.offload_reason)
        fit.refuse(found, check_fit=True,
                   check_host_ram=getattr(self, "_fit_host", True))

    def _ssd_options(self) -> Dict[str, Any]:
        """The SSD store's reader settings (``SsdSource``), from the store disk's probe."""
        from poros.core.config import ssd_cache_bytes
        from poros.sss.probe import probe

        config = self.config
        self._sss_probe = probe(config.store_path)
        logger.info(
            "SSS store %s: disk %.2f GB/s (%s), H2D %s",
            config.store_path, self._sss_probe.b_ssd / 1e9,
            "O_DIRECT" if self._sss_probe.direct else "buffered",
            "n/a" if self._sss_probe.b_h2d is None
            else f"{self._sss_probe.b_h2d / 1e9:.2f} GB/s",
        )
        return {"ram_budget": config.sss_ram,
                "cache_bytes": ssd_cache_bytes(config.store_options),
                "bandwidth": self._sss_probe.bandwidth,
                "latency_bandwidth": self._sss_probe.b_ssd_qd1,
                # one reader thread per read the probe found the disk wants
                "threads": max(8, self._sss_probe.queue_depth)}

    def _setup_moe(self, check_host_ram: bool = True, check_fit: bool = True) -> None:
        """Set up a ``poros.moe`` run: streamed load, then expert LoRA.

        ``prepare_moe`` makes the model stream its own experts and dense
        layers inside its forward, so there is no ``BlockManager``: the
        loop calls the model directly, and the rest of the trainer
        (optimizer, checkpoints, events) is shared with the dense path.
        """
        from poros.moe.load import load_moe_streamed
        from poros.preflight.start import moe_on_cuda, moe_settings_refusal

        config = self.config
        err = moe_settings_refusal(config, self._metal, getattr(self, "_routed_type", None))
        if err is not None:
            raise err
        if self._metal:
            self._setup_moe_on_metal()
            return
        # How the experts are held, decided once from the checkpoint and the setting, before the
        # checks size them and before anything downloads; recorded: checkpoints, adapter, export
        config.moe_expert_format, told = _expert_format(config)
        self._decide_looped_attention()  # before the fit check judges its memory
        looped = ({"attention": self._attention_for_checks()}  # a looped decoder's, decided
                  if getattr(self, "_inkling_choice", None) is not None else {})
        moe_on_cuda(config, check_fit=check_fit, check_host_ram=check_host_ram,
                    at_any_length=bool(getattr(self, "_fit_deferred", False)), **looped)
        config.adapter_backend = "native"  # what save() writes is what ran
        ssd_options = self._ssd_options() if config.store == "ssd" else None
        # the decision (poros.core.compute): "auto", fused where every layer qualifies, settled
        # by prepare_moe once the model's layers are known; else reference, for a reason
        compute = self.compute.moe_request()
        build = getattr(config, "_store_build_path", None)

        def load(folder: Any = None) -> Any:
            # ``folder``: a slice the on-card check cut (poros.moe.card_check), loaded as the run
            # loads, its own SSD store beside it
            return load_moe_streamed(
                config.model_name_or_path if folder is None else str(folder),
                getattr(torch, config.torch_dtype),
                trust_remote_code=config.trust_remote_code,
                attn_implementation=config.attn_implementation,
                revision=config.model_revision if folder is None else None,
                store=config.store,
                store_path=(config.store_path if folder is None or config.store != "ssd"
                            else os.path.join(str(folder), "sss")),
                ssd_options=ssd_options,
                store_options=config.store_options,
                device=str(self.device),  # where "auto" quantizes: the training GPU
                # a run folder's recorded store_path is only read (poros.stores.recorded_store)
                build_path=build if config.store == "ssd" and folder is None else None,
                expert_format=told,
            )

        from poros.moe import card_check

        # None for every run but an asserted carried family: the family the route read before
        # the download (preflight.start.route), else read here
        asserted = getattr(self, "_routed_asserted", None) or card_check.needed(config)
        if asserted is not None and getattr(self, "_for_training", True):
            self._check_on_card(asserted, load, compute, told)
        elif asserted is not None:  # an evaluation or an export: no check, and no update
            self._card_check_due = asserted
        model = load()
        if asserted is None:
            # what loaded, against what was read before it: a carried family the check did not
            # see (its config.json unread then) takes no update unchecked
            from poros.core.arch_registry import carried_moe_types, registry_type

            kind = registry_type(model.config)
            if kind in carried_moe_types():
                if getattr(self, "_for_training", True):
                    from poros.core.errors import PorosStepCheckError

                    card_check._close(model)
                    del model
                    raise PorosStepCheckError(card_check.NOT_SEEN.format(model_type=kind),
                                              remediation=card_check.NOT_SEEN_FIX)
                self._card_check_due = kind
        if hasattr(model, "_poros_expert_format"):  # what the load held them as, from its files
            config.moe_expert_format = model._poros_expert_format
        if build is not None and getattr(model, "_poros_store_path", None) == build:
            config.store_path = build  # where it was built is what the run records
        source = model._poros_moe_store.source
        if hasattr(source, "mark_step"):
            self._sss_source = source
        if model.config.name_or_path != config.model_name_or_path:
            # A Hub snapshot directory: save() pins its revision from the path.
            self._resolved_base_path = model.config.name_or_path
        texts = self._attention_models(model)
        if texts:  # a looped decoder: its attention, decided once for the run (here, or the check)
            choice = self._inkling_attention(
                "inkling2_loop", lambda: sorted({layer.self_attn.head_dim
                                                 for text in texts for layer in text.layers}))
            self.compute.take_default_attention(choice, texts)
        report = self.compute.prepare_moe(model, compute)
        for warning in report.warnings:
            logger.warning(warning)
        self.model = model
        self.compute.install_moe()
        self.compute.install_linear_attention()  # a MoE Qwen3.5: the reference, recorded
        self.compute.install_head_loss()
        self.compute.install_run_head()  # a MoE model: refuses a chunked_head it would ignore
        from poros.moe.modules import ManagedMoeBlock

        residency = next((m.residency for m in model.modules()
                          if isinstance(m, ManagedMoeBlock)), None)
        if hasattr(residency, "_capacity"):  # the expert cache before any growth: one layer
            self.compute.cache_prepared(residency._capacity)
        self.keyed_rng = KeyedRng(config.seed, self.device)
        self.keyed_rng.install(KeyedRng.layers_of(model))
        self._adapter_backend = "native"
        self._initialize_optimizer()
        self._event_writer = EventWriter(config.output_dir)
        runner = getattr(model.get_decoder(), "poros_visit_runner", None) \
            if getattr(model, "poros_visits", False) else None
        if asserted is not None and runner is not None:
            # a carried family on its user's assertion: every visit's recompute against its
            # forward, every step (poros.moe.inkling2.witness); a validated family's run has none
            from poros.moe.inkling2.witness import VisitWitness

            remats = sum(len(runner._managed_blocks(layer)) for layer, _ in runner.schedule)
            self._witness = runner.witness = VisitWitness(
                lambda: self._event_writer, config.output_dir,
                visits_per_forward=len(runner.schedule), note=self.compute.note,
                remats_per_forward=remats)
            for layer in range(len(model.get_decoder().layers)):
                for block in runner._managed_blocks(layer):
                    block.visit_witness = self._witness
            self.compute.note(visit_witness="on", visit_witness_covers=(
                "every visit of every micro-batch: its recompute's outputs (attention, the "
                "MoE inputs and the expert compute) against its forward's, and the expert "
                "function's second evaluation in the backward, which gives the gradients, "
                "against its first, bit for bit"),
                visit_witness_visits_per_forward=len(runner.schedule),
                visit_witness_expert_remats_per_forward=remats)
        self._is_setup = True
        logger.info(
            "Poros MoE training initialized: %d experts quantized, guarantee=%s",
            report.experts_quantized,
            report.guarantee,
        )

    def _check_on_card(self, model_type: str, load: Callable[[], Any], compute: str,
                       told: Optional[str]) -> None:
        """A carried MoE family run on its user's assertion: streamed against resident on this
        device, on this model, before the run's own load (``poros.moe.card_check``); raises
        E_STEP_CHECK where the two differ or the resident arm cannot fit."""
        import dataclasses

        from poros.core.config import moe_grouping
        from poros.moe import card_check
        from poros.moe.prepare import streaming_config
        from poros.plan.configs import read_model_config

        config = self.config

        def moe_config(model: Any, streamed: bool) -> Any:
            # the run's own (RunCompute.prepare_moe): streamed at one MoE layer's budget
            run = streaming_config(
                model.config,
                store=None if (getattr(model, "_poros_store_plugin", None) is None
                               and not hasattr(model._poros_moe_store, "max_layer_nbytes"))
                else model._poros_moe_store,
                lora_rank=config.lora_rank, lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout, seed=config.seed, device=str(self.device),
                expert_compute=compute, expert_grouping=moe_grouping(config),
                dense_block_size=1 if trains_block_major(config) else None,
                lora_target_modules=config.lora_target_modules)
            if streamed:
                return run
            return dataclasses.replace(run, streamed=False, capacity_bytes=0, look_ahead=0)

        from poros.moe.inkling2.formats import expected

        model_json = read_model_config(config.model_name_or_path, config.model_revision)
        # sized as the load will hold the experts: where the checkpoint cannot be judged yet,
        # released, the larger (poros.moe.inkling2.formats.expected)
        held = told or config.moe_expert_format or expected(config, model_json)[0]
        # a looped decoder's arms run the attention the run will train on, named in the
        # identity so a check on one attention is not reused for a run on the other
        choice = self._inkling_attention(model_type, lambda: modeling_head_dims(model_json),
                                         checked=True)
        attention = choice["mode"]
        ident = card_check.identity(config, self.device, model_type, held, compute, attention)

        def arm_load(*folder: Any) -> Any:
            model = load(*folder)
            for text in _inkling_text_models(model):
                text.poros_attention = attention
                if choice["default"] is not None and attention == "fused":
                    text.poros_attention_run["default"] = True  # its first call: the kernel
            return model

        reused = card_check.reusable(config, ident)  # a resume of this run, on what it checked
        if reused is not None:
            logger.info("on-card check: reused the passed one in %s", config.output_dir)
            self.card_check = reused
            return
        from poros.moe.load import _resolve_checkpoint_dir

        self.card_check = card_check.run(
            model_type, config, self.device, load=arm_load, moe_config=moe_config,
            model_json=model_json, expert_format=held, ident=ident,
            # where the whole model's resident arm cannot fit: a slice of the user's checkpoint
            source=lambda: _resolve_checkpoint_dir(config.model_name_or_path,
                                                   config.model_revision),
            load_from=arm_load)

    def _inkling_attention(self, model_type: str, head_dims: Any,
                           checked: bool = False) -> Dict[str, Any]:
        """The Inkling 2 attention this training run trains on: ONE decision for this trainer's
        construction, kept on the trainer (``_inkling_choice``), made from what the
        construction was given (``_attention_start``, an argument of from_pretrained: poros
        train's decision, the checkpoint the run opens, whether its start is known, whether it
        replaces its folder) and from nothing on its config: poros train's decision where given,
        else ``looped_attention_choice`` (the switch, the opened checkpoint, else the folder
        history this start resumes, else the default). Asked at setup by a training engine only
        (an evaluation or an export takes nothing). ``checked``: an on-card check runs in this
        mode (then the default needs a known start). ``head_dims``: the head sizes, or a callable
        giving them, called only where the default checks the card. ``{mode, default}``."""
        from poros.moe.inkling2.formats import FAMILIES

        if model_type not in FAMILIES or not getattr(self, "_for_training", True):
            return {"mode": "eager", "default": None}  # another family, an evaluation, an
            # export: eager, read from nothing, kept nowhere
        choice = getattr(self, "_inkling_choice", None)
        if choice is not None:
            return choice
        start = getattr(self, "_attention_start", None) or AttentionStart()
        choice = start.decided or looped_attention_choice(
            self.config, self.device, model_type, head_dims, checked=checked,
            for_training=getattr(self, "_for_training", True), start_known=start.start_known,
            opened=start.checkpoint, history=not start.replacing)
        self._inkling_choice = choice
        return choice

    def _attention_models(self, model: Any) -> list:
        """The looped decoder's text models whose attention this construction sets at setup:
        a training run's only (an evaluation or an export takes nothing at setup, as on
        a8d784071: its model runs the switch, then whatever checkpoint it loads)."""
        if not isinstance(model, nn.Module) or not getattr(self, "_for_training", True):
            return []
        return _inkling_text_models(model)

    def _attention_for_checks(self, resume_from: Optional[str] = None) -> Optional[str]:
        """The looped decoder's attention this construction's own fit checks are given (the
        plan's ``looped_attention_mode``): the mode that will train. The switch where set; a
        resume train() is about to load (``resume_from``), its checkpoint's mode (the load takes
        it); else this construction's decision. None: no decision (another model, an evaluation
        or an export, not decided)."""
        choice = getattr(self, "_inkling_choice", None)
        if choice is None:
            return None
        from poros.moe.inkling2.modeling import attention_setting

        setting = attention_setting()
        if setting is not None:
            return setting
        if resume_from is not None:
            from poros.train.compute import recorded_attention_mode

            return recorded_attention_mode(resume_from) or "eager"
        return choice["mode"]

    def _decide_looped_attention(self) -> None:
        """A looped decoder's attention on CUDA, decided before the MoE fit check judges its
        memory (``moe_on_cuda``, and the check at train time), so the check judges the attention
        the run will take. Only where the route found the family (``_routed_type``): nothing is
        read for any other model."""
        from poros.moe.inkling2.formats import FAMILIES

        kind = getattr(self, "_routed_type", None)
        if kind not in FAMILIES or getattr(self, "device", None) is None or (
                self.device.type != "cuda") or not getattr(self, "_for_training", True):
            return
        from poros.moe import card_check
        from poros.plan.configs import read_model_config

        config = self.config
        asserted = getattr(self, "_routed_asserted", None) or card_check.needed(config)
        self._inkling_attention(
            kind, lambda: modeling_head_dims(read_model_config(config.model_name_or_path,
                                                               config.model_revision)),
            checked=asserted is not None and getattr(self, "_for_training", True))

    def _setup_moe_on_metal(self) -> None:
        """A MoE model on a Mac is a dense one whose layers hold more linears, so the block loop
        runs it. Its experts and its adapter are ``poros.metal.experts``."""
        from poros.metal import experts

        config = self.config
        config.block_size = 1
        # the snapshot the load resolves, held to what passed the checks, before its pack
        self.model = self._load_on_metal(check=self._check_resolved_on_metal)
        self._check_loaded_on_metal(self.model)
        experts.attach_adapters(self.model, rank=config.lora_rank, alpha=config.lora_alpha,
                                dropout=config.lora_dropout, seed=config.seed)
        self._adapter_backend = "experts"
        looped = bool(getattr(self.model, "poros_visits", False))
        if looped:
            # its experts are the pack's NF4 (re-rounded from the release): recorded, so a start
            # from this run's adapter elsewhere holds them the same way (preflight.resume)
            config.moe_expert_format = "nf4"
            self._attach_attention_on_metal()
            from poros.metal import looped as looped_ops

            # its two gathers, whose backward MPS cannot run deterministically: on the CPU
            looped_ops.install(self.model)
        else:
            from poros.metal import qwen4 as metal_qwen4

            if metal_qwen4.is_qwen4_model(self.model):
                config.moe_expert_format = "nf4"
        self._setup_blockwise_training()
        if looped:
            self._setup_visits_on_metal()

    def _check_resolved_on_metal(self, files: Any) -> None:
        """The snapshot a Mac MoE run resolved (``files``, its small files; its revision pinned),
        held before the pack to what passed the checks before the download, which read the
        config cached then:

        * its config.json is read whole (no size cap: it is the snapshot's own file) and must
          parse, or the run stops (``RESOLVED_UNREAD``): the pack reads the same file through
          transformers, so no config the pack takes fails here;
        * a looped decoder meets the gate the route applies: refused where its visits are not
          the Mac's to run, not validated unless its user asserts it;
        * where a looped decoder is on either side (the routed family or the resolved one), the
          resolved family must be the routed one (``_routed_type``), or the run stops
          (``RESOLVED_OTHER_FAMILY``); a change between two families that run each layer once
          goes on exactly as before, as does a snapshot of the routed family;
        * a looped decoder's loop within ``poros.metal.layout.MOST_VISITS``.

        The visit schedule's own config is checked again where it is built
        (``_check_visits_on_metal``): this is the early stop, before the pack.
        """
        import json
        from pathlib import Path

        from poros import metal
        from poros.core.arch_registry import arch_status, registry_type
        from poros.metal import layout
        from poros.moe.carried import declares_visits

        model = self.config.model_name_or_path
        try:
            raw = json.loads((Path(files) / "config.json").read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("not a JSON table")
        except (OSError, ValueError, RecursionError) as exc:
            raise PorosConfigError(
                metal.RESOLVED_UNREAD.format(model=model, error=type(exc).__name__) + ".",
                remediation=metal.RESOLVED_UNREAD_FIX) from None
        kind = registry_type(raw)
        if declares_visits(raw):  # as poros.preflight.start.route gates it
            if metal.refuses_looped(raw):
                from poros.preflight.arch import LoopedOnAMacError, mac_looped, mac_looped_fix

                raise LoopedOnAMacError(f"{model} ({kind}): {mac_looped(raw)}.",
                                        remediation=mac_looped_fix(raw))
            if arch_status(kind) not in ("user_asserted", "validated"):
                from poros.preflight.start import require_arch

                require_arch(kind, "error")
        routed = getattr(self, "_routed_type", None)
        looped = declares_visits(raw) or metal.declares_visits_of(routed)
        if routed is not None and metal.family_of(kind) != metal.family_of(routed) and looped:
            raise PorosConfigError(
                metal.RESOLVED_OTHER_FAMILY.format(model=model, resolved=kind, routed=routed)
                + ".", remediation=metal.RESOLVED_OTHER_FAMILY_FIX)
        visits = layout.visits_past_bound(raw)
        if visits is not None:
            raise PorosConfigError(
                layout.TOO_MANY_VISITS.format(visits=visits, most=layout.MOST_VISITS) + ".",
                remediation=layout.TOO_MANY_VISITS_FIX)

    def _check_loaded_on_metal(self, model: nn.Module) -> None:
        """The model the loader actually loaded, held to the family the route decided on
        (``_routed_type``) wherever either declares visits (a wrapper and its text decoder are
        one family, ``metal.family_of``): a local path switched to another model between the
        pre-pack check and the load is stopped here, before its adapters or its visits. Two
        families that run each layer once are not compared, as before."""
        from poros import metal

        routed = getattr(self, "_routed_type", None)
        config = getattr(model, "config", None)
        text = config.get_text_config() if hasattr(config, "get_text_config") else config
        loaded = getattr(text, "model_type", None)
        if routed is None:
            return
        looped = (metal.declares_visits_of(routed) or metal.declares_visits_of(loaded)
                  or bool(getattr(model, "poros_visits", False)))
        if looped and metal.family_of(loaded) != metal.family_of(routed):
            raise PorosConfigError(
                metal.RESOLVED_OTHER_FAMILY.format(model=self.config.model_name_or_path,
                                                   resolved=loaded, routed=routed) + ".",
                remediation=metal.RESOLVED_OTHER_FAMILY_FIX)

    def _check_visits_on_metal(self, config: Any) -> None:
        """The config the visit schedule is built from (the loaded model's own, whatever the
        loader read), checked as the route and the pre-pack check hold a looped decoder: refused
        where the Mac does not run its visits, not validated unless asserted, its loop within
        ``poros.metal.layout.MOST_VISITS``. Arithmetic on the config: nothing is built first."""
        from poros import metal
        from poros.core.arch_registry import arch_status
        from poros.metal import layout

        text = config.get_text_config() if hasattr(config, "get_text_config") else config
        kind = getattr(text, "model_type", None)
        if metal.refuses_looped(kind):
            from poros.preflight.arch import LoopedOnAMacError, mac_looped, mac_looped_fix

            raise LoopedOnAMacError(
                f"{self.config.model_name_or_path} ({kind}): {mac_looped(kind)}.",
                remediation=mac_looped_fix(kind))
        if metal.runs_visits(kind):
            from poros.moe.carried import CARRIED

            # the family under either of its names: a wrapper's assertion (inkling2_loop) is its
            # decoder's (inkling2_loop_text), which is what a loaded model's config says
            names = [t for t in CARRIED if CARRIED[t] == CARRIED[kind]]
            if not any(arch_status(t) in ("user_asserted", "validated") for t in names):
                from poros.preflight.start import require_arch

                require_arch(kind, "error")
        visits = getattr(text, "visits_per_forward", None)
        if metal.runs_visits(kind) and isinstance(visits, int) and visits > layout.MOST_VISITS:
            raise PorosConfigError(
                layout.TOO_MANY_VISITS.format(visits=visits, most=layout.MOST_VISITS) + ".",
                remediation=layout.TOO_MANY_VISITS_FIX)

    def _attach_attention_on_metal(self) -> None:
        """A looped decoder trains what its CUDA route trains (poros.moe.prepare): the experts and
        the family's own attention adapters (``poros_attach_attention_adapters``, seed + 1, fp32
        ``NativeLoraLinear`` around the frozen raw ``Nf4Linear``), and saves as that run saves
        (``adapter_weights.pt``), so one recipe gives one adapter on either machine. The family's
        attach reseeds every generator torch.manual_seed reaches: a Mac's own is put back."""
        config = self.config
        mps = self.device.type == "mps"
        held = torch.mps.get_rng_state() if mps else None
        self.model.poros_attach_attention_adapters(
            config.lora_rank, config.lora_alpha, config.lora_dropout, config.seed)
        if held is not None:
            torch.mps.set_rng_state(held)
        self._adapter_backend = "native"

    def _setup_visits_on_metal(self) -> None:
        """A looped decoder (a layer run once per pass, poros.moe.inkling2) on the Mac's layer
        manager: every visit, one layer in one pass, is the family's own visit boundary
        (``poros.core.visits``), its bytes pointed at by the manager, read ahead in the visits'
        order. The forward is the decoder's own (``final_hidden``), then the trainer's head."""
        from poros.moe.inkling2.visits import install_visits

        assert self.block_manager is not None and self.model is not None
        self._check_visits_on_metal(self.model.config)
        self._visit_runner = install_visits(self.model, self.block_manager)
        visits = [layer for layer, _ in self._visit_runner.schedule]
        self.block_manager.follow(visits)
        self._keep_loop_layers_on_metal(visits)

    def _keep_loop_layers_on_metal(self, visits: List[int]) -> None:
        """From the SSD store, a looped decoder's loop layers are read at every visit: as many
        as the plan's arithmetic leaves room for on a Mac's GPU, or as the measured run at this
        length, rank and batch shape kept there (``table.layers_to_keep``), are held on the
        device for the run instead, the most visited first, and recorded (ran_compute's
        ``mac_kept_layers``). The developer's ``KEEP_LAYERS_ENV`` can lower that count on a Mac,
        never raise it; off a Mac's GPU (the CPU double), where no Mac's budget applies, it alone
        decides. A device with no room for them keeps none, and the run says why
        (``mac_kept_layers_fallback``)."""
        from poros.metal import KEEP_LAYERS_ENV, device_class, table

        repeated = sorted({v for v in visits if visits.count(v) > 1},
                          key=lambda v: (-visits.count(v), v))
        if not repeated or not hasattr(self.block_manager.source, "keep"):
            return
        said = os.environ.get(KEEP_LAYERS_ENV, "")
        if self.device.type == "mps":
            at = (self.config.model_name_or_path, self.config.max_seq_length, device_class(),
                  self.config.lora_rank, self.config.per_device_batch_size,
                  self.config.gradient_accumulation_steps)
            count = table.layers_to_keep(*at)
            why = table.KEPT_BY_PLAN if table.kept_measured(*at) is None else table.KEPT_AS_MEASURED
            if said.isdigit() and int(said) < count:
                count, why = int(said), f"{KEEP_LAYERS_ENV}={said}"
        elif said.isdigit():
            count, why = int(said), f"{KEEP_LAYERS_ENV}={said}"
        else:
            return
        kept = self.block_manager.keep(repeated[:count])
        fell_back = getattr(self.block_manager.source, "fallback_reason", None)
        self.compute.note(mac_kept_layers=kept, mac_kept_layers_reason=why,
                          **({"mac_kept_layers_fallback": fell_back} if fell_back else {}))
        if fell_back:
            logger.warning("Mac: %s", fell_back)
        elif kept:
            logger.info("Mac: %d loop layers kept on the device (%s): %s", len(kept), why, kept)

    def train(
        self,
        dataset: Union[str, Dataset, DataLoader],
        *,
        steps: Optional[int] = None,
        seq_len: Optional[int] = None,
        eval_dataset: Optional[Union[str, Dataset, DataLoader]] = None,
        resume_from: Optional[str] = None,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Run the training loop.

        Args:
            dataset: HF dataset name, Dataset object, or DataLoader.
            steps: Override max_steps.
            seq_len: Override max_seq_length.
            eval_dataset: Held-out rows, every one scored (their mean loss, as an eval event
                with the rows it scored): before the first step (not again on a resume),
                every ``eval_steps``, at each checkpoint where ``eval_checkpoints`` is on
                (into its eval.json, before the save), and after the last step. The metrics
                then carry ``eval_loss_start`` and ``eval_loss``. An eval pass leaves the
                random generators as they were, so the run trains the same bytes as without
                it. None: nothing is scored; this loop holds no rows out of ``dataset``.
            resume_from: Path to a checkpoint directory written by ``save()``;
                restores adapter weights, optimizer state, RNG state, and the
                step counter, then continues from the next step.
            should_stop: Checked once per optimizer step, after its save and
                eval. When it returns True the trainer writes a checkpoint and
                raises ``PorosCancelledError``.

        Returns:
            Training metrics dict.
        """
        if not self._is_setup:
            raise RuntimeError(
                "Trainer not initialized. Use PorosTrainer.from_pretrained()."
            )

        config = self.config
        if steps is not None:
            config.max_steps = steps
        if seq_len is not None:
            config.max_seq_length = seq_len
            if self._metal:
                from poros.metal import keep

                keep.resize(self)
        # What this run trains on is ``dataset``, whatever the config named: a name goes into the
        # config its checkpoints save, and what it is (a file's contents, as it is read now) into
        # their record, which a resume compares before anything is restored.
        from poros.preflight.resume import trained_on

        if isinstance(dataset, str):
            config.dataset = dataset
        self._dataset_record = trained_on(dataset)
        if getattr(self, "_inkling_choice", None) is not None:  # a looped decoder: the mode
            if resume_from is not None:  # the resume's mode is read from the checkpoint the
                # load will take: a save a kill left at .tmp / .old is adopted first (the same
                # recovery the load runs below, which then finds nothing to do)
                from pathlib import Path as _Path

                from poros.core.checkpoints import recover_checkpoint_dirs

                recover_checkpoint_dirs(_Path(resume_from).absolute().parent)
            self._fit_at_length(resume_from)  # that trains is the resume's, judged at this length
        else:
            self._fit_at_length()  # the GPU fit at the length this run trains at
        if getattr(self, "compute", None) is not None:  # the kernel at that length, before
            self.compute.reconsider_attention()  # any forward (an engine without one: none)
            self.compute.reconsider_run_head()  # and poros.Run's head, likewise
        from poros.preflight.disk import require_output_dir

        require_output_dir(config.output_dir)  # before any data is read: events land there

        # Rebuild the LR scheduler on the EFFECTIVE step count now that the
        # steps override has been applied (the scheduler built at
        # from_pretrained time used the placeholder max_steps=1000; a short run
        # would otherwise train inside warmup at a near-zero LR). Done BEFORE
        # load_checkpoint so a resumed run's restored scheduler state is the
        # last word -- the rebuild swaps in the correct lambda, then the
        # checkpoint restores the step counter on top, leaving resume unchanged.
        # Every run is built on its own length, with warmup_for's cap (warmup_steps, at most
        # about a tenth of the steps), however the length was given: train(steps=), the
        # config's max_steps, or its epochs. An epoch-based run (no max_steps): its length is
        # the data's, ceil(batches x num_epochs / gradient_accumulation_steps) optimizer steps,
        # known once the data is (a run with max_steps set prepares its data where it did).
        if (resume_from is None and not config.init_adapter and self.block_manager is not None
                and not self._adapter_loaded):  # a new run
            self.refuse_table_adapters()
        if resume_from is not None:
            from pathlib import Path as _Path

            from poros.core import template_guard
            from poros.core.checkpoints import recover_checkpoint_dirs

            # a save a kill left at checkpoint-N.tmp / .old is adopted or dropped first, then the
            # rows render at the run's own date: before any is built, below or after the load
            recover_checkpoint_dirs(_Path(resume_from).absolute().parent)
            template_guard.run_date(config, resume_from)
        dataloader = None
        epoch_steps = None
        if config.max_steps <= 0:
            dataloader = self._prepare_dataloader(dataset, config.max_seq_length)
            try:
                epoch_steps = self._epoch_steps(len(dataloader))
            except TypeError:  # an iterable with no length: an epoch of it cannot be counted
                raise PorosConfigError(
                    "The dataset is an iterable with no length, and max_steps is unset: a run "
                    "of epochs needs to count its rows.",
                    remediation="Set max_steps (train(..., steps=N) or max_steps: N).") from None
        effective_steps = config.max_steps if config.max_steps > 0 else (epoch_steps or 1000)
        self._rebuild_lr_scheduler_for_run(effective_steps)

        self._resume_step = 0
        self._held_start = None  # a new run's is scored before its first step
        self._held_changed = False
        if resume_from is None:  # a new run: never into another run's checkpoints
            from poros.core.checkpoints import fresh_run_clash

            if clash := fresh_run_clash(config.output_dir):
                raise PorosConfigError(
                    f"Can't start a new run: {clash}.",
                    remediation="Continue that run with train(..., resume_from=<its checkpoint>) "
                    "(poros train <config> --resume-from latest), or set another output_dir.")
            self.start_from_adapter()  # config.init_adapter: an earlier adapter, a fresh optimizer
            # linear_attention and POROS_LINEAR_ATTENTION set to different modes: a new run is
            # refused (a resume, or a checkpoint loaded before this, runs its recorded mode)
            clash = getattr(getattr(self, "compute", None), "linear_attention_clash", None)
            if clash is not None:
                raise clash
        if resume_from is not None:
            self.load_checkpoint(resume_from)
            from poros.train.evals import read_start

            self._held_start = read_start(resume_from)  # the start it had, not a score on the way
            # A checkpoint saved during step K is written AFTER K's optimizer
            # step, so resume must start at K+1 -- otherwise step K is re-run
            # (duplicate optimizer/scheduler update, wrong data + RNG position).
            self._resume_step = self.global_step + 1
            self._lr_from_schedule()  # this run's schedule, where a larger --steps lengthened it

        # Prepare dataloader
        if dataloader is None:
            dataloader = self._prepare_dataloader(dataset, config.max_seq_length)
        eval_dataloader = None
        if eval_dataset is not None:
            eval_dataloader = self._prepare_dataloader(
                eval_dataset, config.max_seq_length, for_eval=True
            )

        # Emit setup event
        if self._event_writer is not None:
            self._event_writer.emit(
                PorosEvent(
                    event_type="setup",
                    data={
                        "model": config.model_name_or_path,
                        "quantization": config.quantization,
                        "block_size": config.block_size,
                        "steps": config.max_steps,
                        "path": train_path(config),  # sequential, efficient or fast
                        **({"path_reason": config.path_reason} if config.path_reason else {}),
                        "offload_embeddings_and_head": bool(config.offload_embeddings_and_head),
                        **({"offload_reason": config.offload_reason}
                           if config.offload_reason else {}),
                        **({"inputs_reason": config.inputs_reason}
                           if config.inputs_reason else {}),
                        **({"block_size_reason": config.block_size_reason}
                           if config.block_size_reason else {}),
                        **self.compute.record(),
                        "torch_num_threads": torch.get_num_threads(),
                    },
                )
            )

        return self._train_blockwise_adapters(
            dataloader, eval_dataloader=eval_dataloader, should_stop=should_stop
        )

    def evaluate(
        self,
        eval_dataset: Union[str, Dataset, DataLoader],
    ) -> Dict[str, float]:
        """Evaluate and return metrics.

        Args:
            eval_dataset: Evaluation dataset.

        Returns:
            Dict with eval_loss and eval_perplexity.
        """
        dataloader = self._prepare_dataloader(
            eval_dataset, self.config.max_seq_length, for_eval=True
        )
        return self._evaluate_batches(dataloader)

    @property
    def training_metrics(self) -> Dict[str, Any]:
        """Return the full metrics payload from the last train() call."""
        return self._compute_metrics()


_DEFAULT_BLOCK_SIZE = 4


def _expert_format(config: Any) -> Tuple[Optional[str], Optional[str]]:
    """(sized, told): how a MoE run holds its experts where a model has a choice (Inkling 2
    Mini: released or nf4, ``poros.moe.inkling2.formats``), judged before any weight
    downloads, for the checks that size the run; and what the load is told. Where the
    checkpoint's tensor names were read the judgement is certain and the load is told it (a
    refusal comes here, before the download); where only its quantization files or file list
    were, or nothing, the load is told only what was asked and decides from its files, and the
    run records what it held. (None, None) for every other model, which is refused a
    ``moe_expert_format`` it would not use."""
    from poros.core.arch_registry import registry_type
    from poros.core.errors import PorosConfigError
    from poros.plan.configs import read_model_config

    model_json = read_model_config(config.model_name_or_path, config.model_revision) or {}
    model_type = registry_type(model_json)
    if model_type in ("inkling2_loop", "inkling2_loop_text"):
        from poros.moe.inkling2 import formats

        asked = formats.asked_format(config)
        state, certain = formats.state_before_download(
            config.model_name_or_path, config.model_revision, model_json)
        if certain:
            held = formats.decide(state, asked)
            return held, held
        if state is None:
            if asked is None:
                logger.info(formats.NOT_YET)
            return asked or formats.RELEASED, asked
        try:
            return formats.decide(state, asked), asked
        except PorosConfigError:  # a marker may be left over: the load decides from its files
            return asked, asked
    if model_type in ("qwen4_moe", "qwen4_moe_text"):
        from poros.moe.qwen4 import formats as q4_formats

        asked = q4_formats.asked_format(config)
        state, certain = q4_formats.state_before_download(
            config.model_name_or_path, config.model_revision, model_json)
        if certain:
            held = q4_formats.decide(state, asked)
            return held, held
        if state is None:
            return asked or q4_formats.NF4, asked
        try:
            return q4_formats.decide(state, asked), asked
        except PorosConfigError:
            return asked, asked
    if config.moe_expert_format is not None:
        raise PorosConfigError(
            f"moe_expert_format: {config.moe_expert_format} applies to Inkling 2 Mini and Qwen4 "
            f"only; {config.model_name_or_path} holds its experts in NF4.",
            remediation="Leave moe_expert_format unset.")
    return None, None


def _load_revision(config: Any, attempt: Any) -> Optional[str]:
    """The revision a load attempt loads: where a measured placement stands, the commit of the
    snapshot it was judged on (the attempt's), so a fallback load (a checkpoint the streamed
    load cannot take) loads that commit and never a newer one; a local folder is its own pin.
    Otherwise the config's, exactly as before."""
    if getattr(config, "_measured_placement", None) is not None and attempt.sha:
        return attempt.sha
    return config.model_revision


def _inkling_text_models(model: Any) -> list:
    """A looped decoder's text models (poros.moe.inkling2), none for any other model."""
    from poros.moe.inkling2.modeling import Inkling2LoopTextModel

    return [m for m in model.modules() if isinstance(m, Inkling2LoopTextModel)]


def modeling_head_dims(model_json: Optional[dict]) -> Tuple[int, ...]:
    """A looped decoder's head sizes from its config.json (``modeling.config_head_dims``)."""
    from poros.moe.inkling2.modeling import config_head_dims

    return config_head_dims(model_json)


def _run_attention(config: Any, model_type: str,
                   default: Optional[Callable[[], str]] = None, *, opened: Optional[str] = None,
                   history: bool = True) -> str:
    """The Inkling 2 attention a run will train on, before anything loads: eager for every other
    family (the switch does not touch them, so their checks' identities do not change); the
    switch's where it is set; unset, the mode the checkpoint the run opens recorded
    (``opened``: ``Run.open``, ``poros train --resume-from``), else the
    newest complete checkpoint's in the run's folder (a resume in place follows its checkpoint,
    and a new run there is refused), else, a new run, ``default()`` (the trainer's: the card's
    check, ``PorosTrainer._inkling_attention``; none given: eager). A resume from a checkpoint
    whose mode differs from the check's is refused at its load
    (RunCompute.checkpoint_attention)."""
    from pathlib import Path

    from poros.core.checkpoints import list_checkpoints
    from poros.moe.inkling2.formats import FAMILIES
    from poros.moe.inkling2.modeling import attention_setting
    from poros.train.compute import recorded_attention_mode

    if model_type not in FAMILIES:
        return "eager"
    setting = attention_setting()
    if setting is not None:
        return setting
    if opened:  # the checkpoint the run opens, before any history in its folder; unreadable:
        return recorded_attention_mode(opened) or "eager"  # eager, as its load takes it
    folder = getattr(config, "output_dir", None) if history else None  # a replaced folder: none
    found = list_checkpoints(Path(folder)) if folder and Path(folder).is_dir() else []
    if found:
        return recorded_attention_mode(found[-1][1]) or "eager"
    return default() if default is not None else "eager"


def looped_attention_choice(config: Any, device: Any, model_type: str, head_dims: Any, *,
                            checked: bool, for_training: bool, start_known: bool,
                            opened: Optional[str] = None, history: bool = True,
                            before_probe: Optional[Callable[[], None]] = None) -> Dict[str, Any]:
    """The Inkling 2 attention one construction's inputs give (``_run_attention``), cached
    nowhere: ``opened`` the checkpoint the run opens, ``history`` False for a start that
    replaces its folder (poros train --overwrite: the folder's checkpoints are cleared, not
    resumed). The default, a new training run's only, checks the card: first ``before_probe``
    (poros train's process settings, applied only where a probe runs), then the run's
    determinism (``enforce_determinism`` where the config asks for it)."""
    decided: Dict[str, Any] = {}

    def default() -> str:
        if not for_training:  # an evaluation or an export: not a new run, eager as before
            return "eager"
        if checked and not start_known:
            return "eager"  # a bare trainer's or Run.create's check: eager, as before
        from poros.moe.inkling2.modeling import default_attention

        if torch.cuda.is_available():
            if before_probe is not None:
                before_probe()
            if getattr(config, "deterministic", False):
                enforce_determinism(fill_uninitialized=bool(
                    getattr(config, "fill_uninitialized_memory", False)))
        dims = head_dims() if callable(head_dims) else head_dims  # a callable, or the sizes
        decided.update(default_attention(device, getattr(torch, config.torch_dtype), dims))
        return decided["mode"]

    mode = _run_attention(config, model_type, default, opened=opened, history=history)
    return {"mode": mode, "default": decided or None}


def decide_looped_attention_before_the_plan(
        config: Any, model_type: Optional[str], *, opened: Optional[str] = None,
        replacing: bool = False,
        before_probe: Optional[Callable[[], None]] = None) -> Optional[Dict[str, Any]]:
    """``poros train`` on a CUDA card: a looped decoder's attention decided before its fit check
    (the plan judges the attention the run will take), on the trainer's device, from this
    start's inputs (``opened``: its --resume-from checkpoint, else the folder history it
    resumes, none where it ``replacing`` the folder, else the default: the start is known
    here). Returned, for poros train to give its plan gate and its one trainer construction
    (``AttentionStart.decided``); None for any other family, or where no CUDA device is
    available (nothing is read or probed)."""
    from poros.moe.inkling2.formats import FAMILIES

    if model_type not in FAMILIES or not torch.cuda.is_available():
        return None
    from poros.core.arch_registry import asserted_moe_types
    from poros.plan.configs import read_model_config

    return looped_attention_choice(
        config, torch.device("cuda:0"), model_type,
        lambda: modeling_head_dims(read_model_config(config.model_name_or_path,
                                                     config.model_revision)),
        checked=model_type in asserted_moe_types(), for_training=True, start_known=True,
        opened=opened, history=not replacing, before_probe=before_probe)


@dataclasses.dataclass(frozen=True)
class AttentionStart:
    """What a looped decoder's attention is decided from, given to one trainer construction as
    an argument (``from_pretrained(attention=...)``), never kept on a config: the checkpoint the
    run opens, whether its start is known before the setup (poros train, Run.open: where an
    on-card check runs, only then is the fused default taken; never Run.create or a bare
    PorosTrainer, whose later load may bring a checkpoint the setup never saw), whether it
    replaces its folder, and poros train's decision where it made one."""

    checkpoint: Optional[str] = None
    start_known: bool = False
    replacing: bool = False
    decided: Optional[Dict[str, Any]] = None

"""``poros.Run``: a training run you drive one step at a time.

Four verbs, named like Tinker's, over the streamed QLoRA engine (dense or
MoE, picked from the architecture registry as ``PorosTrainer`` does):

    run = poros.Run.create("Qwen/Qwen3-8B")
    data = poros.data.chats("chats.jsonl", run.tokenizer)
    for step in run.steps(600):
        run.forward_backward(data.batch(step))
        run.optim_step()
    run.save()

``forward_backward`` streams the base once and accumulates gradients;
``optim_step`` applies them. ``steps`` is the loop's spine: it starts from
the resume point, saves every ``save_steps``, honours a stop request, and
ends the run. A loop written this way is resumable, stoppable and drawn by
the CLI with no extra code.

The run is its folder (``run.dir``): events.jsonl, checkpoint-N/, the
adapter. Everything here goes through the engine's own forward, backward,
optimizer, checkpoint and event code, so the parity guarantees, resume and
the receipts are the engine's.
"""

from __future__ import annotations

import contextlib
import json
import math
import time
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

import torch

from poros.core import checkpoints
from poros.core.config import PorosConfig, config_fields
from poros.core.errors import (
    PorosCancelledError,
    PorosConfigError,
    PorosOOMError,
    PorosStepCheckError,
)
from poros.core.events import PorosEvent
from poros.train.batch import Batch, Output
from poros.train.evals import (
    held_rows,
    last_score,
    read_start,
    saves_at,
    scores_at,
    scoring_out_of_memory,
    settle_start,
)
from poros.train.evals import kept_rng as _kept_rng
from poros.train.loop import abandon_visit_witness
from poros.train.trainer import PorosTrainer

LossArg = Union[str, Callable[..., Any]]

#: The refusal of an update one of whose forward_backward calls stopped after its backward
#: began (an interrupt or an error the caller caught): the update is dropped, not applied.
UPDATE_BROKEN = ("A forward_backward() call in this update ended early after gradients started "
                 "accumulating, so optim_step() discarded the update instead of applying it.")
UPDATE_BROKEN_FIX = "Repeat all forward_backward() calls for this update, then call optim_step()."


def token_logprobs(logits: torch.Tensor, batch: Batch, spend: bool = False) -> torch.Tensor:
    """``[B, T]`` log p(target_token), computed in float32 a chunk of positions at a time
    (``_TokenLogprobs``, and its ``spend``), so no ``[T, vocab]`` float buffer exists at once. 0
    on padding."""
    t = batch.tensors(logits.device)
    return _TokenLogprobs.apply(logits, t["target"], spend) * t["mask"]


def _own_loss(fn: Any) -> bool:
    """One of ``poros.losses``: it draws nothing random and goes back once."""
    return getattr(fn, "__module__", "") == "poros.losses"


#: Bytes of one chunk's float32 log-softmax in ``_TokenLogprobs`` (64 positions at a 256K vocab);
#: its backward holds three such.
LOGPROB_CHUNK_BYTES = 64 * 2**20


def _logprob_chunks(logits: torch.Tensor) -> Iterator[Tuple[int, slice]]:
    """``(row, positions)`` chunks of ``logits``: ``LOGPROB_CHUNK_BYTES`` of float32 at most, and
    a quarter of a row at most, so a chunk's few float32 buffers never outweigh one row's. On a
    Mac's GPU each row whole: Metal rounds a chunk's log-softmax otherwise (``_TokenLogprobs``)."""
    rows, length, vocab = logits.shape
    step = max(1, min(LOGPROB_CHUNK_BYTES // (4 * vocab), -(-length // 4)))
    if logits.device.type == "mps":
        step = max(1, length)
    for i in range(rows):
        for a in range(0, length, step):
            yield i, slice(a, a + step)


def _chunk_logprobs(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return -torch.nn.functional.cross_entropy(logits.float(), target, reduction="none")


def _metal_row_grad(logits: torch.Tensor, target: torch.Tensor, g: torch.Tensor,
                    out: torch.Tensor) -> None:
    """The gradient autograd gives ``_chunk_logprobs(logits, target)`` for ``g``, bit for bit, into
    ``out``: on Metal only the sum inside the log-softmax rounds by the tensor's shape. That is
    taken of the whole row, and ``onehot(target) g - softmax g`` of it 64 positions at a time,
    where autograd holds two more float32 [T, vocab] buffers (a 30B MoE at 1,024 tokens on a 16 GB
    Mac: swap past the memory guard's stop). The one-hot is a comparison: a Mac trains with
    deterministic algorithms on, and ``scatter`` has none there."""
    lp = torch.nn.functional.log_softmax(logits.float(), dim=-1)
    g = g.masked_fill(target == -100, 0)  # cross_entropy's ignored target
    ids = torch.arange(lp.shape[1], device=lp.device)
    for a in range(0, lp.shape[0], 64):
        c = slice(a, a + 64)
        w = g[c, None]
        out[c] = (ids == target[c, None]) * w - torch.exp(lp[c]) * w


class _TokenLogprobs(torch.autograd.Function):
    """``-cross_entropy(logits[i].float(), target[i])`` of each row, a chunk of positions at a
    time: each position's log-softmax is its own, and on CUDA and the CPU, as tested, a chunk's are
    the whole row's bits. On Metal they are not, forward or backward (up to 2e-6 in a log
    probability), and the certified Mac adapters stand on the whole row's: there the log-softmax is
    a whole row's (``_logprob_chunks``) and only its gradient goes in chunks
    (``_metal_row_grad``). It keeps the logits as they came, not their float32 log-softmax, and
    its backward takes each chunk's gradient through the same ops again, cast to the logits' dtype
    as the float copy's backward casts it. A row of T positions held 3 float32 [T, vocab] buffers
    at once (2,048 positions at a 248K vocab: 5.7 GiB); now the logits' gradient, in their dtype,
    and a chunk's float32 ones. ``spend``: off a Mac, the gradient is written over the logits, for
    a caller that reads them nowhere else and goes back once."""

    @staticmethod
    def forward(ctx, logits, target, spend=False):
        out = torch.empty(logits.shape[:2], dtype=torch.float32, device=logits.device)
        for i, c in _logprob_chunks(logits):
            out[i, c] = _chunk_logprobs(logits[i, c], target[i, c])
        ctx.save_for_backward(logits, target)
        ctx.spend = spend and logits.device.type != "mps"
        return out

    @staticmethod
    def backward(ctx, g):
        logits, target = ctx.saved_tensors
        rows = logits.shape[0]
        if ctx.spend:
            grad = logits.detach()
        else:
            grad = torch.zeros_like(logits) if rows > 1 else torch.empty_like(logits)
        if logits.device.type == "mps":
            for i in range(rows):
                _metal_row_grad(logits[i], target[i], g[i], grad[i])
            return grad, None, None
        for i, c in _logprob_chunks(logits):
            with torch.enable_grad():
                x = logits[i, c].detach().requires_grad_()
                (gx,) = torch.autograd.grad(_chunk_logprobs(x, target[i, c]), x, g[i, c])
            # several rows: each row's gradient was added to the others' zeros (a -0.0 became 0.0)
            grad[i, c] = gx if rows == 1 else gx + 0.0
        return grad, None, None


def chunked_head(engine: Any) -> bool:
    """Whether ``poros.Run`` takes its log probabilities through the chunked head
    (``hidden_logprobs``), never the [tokens, vocab] logits: where the run's loss runs in chunks
    (``DeviceHead.softcap_loss``) or its run head was chosen chunked (``DeviceHead.run_head``,
    poros.core.compute.head_choice); ``DeviceHead.chunked_run``."""
    return bool(getattr(getattr(engine, "head", None), "chunked_run", False))


def _cap(engine: Any) -> Optional[float]:
    """The soft cap the chunked head applies: the chunked loss's, else the model's own final
    logit soft cap where it has one (the full logits apply it), else None."""
    cap = getattr(engine.head, "softcap_loss", None)
    if cap is None:
        own = getattr(engine, "_final_logit_softcapping", None)
        cap = own() if callable(own) else None
    return None if cap is None else float(cap)


def _head_inputs(engine: Any, rows: torch.Tensor, *,
                 normed: bool) -> Tuple[torch.Tensor, torch.Tensor, Any]:
    """The chunked head's inputs for ``rows`` and whether its GEMM is the dense one: a MoE
    model's own (its dtype); a dense chunked loss's (the fused head's, ``dense_head_inputs``);
    else the full logits' own fp32 head (``plain_head_inputs``), on fp16 tensor cores where
    ``DeviceHead.head16`` takes its table ("f16")."""
    if _moe(engine):
        return (*engine.head.moe_head_inputs(rows, normed=normed), False)
    if engine.head.softcap_loss is not None:
        return (*engine.head.dense_head_inputs(rows), True)
    hidden, weight = engine.head.plain_head_inputs(rows, normed=normed)
    pick = getattr(engine.head, "head16", None)  # fp16 tensor cores (head16), decided once
    if callable(pick) and _cap(engine) is None and pick(weight):
        from poros.core.fused.head import F16

        return hidden, weight, F16
    return hidden, weight, True


def _moe(engine: Any) -> bool:
    """A ``poros.moe`` model (its own head inputs, in its dtype), told as ``DeviceHead.loss``
    tells it: by its expert store, never by ``block_manager``, which block-major MoE sets for the
    length of an update."""
    return getattr(getattr(engine, "model", None), "_poros_moe_store", None) is not None


def hidden_logprobs(engine: Any, hidden: torch.Tensor, batch: Batch, *,
                    normed: bool) -> torch.Tensor:
    """``token_logprobs`` from the decoder's output ``hidden`` (``normed``: the final norm's
    output already) through the chunked head (``poros.core.fused.head.head_token_logprobs``):
    [B, T] log p(target_token), 0 on padding."""
    from poros.core.fused.head import head_token_logprobs

    t = batch.tensors(hidden.device)
    hidden, weight, dense = _head_inputs(engine, hidden, normed=normed)
    lp = head_token_logprobs(hidden, weight, t["target"], _cap(engine), dense)
    return lp * t["mask"]


def _hidden(engine: Any, feed: Dict[str, torch.Tensor], *,
            train: bool) -> Tuple[torch.Tensor, bool]:
    """The decoder's output for ``feed`` and whether the final norm is in it: a streamed MoE
    model's decoder (the norm's output, as transformers' decoders give it), else the last block's
    output (the blockwise forward, ``hidden_only``)."""
    batch = {"input_ids": feed["input_ids"], "attention_mask": feed["attention_mask"]}
    if _moe(engine) or engine.block_manager is None:
        # This takes the MoE wrapper's forward to be its decoder, then the final norm (in
        # last_hidden_state) and the head: true of the looped decoder (poros.moe.inkling2,
        # Inkling2LoopForCausalLM.forward) and of transformers' causal-LM wrappers. A head is
        # chunked only where softcap_loss_refusal passed, which asks for a callable get_decoder
        # and no router loss beside the head's (DeviceHead.loss and the classic loop take the
        # same decoder output).
        return engine.model.get_decoder()(**batch).last_hidden_state, True
    forward = engine._forward_train_logits if train else engine._forward_eval_logits
    return forward(batch, hidden_only=True)[0], False


def _first_pass(engine: Any, slices: List[Any]) -> None:
    """Tell the run's compute how many rows its first pass holds (a pair's two included),
    before that pass's forward: its choices then rest on the real rows
    (``RunCompute.first_pass``)."""
    compute = getattr(engine, "compute", None)
    if compute is not None and slices and hasattr(compute, "first_pass"):
        compute.first_pass(len(slices[0][0]))


def scored_logprobs(engine: Any, sub: Batch, *, look: bool = True) -> Tuple[Any, torch.Tensor]:
    """A slice's no-grad scoring pass, as ``Run.forward`` and ``poros eval`` take it: its logits
    (``ends`` reads them; None where none are kept) and ``token_logprobs``, in this order: a
    Mac's long rows (no whole logits, where nothing reads them: ``look`` false), then the
    chunked head where the run's loss runs in chunks (``chunked_head``: only the rows asked of
    the logits, ``_RowLogits``), else the whole logits as before."""
    feed = sub.tensors(engine.device)
    if getattr(engine, "_metal", False) and not look:  # long rows on a Mac: no whole logits
        from poros.metal.chunked import run_eval_logprobs

        lp = run_eval_logprobs(engine, feed, sub)
        if lp is not None:
            return None, lp
    if chunked_head(engine):
        hidden, normed = _hidden(engine, feed, train=False)
        return _RowLogits(engine, hidden, normed), hidden_logprobs(engine, hidden, sub,
                                                                   normed=normed)
    logits, _ = engine._forward_eval_logits(
        {"input_ids": feed["input_ids"], "attention_mask": feed["attention_mask"]})
    return logits, token_logprobs(logits, sub)


# What a look at a chunked head's pass may ask of its logits (``_scored_pass``'s ``look``, poros
# eval's turn ends): an internal error, not user copy.
ROW_LOGITS_ONLY = ("a chunked head's scoring pass keeps no [tokens, vocab] logits: its look "
                   "callback may read logits[row, positions] only")


class _RowLogits:
    """The few logits ``poros.ends.read`` asks of a chunked head's pass (``logits[j, positions]``),
    computed for those rows alone, capped as the head caps them."""

    def __init__(self, engine: Any, hidden: torch.Tensor, normed: bool) -> None:
        self._engine, self._hidden, self._normed = engine, hidden, normed

    def __getitem__(self, key: Any) -> torch.Tensor:
        from poros.core.fused.head import HeadTokenLogprobs

        if not (isinstance(key, tuple) and len(key) == 2 and isinstance(key[0], int)):
            raise TypeError(ROW_LOGITS_ONLY)
        j, positions = key
        engine = self._engine
        rows = self._hidden[j, positions]
        rows, weight, dense = _head_inputs(engine, rows, normed=self._normed)
        # the chunked head's own GEMM (a compact head multiplies as its bf16 halves): no second,
        # widened copy of the table, and the arithmetic of the scored log probabilities
        logits = HeadTokenLogprobs._logits(rows, weight, dense)
        return HeadTokenLogprobs._capped(logits, _cap(engine))[0]


class _Head:
    """One microstep's head for the block-major drivers: the caller's loss on ``token_logprobs``
    of the logits (``__call__``), or, for a chunked head, of the decoder's output
    (``from_hidden``), weighted by the slice's share."""

    def __init__(self, engine: Any, sub: Batch, rows: List[int], share: float, fn: Any,
                 loss_args: Dict[str, Any], parts: List[Any]) -> None:
        self.engine, self.sub, self.rows, self.share = engine, sub, rows, share
        self.fn, self.loss_args, self.parts = fn, loss_args, parts
        self.own_loss = _own_loss(fn)

    def __call__(self, logits: torch.Tensor) -> torch.Tensor:
        return self._finish(token_logprobs(logits, self.sub, spend=self.own_loss))

    def from_hidden(self, hidden: torch.Tensor, *, normed: bool) -> torch.Tensor:
        return self._finish(hidden_logprobs(self.engine, hidden, self.sub, normed=normed))

    def _finish(self, lp: torch.Tensor) -> torch.Tensor:
        out = self.fn(lp, self.sub, **self.loss_args)
        self.parts.append((self.share, self.rows, float(out.value.detach()), out.metrics,
                           lp.detach()))
        return out.value * self.share



#: What Run.open gives the one engine it builds to decide a looped decoder's attention from
#: (poros.train.trainer.AttentionStart: the checkpoint it opens, a known start), for the length
#: of that construction only (Run._loaded reads it); never kept on a config.
_OPEN_START: ContextVar = ContextVar("poros_run_open_attention_start", default=None)

def _guarded(made: Callable) -> Callable:
    """A pass of a Mac's run that trains nothing (held-out rows, a reference): under the memory
    guard before ``steps`` too, which takes that guard's start and peak on. A stop in it drops the
    update in progress, whose gradients it cleared, and keeps the updates before it."""
    @wraps(made)
    def under(self: "Run", *args: Any, **kwargs: Any) -> Any:
        engine = self._engine
        whole = self._next > 0 and not self._micro  # no update half made
        dog = engine._watchdog
        own = not self._stepped and not (dog is not None and dog.live)
        if own:
            engine._start_watchdog(self._guard)
        if engine._watchdog is None:  # not a Mac
            return made(self, *args, **kwargs)
        try:
            out = made(self, *args, **kwargs)
            if own:
                engine._scoring_boundary()
            return out
        except PorosOOMError:
            self._discard()
            if engine._watchdog is not None and engine._watchdog.live:
                try:
                    engine._stop_if_out_of_memory(save=whole)
                finally:  # told: a notebook, whose error keeps ``steps`` suspended, lives on
                    if engine._watchdog.fired.is_set():
                        engine._stop_watchdog()
            raise
        finally:
            if own:
                engine._stop_watchdog()
                dog = engine._watchdog  # one that fired hands on nothing: its error said to free
                self._guard = None if dog.fired.is_set() else dog  # memory and go on

    return under


class Run:
    """A run you drive: ``forward_backward``, ``optim_step``, ``save``, ``steps``."""

    _guard: Any = None  # on a Mac: the memory guard of its last pass before ``steps``
    _stepped = False

    def __init__(self, engine: PorosTrainer, tokenizer: Any = None) -> None:
        self._engine = engine
        self.tokenizer = tokenizer
        self._next = 0  # the next optimizer step's index
        self._first = 0  # the first step this loop trains: its progress line is always said
        self._micro = 0  # micro-batches run since the last optim_step (keyed MoE states)
        self._total: Optional[int] = None
        self._pending: List[Output] = []
        # a forward_backward stopped after its gradients began to add up, with no result for
        # them: the update in progress cannot be applied (optim_step drops it)
        self._broken = False
        self._backward_began = False
        self._trained = 0.0  # positions run since the last optim_step, as history.tokens counts
        self._step_started: Optional[float] = None
        self._counters_reset = False
        self._said_saved: Optional[str] = None  # the checkpoint whose place was last printed

    # ── Making one ─────────────────────────────────────────────────────

    @classmethod
    def create(
        cls,
        model: str,
        *,
        rank: int = 32,
        alpha: Optional[int] = None,
        length: int = 2048,
        lr: float = 2e-4,
        output_dir: Optional[str] = None,
        dataset: Optional[str] = None,
        config: Optional[PorosConfig] = None,
        tokenizer: Any = None,
        check_fit: bool = True,
        check_host_ram: bool = True,
        **settings: Any,
    ) -> "Run":
        """Load ``model`` as NF4, attach LoRA, set up streaming.

        ``dataset`` says what your loop trains on: the file (or folder, Hub id) its rows come
        from. The run reads no rows from it. Its checkpoints record it, a file by its contents,
        so ``open`` can check a resume reads the same data, wherever the file is by then. A
        loop that names none still trains, and its resume says it could not be checked.

        ``init_adapter=<checkpoint or run folder>`` starts this new run from an earlier
        run's adapter, with a fresh optimizer and schedule: more or other data after a run.
        It needs the same base, rank and target modules (refused before the download), and
        an ``output_dir`` of its own; ``alpha`` and the target modules, unset, are the adapter's.

        ``settings`` are any other ``PorosConfig`` fields. ``config`` replaces
        all of them (and ``rank``/``alpha``/``length``/``lr``). ``tokenizer``
        defaults to the model's own. ``check_fit`` / ``check_host_ram``: False
        skips that refusal before the download (``PorosTrainer.from_pretrained``'s).
        A new run: an ``output_dir`` another run left checkpoints in is refused
        before the download (``open`` continues that run), and so is one that cannot
        be created or written.
        """
        from poros.preflight.resume import SAME_SETTINGS, start_from

        _refuse_unread(settings)
        if config is None:
            config = PorosConfig(
                model_name_or_path=model,
                lora_rank=rank,
                **({"lora_alpha": alpha} if alpha is not None else {}),
                max_seq_length=length,
                learning_rate=lr,
                **({"output_dir": output_dir} if output_dir else {}),
                **({"dataset": dataset} if dataset else {}),
                **settings,
            )
            # init_adapter: the alpha and the target modules it trained with, where none is named
            start = start_from(config)
            if "lora_alpha" not in config.model_fields_set:
                config.lora_alpha = 2 * rank
        else:
            start = start_from(config, adopt=())
            if config.lora_target_modules is None and start.said.get(
                    "lora_target_modules") in ("experts", ["experts"]):  # its experts alone
                config.lora_target_modules = "experts"
        from poros.core.compute import linear_attention_forced
        from poros.preflight.disk import require_output_dir

        # a new run: linear_attention and POROS_LINEAR_ATTENTION set to different modes are
        # refused before the download (Run.open, a continuation, runs its checkpoint's mode)
        linear_attention_forced(config)
        require_output_dir(config.output_dir)  # a new run writes its folder: before the download
        _refuse_another_runs_folder(config.output_dir)
        if start.clash:  # init_adapter: its base and shape, before the download
            fix = start.clash.fix or SAME_SETTINGS
            raise PorosConfigError(f"Can't start from this adapter: {start.clash}.",
                                   remediation=f"{fix[0].upper()}{fix[1:]}.")
        if start.checkpoint:
            config.init_adapter = start.checkpoint  # a run's folder named its newest
        from poros.preflight.start import named_tables, tables_refusal

        if not config.init_adapter and named_tables(config):
            raise tables_refusal(named_tables(config))
        run = cls._loaded(model, config, tokenizer, check_fit, check_host_ram)
        if config.init_adapter:  # its weights; the optimizer and schedule are this run's, fresh
            run._engine.start_from_adapter()
        elif getattr(run._engine, "block_manager", None) is not None:
            run._engine.refuse_table_adapters()
        return run

    @classmethod
    def _loaded(cls, model: str, config: PorosConfig, tokenizer: Any, check_fit: bool = True,
                check_host_ram: bool = True, attention: Any = None) -> "Run":
        config.tell_head("run")  # its head as head_choice decides it (poros.plan.make.run_head)
        attention = attention or _OPEN_START.get()  # Run.open's, for this construction only
        given = {"attention": attention} if attention is not None else {}
        engine = PorosTrainer.from_pretrained(model, config=config, check_fit=check_fit,
                                              check_host_ram=check_host_ram, **given)
        return cls(engine, tokenizer if tokenizer is not None else _load_tokenizer(config))

    @classmethod
    def open(cls, path: Union[str, Path], *, tokenizer: Any = None, **settings: Any) -> "Run":
        """Reopen a run folder (its newest checkpoint) or one checkpoint, with
        its adapter, optimizer, schedule, RNG and step. ``steps(n)`` with a
        larger ``n`` trains a finished run further.

        A run created with ``dataset=`` is checked against it here: the file's contents now
        against what the checkpoint recorded (another file is refused). ``dataset=`` here says
        where that file is now, if it moved.

        The folder says what the run trained with: its base, its adapter's shape, its data. It
        does not say what only you can: ``trust_remote_code=True`` here, and nothing in the
        folder, lets the base's own code run; a push goes where you say; and the run writes
        into the folder it was opened from, wherever that is now, unless ``output_dir=`` names
        another. Its ``store_path`` is read where a store of this model already is, and never
        written: with none there, ``store: ssd`` builds at the default place
        (``~/.poros/sss``) and says so, unless ``store_path=`` names another."""
        ckpt = _checkpoint_in(Path(path))
        raw = json.loads((ckpt / "poros_config.json").read_text())
        saved = config_fields(raw)
        for name in _NOT_THE_FOLDERS:
            saved.pop(name, None)
        saved.update(settings)
        if saved.get("lora_target_modules") is None:  # a MoE run from before 1.0.5: experts
            from poros.moe.legacy import recorded_targets

            if recorded_targets(None, ckpt) is not None:
                saved["lora_target_modules"] = "experts"
        from poros.stores import recorded_store

        # its store_path is read where a store of this model is, and never written
        saved, build_path = recorded_store(saved, given=settings)
        config = PorosConfig(**saved)
        config._store_build_path = build_path
        from poros.preflight.resume import resumed_compute

        # the head and loss it ran: what the plan before the load sizes
        resumed_compute(config, raw)
        if "output_dir" not in settings:
            config.output_dir = str(_run_folder(ckpt))  # keep writing into the run's folder
        from poros.metal.longrow import adopt_checkpoint_here

        adopt_checkpoint_here(config, str(ckpt))  # a Mac: its check sizes the checkpoint's paths
        from poros.train.trainer import AttentionStart

        # its checkpoint's attention, before the check chooses arms, given to this one engine.
        # Where an on-card check runs, the Inkling attention's fused default is taken only for a
        # start known before the setup: poros train and Run.open (its checkpoint is seen), never
        # Run.create or a bare PorosTrainer, whose later load() may bring an outside checkpoint.
        # (scoped to this one _loaded call, never kept on the config)
        held = _OPEN_START.set(AttentionStart(checkpoint=str(ckpt), start_known=True))
        try:
            run = cls._loaded(config.model_name_or_path, config, tokenizer)  # no new run: no clash
        finally:
            _OPEN_START.reset(held)
        run._declare_data()  # what the loop said it trains on, before the load compares it
        run.load(ckpt)
        return run

    def _declare_data(self) -> None:
        """What this run's loop trains on, where it said (``dataset=``; a recipe's config):
        taken as it is now, a file by its contents, for the checkpoints' record and a resume's
        check. Once: what was taken when the run read it stands."""
        engine = self._engine
        if engine._dataset_record is None and self.config.dataset is not None:
            from poros.preflight.resume import trained_on

            engine._dataset_record = trained_on(self.config.dataset)

    def rows_at_most(self, length: int) -> None:
        """No row this run trains on is longer than ``length`` tokens (its loop read every row):
        the expert cache sizes for updates of rows up to that long, not up to max_seq_length
        (poros.train.compute ``data_length``). A longer update than said drops the cache for the
        run, as one beyond its full shape does."""
        # a Mac pads every pass to max_seq_length (``_slices``)
        if length > 0 and self._engine.device.type != "mps":
            self._engine.compute.data_length = int(length)

    @classmethod
    def from_trainer(cls, trainer: PorosTrainer, tokenizer: Any = None) -> "Run":
        """Drive an engine that is already set up (tests, notebooks)."""
        return cls(trainer, tokenizer)

    # ── What it is ─────────────────────────────────────────────────────

    @property
    def config(self) -> PorosConfig:
        return self._engine.config

    @property
    def dir(self) -> Path:
        return Path(self._engine.config.output_dir)

    @property
    def device(self) -> torch.device:
        return self._engine.device

    @property
    def step(self) -> int:
        """Optimizer steps taken so far."""
        return self._next

    @property
    def metrics(self) -> Dict[str, Any]:
        """The run's summary so far (the receipt's numbers)."""
        return self._engine._compute_metrics()

    # ── The four verbs ─────────────────────────────────────────────────

    def _warm(self, batch: Batch) -> None:
        """A later step's batch, hinted now: a model that gathers per-token rows from a table on
        disk (Qwen4's PLE n-grams) starts reading their pages while this step trains, so that
        step does not wait on the disk. Nothing else is done with it; no value changes."""
        find = getattr(self._engine, "_get_decoder_backbone", None)  # the module with the layers
        backbone = find() if find is not None and self._engine.model is not None else None
        warm = getattr(backbone, "poros_warm_ple", None)
        if warm is not None:
            warm([d.tokens for d in batch.datums])

    def forward_backward(
        self, batch: Batch, loss: LossArg = "cross_entropy", **loss_args: Any
    ) -> Output:
        """Stream the base, apply ``loss``, backpropagate. Gradients add up
        across calls until ``optim_step``.

        The batch goes through the GPU ``per_device_batch_size`` rows (or
        pairs) at a time, each slice's loss weighted by its share of the
        rows, so a large batch costs time, not memory: the same trade the
        fit check plans for. ``Output`` covers the whole batch.
        """
        from poros import losses

        engine = self._engine
        fn = losses.get(loss)
        self._ensure_counters()
        if self._step_started is None:
            self._step_started = time.perf_counter()
        parts = []
        self._backward_began = False
        engine._adapter_grads_began = False  # the block-major driver sets it (block_major.py)
        engine.begin_passes(self._next, self._micro)
        try:
            slices = self._slices(batch)
            _first_pass(engine, slices)  # the run's choices from its real rows, before a forward
            self._micro += len(slices)
            if self._block_major(slices, batch, fn, loss_args, parts):
                slices = []  # every microstep ran through the block-major driver
            for g, (sub, rows) in enumerate(slices):
                engine.before_pass(g)
                feed = sub.tensors(engine.device)
                engine.sss_pass_begins(feed)
                lp = None
                if engine._metal:  # long rows on a Mac: log p(target) a chunk of logits at a time
                    from poros.metal.chunked import run_logprobs

                    lp = run_logprobs(engine, feed, sub)
                if lp is None and chunked_head(engine):  # the head a chunk of rows at a time
                    hidden, normed = _hidden(engine, feed, train=True)
                    lp = hidden_logprobs(engine, hidden, sub, normed=normed)
                    del hidden
                if lp is None:
                    logits, _ = engine._forward_train_logits(
                        {"input_ids": feed["input_ids"], "attention_mask": feed["attention_mask"]}
                    )
                    lp = token_logprobs(logits, sub, spend=_own_loss(fn))
                    del logits
                out = fn(lp, sub, **loss_args)
                share = len(rows) / len(batch)
                self._backward_began = True
                (out.value * share).backward()
                engine.sss_pass_ends()  # an SSD store's schedule, as the classic loop's pass
                parts.append((share, rows, float(out.value.detach()), out.metrics, lp.detach()))
            if slices:
                engine.end_passes()
            # the call's result, kept with its counts: until it is in _pending, a stop here
            # leaves this call's gradients with no result, as one in its passes does
            result = _join(parts, batch)
            engine.history.tokens += batch.tokens
            self._trained += batch.tokens
            self._pending.append(result)
        except torch.cuda.OutOfMemoryError as exc:
            engine.release_visit_outputs()
            abandon_visit_witness(engine)
            self._discard()  # before a Mac's error is said: the update is gone either way
            engine._raise_if_mps_oom(exc)
            from poros.train.compute import out_of_memory

            raise out_of_memory(engine, block_size=engine.config.block_size,
                                seq_len=engine.config.max_seq_length) from exc
        except BaseException as exc:
            # the update is not discarded here (the caller may go on): the witness lets go of
            # what it kept, and keeps this update's flags and counts, so a flag from an earlier
            # micro-batch, or the visits this one never compared, still stop optim_step; and one
            # stopped after its backward began left gradients with no result: optim_step drops
            # the update rather than apply them
            if self._backward_began or getattr(engine, "_adapter_grads_began", False):
                self._broken = True
            engine.release_visit_outputs()
            if _kernel_failed(exc):  # the run cannot go on: nor can this update
                self._discard()
                raise
            if isinstance(exc, RuntimeError):  # mps: the allocator's OOM is a plain RuntimeError
                try:
                    engine._raise_if_mps_oom(exc)
                except PorosOOMError:  # dropped at once, as CUDA's out-of-memory error is
                    abandon_visit_witness(engine)
                    self._discard()
                    raise
            raise
        return result

    @_guarded
    def forward(
        self, batch: Batch, loss: LossArg = "cross_entropy", **loss_args: Any
    ) -> Output:
        """The same pass without gradients, in eval mode: eval loss,
        reference logprobs, scoring."""
        from poros import losses

        try:
            return self._scored_pass(batch, losses.get(loss), loss_args)
        except torch.cuda.OutOfMemoryError as exc:
            from poros.train.compute import looped_fused, out_of_memory

            # a looped decoder's run on the fused expert kernels: the error names the reference
            # compute among its fixes, as a training pass's does; any other run's error goes on
            # as it was
            if not looped_fused(self._engine):
                raise
            raise out_of_memory(self._engine, block_size=self._engine.config.block_size,
                                seq_len=getattr(self._engine.config, "max_seq_length",
                                                None)) from exc

    @torch.no_grad()
    def _scored_pass(self, batch: Batch, fn: Callable[..., Any], loss_args: Dict[str, Any],
                     look: Optional[Callable[..., None]] = None) -> Output:
        """``forward``'s pass. ``look(logits, logprobs, slice)`` reads each slice's logits before
        they go: a turn's end, from the pass that scores the loss. Where the head is chunked
        (``chunked_head``) ``logits`` answers ``logits[row, positions]`` alone (``_RowLogits``,
        the rows asked); anything else raises ``TypeError``."""
        engine = self._engine
        model = engine.model
        was_training = model.training
        model.eval()
        parts = []
        try:
            slices = self._slices(batch)
            _first_pass(engine, slices)
            for sub, rows in slices:
                engine._scoring_boundary()
                logits, lp = scored_logprobs(engine, sub, look=look is not None)
                if look is not None and logits is not None:
                    look(logits, lp, sub)
                del logits
                out = fn(lp, sub, **loss_args)
                parts.append((len(rows) / len(batch), rows, float(out.value), out.metrics, lp))
        except BaseException as exc:
            if _kernel_failed(exc) or (isinstance(exc, PorosOOMError)
                                       and engine.device.type == "mps"):
                self._discard()  # the run cannot go on, or a Mac's stop cleared the gradients
            raise
        finally:
            if was_training:
                model.train()
        return _join(parts, batch)

    def _block_major(self, slices, batch, fn, loss_args, parts) -> bool:
        """All of a batch's slices, when the engine runs them block-major
        (``PorosTrainer.block_major_run_step``): each block streamed once for the forward of
        every microstep and once for their backward, instead of once per microstep. The head
        computes exactly this loop's per-microstep loss (``fn`` on ``token_logprobs``,
        weighted by the slice's share)."""
        engine = self._engine
        feeds, heads = [], []
        for sub, rows in slices:
            t = sub.tensors(engine.device)
            feeds.append({"input_ids": t["input_ids"], "attention_mask": t["attention_mask"],
                          "labels": t["input_ids"]})
            share = len(rows) / len(batch)

            heads.append(_Head(engine, sub, rows, share, fn, loss_args, parts))
        if engine.block_major_run_step(feeds, heads):
            return True
        self._backward_began = False  # it stopped before applying anything
        parts.clear()  # the slices run sequentially (a stopped update's heads may have run)
        return False

    def _slices(self, batch: Batch) -> List[Any]:
        if self._engine.device.type == "mps":
            # Every new length costs a Mac memory for good, in MPS's graph cache (10 MB a step
            # at 0.5B), and only the table's lengths have been measured.
            batch.pad_to = self._engine.config.max_seq_length
        size = max(1, self._engine.config.per_device_batch_size)
        rows = len(batch) // 2 if batch.pairs else len(batch)
        if rows <= size:
            return [(batch, list(range(len(batch))))]
        return batch.split(size)

    def optim_step(self, lr: Optional[float] = None) -> Dict[str, float]:
        """Apply the accumulated gradients: clip, AdamW, schedule tick.

        ``lr`` sets this step's learning rate; by default the run's schedule
        does. Returns the step's numbers (also written as its step event).
        """
        engine = self._engine
        if self._broken:  # a forward_backward stopped part way: its gradients are not applied
            self._discard()
            raise PorosStepCheckError(UPDATE_BROKEN, remediation=UPDATE_BROKEN_FIX)
        if not self._pending:
            raise RuntimeError("optim_step() with no forward_backward() since the last step")
        engine.global_step = self._next
        if lr is not None:
            for group in engine.optimizer.param_groups:
                group["lr"] = lr
        mean_loss = sum(o.loss for o in self._pending) / len(self._pending)
        try:
            if engine._witness is not None:  # a run of a family Poros has not validated
                engine._witness.check(engine.global_step, mean_loss)
            engine._stop_if_nonfinite(loss=mean_loss)
            # its own stops: a non-finite gradient norm, a trainer built without the check
            engine._adapter_optimizer_step()
        except PorosStepCheckError:
            # a stop is final for this update: its gradients and results go, whatever the
            # caller does next, so a retried optim_step never steps on what is left
            self._discard()
            raise
        engine._release_retained_forward_blocks()

        loss = sum(o.loss for o in self._pending) / len(self._pending)
        metrics = _mean_metrics(self._pending)
        # the step event's `tokens`: the positions this step ran, as the receipt's tokens_per_sec
        # counts them (a step's, never the run's count so far)
        metrics["tokens"] = self._trained
        self._pending, self._trained = [], 0.0
        step_time = time.perf_counter() - (self._step_started or time.perf_counter())
        self._step_started = None
        engine.history.step_times.append(step_time)
        if engine.device.type == "cuda" and torch.cuda.is_available():
            engine.history.vram_alloc_mb.append(
                torch.cuda.memory_allocated(engine.device) / 1e6
            )
        engine.history.losses.append(loss)
        engine._emit_step_event(loss, step_time, metrics)
        if engine.reporter is not None:
            report = engine._step_report(loss, step_time)
            report.extra = {k: v for k, v in metrics.items() if k != "tokens"}
            engine._report("on_step", report)
        if engine._logs_step(self._first):
            engine._log_step(loss, step_time)
        self._next += 1
        self._micro = 0
        return {"loss": loss, "grad_norm": engine.history.grad_norms[-1], **metrics}

    def save(self, name: Optional[str] = None) -> str:
        """Save the full state: adapter, optimizer, schedule, RNG, step.

        No name: ``checkpoint-<step>`` in the run folder, the form ``open``
        and ``runs continue`` resume from. A name: ``<run dir>/<name>``.
        Scored since its last step, it holds that score too, numbers only, in
        ``eval.json``.

        Before the first ``optim_step`` nothing is trained, so there is no
        ``checkpoint-<step>``: name it (``run.save("start")``) to keep the
        starting state, which ``load``/``open`` resume at step 0.
        """
        engine = self._engine
        if name is None and self._next == 0:
            raise ValueError(
                "run.save() before the first optim_step(): nothing is trained yet, so there is "
                "no checkpoint-<step> to write. Name it (run.save(\"start\")) to keep the "
                "starting state; loading it resumes at step 0.")
        # the last step taken: -1 before any, so loading the save resumes at step 0 (not 1)
        engine.global_step = self._next - 1
        try:
            if name is None:
                path = engine._save_checkpoint()
                # where it is, as a named save says it too; once for a step saved twice (the
                # loop's own save_steps save, then the script's run.save())
                if engine._progress_enabled() and path != self._said_saved:
                    engine._progress_print(f"Saved to:         {path}")
                    self._said_saved = path
            else:
                path = str(self.dir / name)
                engine.save(path, scores=True)  # as a checkpoint-<step> keeps its score
        finally:
            engine.global_step = max(self._next - 1, 0)
        return path

    def load(self, checkpoint: Union[str, Path]) -> None:
        """Restore a checkpoint into this run; the next step follows it."""
        engine = self._engine
        if self._pending or self._broken:  # the update in progress is not the checkpoint's
            self._discard()
        engine.load_checkpoint(str(checkpoint))
        engine._held_start = read_start(checkpoint)  # the start it had, not a score on the way
        engine._held_changed = False
        self._next = engine.global_step + 1
        self._micro = 0

    # ── The loop's spine ───────────────────────────────────────────────

    def steps(
        self, n: int, *, stop: Optional[Callable[[], bool]] = None
    ) -> Iterator[int]:
        """Yield step numbers from the resume point up to ``n``.

        Each step must end with ``optim_step()``. After it: a checkpoint
        every ``save_steps``, and ``stop()`` is checked; True writes a
        checkpoint and raises ``PorosCancelledError`` (resume is bitwise).
        """
        engine = self._engine
        if n <= 0:
            raise ValueError("steps(n) needs n >= 1")
        if self._next == 0:  # create checked before the load; an engine from_trainer had not
            _refuse_another_runs_folder(self.dir)
        if self._total != n:
            self._schedule(n)
        engine._total_optimizer_steps = n
        checkpoints.recover_checkpoint_dirs(self.dir)
        # a recipe's rows were read from what the config names, and a loop of the caller's own
        # may say what its rows come from (create's dataset=): its contents as the run starts,
        # for its checkpoints' record (a recipe's rows themselves are in DATA_RECORD)
        self._declare_data()
        self._ensure_counters()
        engine._report("on_start", engine, n, self._next)
        engine._start_watchdog(self._guard)
        self._guard, self._stepped, self._first = None, True, self._next
        try:
            for step in range(self._next, n):
                yield step
                if self._next != step + 1:
                    raise RuntimeError(f"step {step} ended without run.optim_step()")
                if saves_at(engine.config, step):
                    engine._report("on_checkpoint", step, self.save())
                if stop is not None and step + 1 < n and stop():
                    raise PorosCancelledError(step, self.save())
                if step + 1 < n:
                    engine._stop_if_out_of_memory()
        finally:
            engine._stop_watchdog()
        metrics = self.metrics
        engine._report("on_done", metrics)
        if engine._event_writer is not None:
            engine._event_writer.emit(PorosEvent(event_type="teardown", data=metrics))

    def evals_at(self, step: int) -> bool:
        """Whether a loop scores its held-out rows after ``step``: every
        ``eval_steps``, and where ``steps`` saves a checkpoint
        (``eval_checkpoints``), so the checkpoint keeps its score. Once a
        step, and not after the last: the loop scores the finished run."""
        return scores_at(self._engine.config, step, self._total)

    # ── Built on the verbs ─────────────────────────────────────────────

    def _finish(self, eval_data: Any, **how: Any) -> None:
        """A recipe's end: the finished run saved, then scored on its held-out rows, where it has
        any (``evaluate``): a last score that fails costs no training."""
        saved = self.save()
        if eval_data is not None:
            with last_score(self._engine, saved):
                self.evaluate(eval_data, **how)

    @_guarded
    def evaluate(
        self, data: Any, loss: LossArg = "cross_entropy", *, ends: Any = None, **loss_args: Any
    ) -> Dict[str, float]:
        """Mean loss over every batch of ``data``, once, in order; written as
        an eval event, and kept in the checkpoint the next ``save`` writes.

        On pairs it counts ``prefers``: the pairs whose chosen answer scores
        over the rejected one. ``ends`` (a ``poros.ends.Ends``) reads in the
        same pass how many rows end every answer on the end-of-turn token
        (``ends`` of ``answer_rows``). The RNG is left as it was, so a run
        that scores trains the same bytes as one that does not.
        """
        from poros import losses
        from poros.ends import ended, read
        from poros.losses import sequence_logprobs

        fn = losses.get(loss)
        values, prefers, tops = [], 0, []

        def look(logits: Any, lp: Any, sub: Batch) -> None:
            tops.extend(read(logits, lp, sub, ends.at, ends.token))

        engine = self._engine
        with _kept_rng(self.device), contextlib.ExitStack() as scoring:
            batches = data.ordered()
            if getattr(engine, "block_manager", None) is not None and engine._scores_block_major():
                # store: ssd: each block read once a group of batches, not once a batch
                batches = list(batches)
                if batches:
                    _first_pass(engine, self._slices(batches[0]))  # as the first pass takes it
                feeds = (sub.tensors(engine.device) for b in batches for sub, _ in self._slices(b))
                scoring.enter_context(engine._block_major_scoring(
                    {"input_ids": t["input_ids"], "attention_mask": t["attention_mask"]}
                    for t in feeds))
            for b in batches:
                # as large as one slice of a training step: out of memory is said as training's
                size = max(1, self._engine.config.per_device_batch_size)
                with scoring_out_of_memory(self._engine, min(len(b), size), b.length):
                    out = self._scored_pass(b, fn, loss_args,
                                            look if ends is not None else None)
                values.append(out.loss)
                if data.pairs:
                    seq = sequence_logprobs(out.logprobs, b)
                    half = len(b) // 2
                    prefers += int((seq[:half] > seq[half:]).sum())
        mean = sum(values) / len(values) if values else float("nan")
        result: Dict[str, Any] = {"eval_loss": mean}
        if data.pairs:  # a DPO loss has no perplexity
            result["prefers"] = prefers
        else:
            result["eval_perplexity"] = (
                math.exp(mean) if math.isfinite(mean) and mean < 700 else float("inf"))
        if ends is not None:
            result["ends"], result["answer_rows"] = ended(tops)
        engine = self._engine
        step = max(self._next - 1, 0)
        rows = getattr(data, "rows", None)
        engine.history.evals.append({"step": step, **result})
        held = held_rows(data)  # which rows: a report compares a start only with these
        if engine._event_writer is not None:
            engine._event_writer.emit(PorosEvent(event_type="eval", step=step, data={
                **result, "rows": rows, **({"held": held} if held else {})}))
        engine._report("on_eval", step, {**result, "rows": rows})
        engine._held_score = (self._next, {**result, "rows": rows})
        if self._next == 0:  # the model it starts from: the run's start, kept with it
            engine._held_start = {**result, "rows": rows, "held": held}
        else:  # a resumed run's start stays only where it was of these rows
            settle_start(engine, rows, held)
        return result

    @_guarded
    def reference(self, data: Any) -> torch.Tensor:
        """``[N, 2]`` sequence logprobs of each pair's (chosen, rejected)
        under the adapter as it is now: the reference DPO compares against.

        At a run's start the LoRA update is zero, so this is the base model;
        after SFT it is the SFT policy. One forward pass over the data,
        cached in the run folder so a resumed run keeps the same reference.
        """
        from poros.losses import sequence_logprobs

        path = self.dir / "reference" / f"{data.fingerprint}.pt"
        if path.exists():
            return torch.load(path, weights_only=True)
        ref = torch.zeros(data.rows, 2)
        for b in data.ordered():
            try:
                seq = sequence_logprobs(self.forward(b).logprobs, b).cpu()
            except torch.cuda.OutOfMemoryError as exc:
                from poros.train.compute import looped_fused, out_of_memory

                # a looped decoder's run on the fused expert kernels: the error names the
                # reference compute among its fixes, as a training pass's does; any other run's
                # error goes on as it was
                if not looped_fused(self._engine):
                    raise
                raise out_of_memory(self._engine, block_size=self._engine.config.block_size,
                                    seq_len=getattr(self._engine.config, "max_seq_length",
                                                    None)) from exc
            half = len(b) // 2
            ids = torch.tensor(b.ids[:half])
            ref[ids, 0], ref[ids, 1] = seq[:half], seq[half:]
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(ref, path)
        return ref

    # ── Internals ──────────────────────────────────────────────────────

    def _schedule(self, n: int) -> None:
        """Fit the LR schedule to ``n`` steps, keeping a resumed position."""
        engine = self._engine
        old = engine._lr_scheduler
        state = old.state_dict() if old is not None and self._next > 0 else None
        engine._rebuild_lr_scheduler_for_run(n)
        sched = engine._lr_scheduler
        if state is not None and sched is not None:
            sched.load_state_dict(state)
            engine._lr_from_schedule()
        self._total = n

    def _ensure_counters(self) -> None:
        if not self._counters_reset:
            engine = self._engine
            before = engine.history.evals  # the model the run starts from
            engine._reset_runtime_counters()
            engine.history.evals = before
            self._counters_reset = True

    def discard(self) -> None:
        """Drop the update in progress: the gradients of every ``forward_backward`` since the
        last ``optim_step``, their results, and what the run's checks hold for them. The next
        ``forward_backward`` starts a new update. After a caught error, this is how to go on
        without the gradients of the micro-batches before it."""
        self._discard()

    def _discard(self) -> None:
        engine = self._engine
        engine.release_visit_outputs()  # a looped decoder's kept expert outputs
        abandon_visit_witness(engine)  # its kept outputs, flags and counts for this update
        # the shapes of this update's passes, which size the expert cache when an update ends:
        # a dropped pass was never measured
        engine._sss_pass_shapes = []
        engine.optimizer.zero_grad(set_to_none=True)
        engine._release_retained_forward_blocks()
        self._pending, self._trained, self._micro = [], 0.0, 0
        self._broken = False
        if engine.keyed_rng is not None:
            engine.keyed_rng.end(check=False)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _kernel_failed(exc: BaseException) -> bool:
    """Whether a compute kernel marked ``exc`` as its own failure after its card check passed
    (``poros_kernel_failed``): nothing switches to another path in the middle of a run, so the
    update in progress is dropped before the error goes on."""
    return bool(getattr(exc, "poros_kernel_failed", False))


def _join(parts: List[Any], batch: Batch) -> Output:
    """One ``Output`` from a batch's slices: share-weighted loss and metrics,
    logprobs back in the batch's row order."""
    if len(parts) == 1:
        _, _, value, metrics, lp = parts[0]
        return Output(value, dict(metrics), lp)
    lp = parts[0][4].new_zeros((len(batch), batch.length))
    for _, rows, _, _, part in parts:
        lp[rows, : part.shape[1]] = part
    value = sum(share * v for share, _, v, _, _ in parts)
    keys = {k for p in parts for k in p[3]}
    metrics = {}
    for k in sorted(keys):
        have = [(share, m[k]) for share, _, _, m, _ in parts if k in m]
        total = sum(share for share, _ in have)
        metrics[k] = sum(share * v for share, v in have) / total
    if "tokens" in metrics:  # a count, not a rate: the slices add up
        metrics["tokens"] = sum(p[3].get("tokens", 0.0) for p in parts)
    return Output(value, metrics, lp)


def _mean_metrics(outputs: List[Output]) -> Dict[str, float]:
    keys = {k for o in outputs for k in o.metrics}
    out = {
        k: sum(o.metrics[k] for o in outputs if k in o.metrics)
        / sum(1 for o in outputs if k in o.metrics)
        for k in sorted(keys)
    }
    if "tokens" in out:  # a count, not a rate: a step's calls add up, as its slices do
        out["tokens"] = sum(o.metrics.get("tokens", 0.0) for o in outputs)
    return out




# A config's name for what Run.create takes by its own.
_CREATES = {"model_name_or_path": "model", "lora_rank": "rank", "max_seq_length": "length",
            "learning_rate": "lr"}


def _refuse_unread(settings: dict) -> None:
    """A setting ``Run.create`` does not take, by that name or at all, with the one meant."""
    import difflib

    from poros.core.config import FIXED_FIELDS

    known = [*PorosConfig.model_fields, *FIXED_FIELDS]
    for name in settings:
        use = _CREATES.get(name)
        if use is None and name in known:
            continue
        near = [use] if use else difflib.get_close_matches(name, [*_CREATES.values(), *known], n=1)
        near = [_CREATES.get(n, n) for n in near]
        raise PorosConfigError(
            f"Run.create has no setting {name}.",
            remediation=f"{'Use' if use else 'Did you mean'} {near[0]}={'.' if use else '?'}"
            if near else "`poros schema config` lists every setting.")


# What a run's folder does not say for whoever opens it (``Run.open``). A folder can come from
# anyone: the base's own code runs, and a push leaves, on the caller's word alone; an opened run
# writes where it was opened from; and it starts from its own checkpoint, not from another
# adapter a path in it names.
_NOT_THE_FOLDERS = ("trust_remote_code", "push_to_hub", "hub_model_id", "output_dir",
                    "init_adapter")


def _run_folder(ckpt: Path) -> Path:
    """The run folder of a checkpoint that was opened: the folder a ``checkpoint-<step>`` or a
    named save (``run.save("start")``) is in, which holds the run's events.jsonl; itself for a
    run's own folder (a finished run's adapter is saved there)."""
    inside = ckpt.name.startswith("checkpoint-") or (
        not (ckpt / "events.jsonl").exists() and (ckpt.parent / "events.jsonl").exists())
    return ckpt.parent if inside else ckpt


def _refuse_another_runs_folder(folder: "str | Path") -> None:
    """A new run never starts among another run's checkpoints (pruning and resume would mix
    them with its own)."""
    if clash := checkpoints.fresh_run_clash(folder):
        raise PorosConfigError(
            f"Can't start a new run: {clash}.",
            remediation="Continue that run with Run.open(<its checkpoint>), or give "
            "this one another output_dir.")


def _checkpoint_in(path: Path) -> Path:
    """``path`` if it is a checkpoint, else the newest checkpoint of the run whose folder it is;
    a folder holding more than one run's has none (as ``--resume-from latest``). First, as
    there, a save a kill left staged (``checkpoint-N.tmp``, complete but not yet renamed) is put
    in its place, so the newest is the newest and a checkpoint named is found."""
    checkpoints.recover_checkpoint_dirs(
        path.absolute().parent if path.name.startswith("checkpoint-") else path)
    if (path / "poros_config.json").exists():
        return path
    found = checkpoints.list_checkpoints(path)
    if not found:
        raise FileNotFoundError(f"{path} holds no checkpoint to open")
    if clash := checkpoints.mixed_runs_clash(path):
        raise PorosConfigError(
            f"Can't open a run here: {clash}.",
            remediation=f"Open the checkpoint to continue: Run.open('{path}/checkpoint-<step>').")
    return found[-1][1]


def _load_tokenizer(config: PorosConfig) -> Any:
    from poros.core.tokenizer import load_tokenizer

    tok = load_tokenizer(
        config.model_name_or_path,
        revision=config.model_revision,
        trust_remote_code=config.trust_remote_code,
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok

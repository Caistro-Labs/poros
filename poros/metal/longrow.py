"""Long rows on a Mac: whether attention and the loss run a chunk at a time, decided once a run.

Torch-free: the trainer (``poros.metal.chunked.install``) and the check before a run
(``poros.metal.table.floor_gb``) read the same arithmetic, so what the check counts is what runs.

On a Mac every model loads with eager attention, which holds the whole ``heads x T x T`` score
matrix in fp32, and the plain loss holds the whole ``T x vocab`` logits in fp32. Both grow past the
GPU's cap (``PYTORCH_MPS_HIGH_WATERMARK_RATIO`` times the working set: 12.43 GiB on the 16 GB M4)
long before the rest of a run does: 2.5 GiB of scores for one layer of Qwen2.5-32B at 4,096
tokens, 2 GiB of logits for gemma-4-31B at 2,048.

The rule, the same for both paths: a path runs a chunk at a time where what it would hold whole
passes ``1 / SHARE`` of the cap; ``mac_long_rows: true`` turns both on, ``false`` both off. At
128 to 512 tokens every certified Mac recipe stays below it, so those runs compute what they
always did, bit for bit.

What a path holds whole, as counted here (fp32, so 4 bytes an element):

* attention, eager: ``ATTN_HELD`` score-sized tensors at once in one layer's backward -- the
  softmax's output and the dropout's (both saved), and the two gradients that flow back through
  them -- ``ATTN_HELD x batch x heads x T x T x 4``;
* the loss, plain: ``LOGITS_HELD`` logits-sized tensors -- the head's output, the shifted copy
  the loss takes, the log-softmax it saves, and its gradient -- and ``CAP_HELD`` more where the
  model soft-caps its logits (the division and the tanh), ``(LOGITS_HELD [+ CAP_HELD]) x batch x
  T x vocab x 4``.

Chunked, a path holds one chunk of that: ``C`` queries against at most ``T`` keys, and ``R`` rows
of logits against one span of ``CHUNK_ROWS`` vocabulary entries. ``C`` and ``R`` are the largest
that keep one chunk's working set under ``1 / CHUNK_SHARE`` of the cap.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any, Optional

SHARE = 8  # a path is chunked where what it holds whole passes an eighth of the GPU's cap
CHUNK_SHARE = 16  # one chunk's working set: at most a sixteenth of the cap
ATTN_HELD = 4  # score-sized fp32 tensors eager attention holds at once (see the docstring)
LOGITS_HELD = 4  # logits-sized fp32 tensors the plain loss holds at once
CAP_HELD = 2  # more where the logits are soft-capped
VOCAB_SPAN = 16384  # poros.metal.head.CHUNK_ROWS: the head's rows a GEMM reads at once
MIN_QUERIES = 16  # never fewer queries a chunk: below this the launches cost more than they save
ELEMENT = 4  # bytes: a dense model computes in fp32 on a Mac

# The dense families whose attention a chunk at a time computes as their eager attention does
# (transformers' eager_attention_forward of each: repeat_kv, q k^T x scaling, an optional tanh soft
# cap, the additive mask, an fp32 softmax cast back, dropout, then v). Not here: gpt-oss (attention
# sinks join the softmax), any MoE model on a Mac (bf16, its own head), and a looped decoder.
# qwen3_5 (Qwen3.5, Qwen3.8): its full-attention layers call the same eager attention; its linear
# attention layers call none. Each family here passes its layer's ``sliding_window`` to the
# attention function, or has no window: the chunked attention takes the window from the call and
# the mask from its config. Not mistral: its config carries a window its attention does not pass.
FAMILIES = frozenset({"qwen2", "qwen3", "llama", "gemma3", "gemma3_text", "gemma4",
                      "gemma4_text", "qwen3_5", "qwen3_5_text", "muse_glimmer_text"})

# The families whose loss runs a chunk at a time at every length: their head is read from the drive
# once an update that way, not twice (poros.metal.chunked._OneReadLogprob).
ONE_READ = frozenset({"muse_glimmer_text"})

# Why a path ran as it did, for the run's records (ran_compute's mac_long_rows).
WHY_SET_ON = "mac_long_rows: true is set, so it runs chunked"
WHY_SET_OFF = "mac_long_rows: false is set, so attention and loss run whole"
WHY_PAST = ("whole {what} at {seq:,} tokens would need {need:.2f} GiB, above {limit:.2f} GiB "
            "({share}), so it runs chunked")
WHY_UNDER = ("whole {what} at {seq:,} tokens needs {need:.2f} GiB, within {limit:.2f} GiB "
             "({share}), so it stays whole")
WHY_ONE_READ = "the loss runs chunked at every length, so each update reads the LM head once"
WHY_FAMILY = "chunked attention does not support {family}, so attention runs eager"
WHY_NOT_DENSE = "MoE models on a Mac use bf16 with their own head, so attention and loss run whole"
WHY_DROPOUT = "attention dropout is {p:g} (not supported when chunked), so attention runs eager"
WHY_CERTIFIED = ("matches certified Mac recipe {key} (up to {seq:,} tokens), so attention and loss "
                 "run whole as certified")


@dataclass(frozen=True)
class Shapes:
    """What the rule reads of a model: its attention heads, its vocabulary, whether its logits are
    soft-capped, its family (``model_type``) and whether it is dense."""

    heads: int
    vocab: int
    capped: bool
    family: str
    dense: bool = True
    dropout: float = 0.0  # the attention's own dropout (config attention_dropout)

    @classmethod
    def of(cls, config: Any, *, dense: bool = True) -> "Shapes":
        """From a transformers config or a config.json dict (its text config where it has one)."""
        if isinstance(config, dict):
            text = config.get("text_config") or config
        else:
            text = getattr(config, "get_text_config", lambda: config)()

        def get(key: str) -> Any:
            return text.get(key) if isinstance(text, dict) else getattr(text, key, None)

        vocab = get("vocab_size") or _class_default(str(get("model_type") or ""), "vocab_size")
        return cls(heads=int(get("num_attention_heads") or 0), vocab=int(vocab or 0),
                   capped=get("final_logit_softcapping") is not None,
                   family=str(get("model_type") or ""), dense=dense,
                   dropout=float(get("attention_dropout") or 0.0))


def _class_default(model_type: str, name: str) -> Any:
    """A setting a config.json leaves out, as transformers' config class for ``model_type`` fills
    it (gemma-3's text config names no vocab_size: its class gives 262,208); None if unknown."""
    try:
        from transformers import CONFIG_MAPPING

        return getattr(CONFIG_MAPPING[model_type](), name, None)
    except Exception:  # noqa: BLE001 -- an unknown type: nothing filled
        return None


@dataclass(frozen=True)
class Decision:
    """What a run computes with, and why: recorded as ran_compute's ``mac_long_rows``."""

    attention: bool
    loss: bool
    queries: int  # queries a chunk (0: attention whole)
    rows: int  # logit rows a chunk (0: the loss whole)
    why: dict = field(default_factory=dict)
    # the paths mac_long_rows: true would chunk for this model (a remedy reads this, never the
    # wording of ``why``): attention for a dense routed family without attention dropout; the
    # loss for a dense model
    true_chunks: tuple = ()

    def record(self) -> dict:
        return {"attention": "chunked" if self.attention else "eager",
                "loss": "chunked" if self.loss else "whole",
                **({"queries_per_chunk": self.queries} if self.attention else {}),
                **({"rows_per_chunk": self.rows} if self.loss else {}),
                "true_chunks": list(self.true_chunks),
                "why": dict(self.why)}


def attention_bytes(seq: int, batch: int, heads: int) -> int:
    """What eager attention holds whole at this length."""
    return ATTN_HELD * batch * heads * seq * seq * ELEMENT


def logits_bytes(seq: int, batch: int, vocab: int, capped: bool) -> int:
    """What the plain loss holds whole at this length."""
    return (LOGITS_HELD + (CAP_HELD if capped else 0)) * batch * seq * vocab * ELEMENT


def queries_per_chunk(seq: int, batch: int, heads: int, cap: int) -> int:
    """The largest power of two of queries whose scores against every key fit a chunk's budget,
    at least ``MIN_QUERIES``, at most the row."""
    budget, c = cap // CHUNK_SHARE, 1
    while c * 2 <= seq and ATTN_HELD * batch * heads * (c * 2) * seq * ELEMENT <= budget:
        c *= 2
    return min(seq, max(MIN_QUERIES, c))


def rows_per_chunk(seq: int, batch: int, capped: bool, cap: int) -> int:
    """The largest power of two of logit rows whose span of the vocabulary fits a chunk's budget."""
    per = (LOGITS_HELD + (CAP_HELD if capped else 0)) * VOCAB_SPAN * ELEMENT
    budget, r = cap // CHUNK_SHARE, 1
    rows = max(1, batch * seq)
    while r * 2 <= rows and (r * 2) * per <= budget:
        r *= 2
    return min(rows, max(MIN_QUERIES, r))


def attention_held(seq: int, batch: int, shapes: Shapes, decision: Decision) -> int:
    """What attention holds at this length as the decision runs it."""
    if not decision.attention:
        return attention_bytes(seq, batch, shapes.heads)
    # a chunk is never longer than the row: the run takes min(queries, T) queries at once
    return ATTN_HELD * batch * shapes.heads * min(decision.queries, seq) * seq * ELEMENT


def logits_held(seq: int, batch: int, shapes: Shapes, decision: Decision) -> int:
    """What the loss holds at this length as the decision runs it."""
    if not decision.loss:
        return logits_bytes(seq, batch, shapes.vocab, shapes.capped)
    return (LOGITS_HELD + (CAP_HELD if shapes.capped else 0)) * decision.rows * VOCAB_SPAN * ELEMENT


def _gib(n: int) -> float:
    return n / 2**30


def decide(setting: Optional[bool], *, seq: int, batch: int, shapes: Shapes, cap: int,
           certified: Optional[tuple[str, int]] = None) -> Decision:
    """Whether attention and the loss run a chunk at a time for a run of ``seq`` tokens a row and
    ``batch`` rows a forward pass (``rows_per_pass``), on a Mac whose GPU may hold ``cap`` bytes;
    ``setting`` is ``mac_long_rows`` (None: by the rule). ``certified``: (recipe, its length) where
    the run is a certified Mac recipe at its certified shape (``certified_shape``): with the
    setting unset it keeps the path it was certified on, whole, whatever the rule would say."""
    limit = cap / SHARE
    share = f"an eighth of this Mac's {_gib(cap):.2f} GiB GPU cap"
    why: dict = {}
    attn_ok = shapes.dense and shapes.family in FAMILIES

    if setting is None and certified is not None and shapes.family not in ONE_READ:
        said = WHY_CERTIFIED.format(key=certified[0], seq=certified[1])
        return Decision(attention=False, loss=False, queries=0, rows=0,
                        why={"attention": said, "loss": said}, true_chunks=_true_chunks(shapes))
    def by_rule(what: str, need: int) -> bool:
        words = WHY_PAST if need > limit else WHY_UNDER
        why[what] = words.format(what=what, need=_gib(need), seq=seq, limit=_gib(limit),
                                 share=share)
        return need > limit

    if setting is False:
        attention = loss = False
        why["attention"] = why["loss"] = WHY_SET_OFF
    else:
        if not shapes.dense:
            attention = loss = False
            why["attention"] = why["loss"] = WHY_NOT_DENSE
        else:
            if not attn_ok:
                attention = False
                why["attention"] = WHY_FAMILY.format(family=shapes.family or "unknown")
            elif shapes.dropout:  # every training call would go to eager: decided so up front
                attention = False
                why["attention"] = WHY_DROPOUT.format(p=shapes.dropout)
            elif setting:
                attention, why["attention"] = True, WHY_SET_ON
            else:
                attention = by_rule("attention", attention_bytes(seq, batch, shapes.heads))
            if setting:
                loss, why["loss"] = True, WHY_SET_ON
            elif shapes.family in ONE_READ:
                loss, why["loss"] = True, WHY_ONE_READ
            else:
                loss = by_rule("loss", logits_bytes(seq, batch, shapes.vocab, shapes.capped))
    return Decision(
        attention=attention, loss=loss,
        queries=queries_per_chunk(seq, batch, shapes.heads, cap) if attention else 0,
        rows=rows_per_chunk(seq, batch, shapes.capped, cap) if loss else 0,
        why=why, true_chunks=_true_chunks(shapes))


def _true_chunks(shapes: "Shapes") -> tuple:
    """The paths mac_long_rows: true chunks for a model of these shapes."""
    if not shapes.dense:
        return ()
    attention = shapes.family in FAMILIES and not shapes.dropout
    return ("attention", "loss") if attention else ("loss",)


WHY_SETTING_YIELDS = ("mac_long_rows: {setting} differs from the checkpoint; this resume will keep "
                      "its paths (attention: {attention}, loss: {loss}). Unset mac_long_rows, or "
                      "start a new run to use the new setting.")


def recorded_decision(was: Optional[dict]) -> Decision:
    """The decision a checkpoint's run recorded (ran_compute's mac_long_rows); a checkpoint that
    records none (written before these paths, by 1.0.0) ran eager attention and the whole loss."""
    if isinstance(was, dict) and was.get("attention") in ("eager", "chunked"):
        attention, loss = was["attention"] == "chunked", was.get("loss") == "chunked"
        return Decision(attention=attention, loss=loss,
                        queries=int(was.get("queries_per_chunk") or 0) if attention else 0,
                        rows=int(was.get("rows_per_chunk") or 0) if loss else 0,
                        why=dict(was.get("why") or {}),
                        true_chunks=tuple(was.get("true_chunks") or ()))
    return Decision(attention=False, loss=False, queries=0, rows=0, why={})


def warn_if_setting_yields(cfg: Any, decision: Decision,
                           shapes: Optional["Shapes"] = None) -> None:
    """A resume whose mac_long_rows setting resolves, for this model, to other paths than its
    checkpoint's: the checkpoint wins (the same at the pre-run check and at the load), and this
    says so. ``shapes``: the model's (read from its config.json where not given); with none, the
    setting's own value is compared."""
    import logging

    setting = getattr(cfg, "mac_long_rows", None)
    if setting is None:
        return
    if shapes is None:
        raw = _config(cfg.model_name_or_path, getattr(cfg, "model_revision", None))
        if raw:  # a MoE model's too: the rule resolves it, whole on both paths
            shapes = Shapes.of(raw, dense=not has_experts(raw))
    if shapes is not None and shapes.heads and shapes.vocab:
        would = decide(setting, seq=int(cfg.max_seq_length), batch=rows_per_pass(cfg),
                       shapes=shapes, cap=cap_bytes(), certified=certified_shape(cfg))
        differs = (would.attention, would.loss) != (decision.attention, decision.loss)
    else:
        differs = not ((setting and decision.attention and decision.loss)
                       or (not setting and not decision.attention and not decision.loss))
    if differs:
        logging.getLogger("poros").warning(WHY_SETTING_YIELDS.format(
            setting=str(setting).lower(), attention="chunked" if decision.attention else "eager",
            loss="chunked" if decision.loss else "whole"))


def adopt_checkpoint(cfg: Any, checkpoint: Optional[str]) -> Optional[dict]:
    """A resume from ``checkpoint``: the long-row decision its run recorded, put on ``cfg``
    (``_mac_long_rows_resumed``) before the pre-run check, so the check sizes and the run
    computes the paths the checkpoint ran. Returns the record ({} for one written before it)."""
    import json
    from pathlib import Path

    if not checkpoint:
        return None
    try:
        saved = json.loads((Path(checkpoint) / "poros_config.json").read_text())
    except (OSError, ValueError):
        return None
    was = (saved.get("ran_compute") or {}).get("mac_long_rows") if isinstance(saved, dict) else None
    record = was if isinstance(was, dict) and was.get("attention") else {}
    cfg._mac_long_rows_resumed = record
    warn_if_setting_yields(cfg, recorded_decision(record))
    return record


def _on_a_mac() -> bool:
    """A Mac: where a run takes long-row paths (as PorosTrainer decides _metal)."""
    import sys

    return sys.platform == "darwin"


def adopt_checkpoint_here(cfg: Any, checkpoint: Optional[str]) -> Optional[dict]:
    """``adopt_checkpoint`` on a Mac; elsewhere nothing: a CUDA resume never reads the long-row
    record, and its config stays as it was."""
    if not checkpoint or not _on_a_mac():
        return None
    return adopt_checkpoint(cfg, checkpoint)


def effective(cfg: Any, *, seq: int, batch: int, shapes: "Shapes", cap: int) -> Decision:
    """What a run of ``cfg`` computes with: its checkpoint's recorded decision on a resume
    (``adopt_checkpoint``), else the rule's (``decide``)."""
    resumed = getattr(cfg, "_mac_long_rows_resumed", None)
    if resumed is not None:
        return recorded_decision(resumed)
    return decide(getattr(cfg, "mac_long_rows", None), seq=seq, batch=batch, shapes=shapes,
                  cap=cap, certified=certified_shape(cfg))


def rows_per_pass(cfg: Any) -> int:
    """Rows one forward pass carries: ``per_device_batch_size`` rows, or as many pairs (two rows
    each: chosen and rejected) where the run's recipe trains on pairs (poros.recipes.PAIRS),
    as poros.Run slices a batch."""
    from poros.recipes import PAIRS

    size = max(1, int(getattr(cfg, "per_device_batch_size", 1) or 1))
    return size * (2 if _loop(cfg) in PAIRS else 1)


def _loop(cfg: Any) -> str:
    """The loop the run trains with: its recipe, or for ``auto`` what poros.recipes.choose reads
    of the data (pairs train DPO), as the CLI decides it; ``auto`` where the data cannot be read."""
    loop = str(getattr(cfg, "recipe", "") or "").lower()
    if loop != "auto" or not getattr(cfg, "dataset", None):
        return loop
    try:
        from poros import recipes

        return str(recipes.choose(cfg).name).lower()
    except Exception:  # noqa: BLE001 -- a dataset choose cannot read: counted as one row
        return loop


def certified_shape(cfg: Any) -> Optional[tuple[str, int]]:
    """(the certified Mac recipe, its length) where ``cfg`` is that recipe's model, loop, rank and
    rows a pass, at its length or shorter; None otherwise. Those runs keep the path they were
    certified on (``decide``)."""
    from poros.recipes.presets import DEFINED

    model = getattr(cfg, "model_name_or_path", None)
    loop = _loop(cfg)
    for r in DEFINED:
        if r.use != "mac" or r.model != model:
            continue
        seq = int(r.settings.get("max_seq_length", 0) or 0)
        loops = (r.loop, "auto") if r.loop == "sft" else (r.loop,)
        if (loop in loops
                and 0 < int(cfg.max_seq_length) <= seq
                and int(getattr(cfg, "lora_rank", 16)) == int(r.settings.get("lora_rank", 16))
                and max(1, int(getattr(cfg, "per_device_batch_size", 1) or 1)) == 1):
            return r.key, seq
    return None


def cap_bytes(device_class_: Optional[str] = None) -> int:
    """What torch's MPS allocator lets the GPU hold on this Mac class: the high watermark Poros
    sets times the GPU's working set (12.43 GiB on the 16 GB M4). Off a Mac (the CPU double the
    tests drive), the reference's."""
    import platform

    from poros.metal import HIGH_WATERMARK, device_class
    from poros.metal.table import REFERENCE, working_set

    here = device_class_ or (device_class() if platform.machine() == "arm64" else REFERENCE)
    return int(float(HIGH_WATERMARK) * working_set(here)[0])


# -- the check before a run --------------------------------------------------------------------

# The table's floor (poros.metal.table.floor_gb: memory + per_token x tokens) comes from runs that
# held the logits whole, so its per_token already counts what a whole loss holds a token, and at
# least one fp32 row of logits; what attention holds grows with T x T and is in no per-token
# figure. A dense run's floor here is that floor plus attention as the run's rule will hold it
# (whole, or what a chunk of queries may hold: its budget), and, where the loss runs a chunk at a
# time, one tile of logits in place of the row a token the table counts.
IN_TABLE_LOGITS = 1  # fp32 logits rows per token the table's per_token already counts


def check_terms(cfg: Any, *, cap: Optional[int] = None,
                per_token_gb: Optional[float] = None) -> Optional[tuple[float, Decision]]:
    """(GB to add to the table's floor for ``cfg``'s run, the decision its rule will take), from
    the model's config.json alone; None where the config cannot be read or the model is not dense
    (the floor stays as the table has it)."""
    raw = _config(cfg.model_name_or_path, getattr(cfg, "model_revision", None))
    if not raw or has_experts(raw):
        return None
    shapes = Shapes.of(raw)
    if not shapes.heads or not shapes.vocab:
        return None
    seq, batch = int(cfg.max_seq_length), rows_per_pass(cfg)
    cap = cap if cap is not None else cap_bytes()
    decision = effective(cfg, seq=seq, batch=batch, shapes=shapes, cap=cap)
    # chunked, what a chunk may hold (its budget), not what this length's power of two rounds to:
    # the floor then never falls as the length grows past a rounding step
    resumed = getattr(cfg, "_mac_long_rows_resumed", None) is not None
    # a resume runs its checkpoint's own chunk: sized with it; else what a chunk may hold here
    held = (cap // CHUNK_SHARE if decision.attention and not resumed
            else attention_held(seq, batch, shapes, decision))
    if decision.loss:
        # the table's floor is one row's: the credit for the logits it counts is one row's too,
        # whatever the rows a pass, and never more than its per-token part (``per_token_gb``)
        credit = IN_TABLE_LOGITS * seq * shapes.vocab * ELEMENT
        if per_token_gb is not None:
            credit = min(credit, int(per_token_gb * 1e9))
        held += logits_held(seq, batch, shapes, decision) - credit
    return held / 1e9, decision


def has_experts(raw: dict) -> bool:
    """Whether a config.json gives its model experts: a count of them that is not empty (Gemma 4's
    dense 31B names ``num_experts`` and leaves it null)."""
    text = raw.get("text_config") or raw
    return isinstance(text, dict) and any(
        text.get(k) for k in ("num_experts", "num_local_experts", "n_routed_experts"))


@lru_cache(maxsize=16)
def _config(model: str, revision: Optional[str]) -> Optional[dict]:
    """config.json, read once a process: the check reads it for every length it tries."""
    from poros.plan.configs import read_model_config

    return read_model_config(model, revision)


# What runs measured at long rows on a Mac class, with the rule's defaults and the certified Mac
# shape (rank 16, one row a micro-batch, the SSD tier): (the longest length that trained -- every
# update, swap under the watchdog's stop --, the shortest that did not). The check's floor is a
# lower bound from short-row runs and misplaces the edge both ways at long rows (it let
# Qwen2.5-32B through at 3,008 tokens, which stopped after one update, and refused gemma-4-31B at
# 2,304, which trained), so where a run measured the edge it decides. Each figure is a run's.
MEASURED_RECEIPT = "docs/validation/metal/m4_16gb/long_rows/measured.json"
# Keyed by what decides a run's memory (``signature``: the config's sizes and the quantization),
# not by model id, so a model of the same shape (Qwen2.5-72B base, the Instruct model's) takes the
# same edge. Each entry: (signature, (longest that trained, shortest that did not), the model the
# receipt's runs trained).
MEASURED = {
    "apple-m4-10gpu-16gb": (
        (("qwen2", 5120, 64, 40, 8, 128, 27648, 152064, None, "nf4"), (2048, 3008),
         "Qwen/Qwen2.5-32B-Instruct"),
        (("qwen2", 8192, 80, 64, 8, 128, 29568, 152064, None, "nf4"), (1536, 2048),
         "Qwen/Qwen2.5-72B-Instruct"),
        (("gemma4_text", 5376, 60, 32, 16, 256, 21504, 262144, 30.0, "nf4"), (2304, 4096),
         "google/gemma-4-31B-it"),
    ),
}


def signature(raw: dict, cfg: Any) -> tuple:
    """What decides a dense run's memory, from its config.json and settings: the text model's
    type, hidden size, layers, attention and key-value heads, head size, MLP width, vocabulary
    and final soft cap, and the quantization."""
    text = raw.get("text_config") or raw
    heads = int(text.get("num_attention_heads") or 0)
    hidden = int(text.get("hidden_size") or 0)
    head_dim = text.get("head_dim") or (hidden // heads if heads else 0)
    return (str(text.get("model_type") or raw.get("model_type") or ""), hidden,
            int(text.get("num_hidden_layers") or 0), heads,
            int(text.get("num_key_value_heads") or heads), int(head_dim),
            int(text.get("intermediate_size") or 0), int(text.get("vocab_size") or 0),
            text.get("final_logit_softcapping"), str(getattr(cfg, "quantization", "nf4")))


def measured_edge(cfg: Any, device_class_: str) -> Optional[tuple[int, Optional[int]]]:
    """(longest length that trained, shortest that did not) for ``cfg``'s model on this class,
    where a run measured them at ``cfg``'s shape: one row a forward pass (``rows_per_pass``: a
    pair recipe carries two), rank 16, the SSD tier, and the paths and chunk sizes the rule's
    own decision takes at this length (mac_long_rows unset, or set to what resolves the same);
    a model of the shape a run measured (``signature``: a base model of the Instruct model's
    sizes takes its edge). None elsewhere."""
    if (getattr(cfg, "lora_rank", 16) != 16 or rows_per_pass(cfg) != 1
            or getattr(cfg, "store", "ssd") != "ssd"):
        return None
    raw = _config(cfg.model_name_or_path, getattr(cfg, "model_revision", None))
    if not raw or has_experts(raw):
        return None
    sig = signature(raw, cfg)
    edge = next((e for s, e, _ in MEASURED.get(device_class_, ()) if s == sig), None)
    if edge is None:
        return None
    shapes, cap = Shapes.of(raw), cap_bytes(device_class_)
    seq = int(cfg.max_seq_length)
    # the paths the edge was measured on: the rule's own decision for the measured model, whose
    # attention has no dropout; this run must resolve to them, its setting set or unset
    measured = decide(None, seq=seq, batch=1, shapes=replace(shapes, dropout=0.0), cap=cap)
    d = effective(cfg, seq=seq, batch=1, shapes=shapes, cap=cap)
    same = (d.attention, d.loss, d.queries, d.rows) == (
        measured.attention, measured.loss, measured.queries, measured.rows)
    return edge if same else None

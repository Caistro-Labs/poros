"""Which compute a run takes: one decision, for ``PorosTrainer`` and its plan alike.

Two settings choose it, each ``None`` by default ("where it applies"):

* ``fused_compute``: the fused compute. On a dense model, the decoder layers' LoRA-over-NF4 compute
  in ``poros.core.fused``'s kernels; on a ``poros.moe`` model, its extras beside the fused experts
  (attention, RMSNorms, the head and loss: ``poros.core.fused.extras``).
* ``moe_expert_compute``: a ``poros.moe`` model's expert compute: ``fused`` (``poros.moe.fused``),
  ``reference`` or ``grouped``.

``choose`` decides from the config and the machine (CUDA, Triton) and, for the plan, the model's
experts' activation. A choice that also depends on what loads -- a dense model's adapter runtime,
the kernels' own availability, which of a MoE model's layers the fused kernels can compute --
is settled by the trainer once the model is there (``"auto"`` for the MoE experts: fused where
every layer qualifies, ``poros.moe.prepare.prepare_moe``). The trainer records what ran as the
config's ``ran_compute`` (beside the settings, as ``ran_path`` is beside ``path``) and why a
default took the slower compute as ``compute_reason``. Torch-free.

``attention_choice`` decides a dense model's attention kernel once a run (setting
``memory_efficient_attention``): the math backend, which deterministic mode allows and which holds
an fp32 [rows, heads, T, T] score matrix, or the memory-efficient kernel
(``poros.core.fused.attention.install_long_sdpa``), which holds none. Unset, the efficient kernel
runs only where one score matrix at ``max_seq_length`` (``score_bytes``) would take more than
``SCORE_SHARE`` of the GPU's total memory; so every run at today's lengths keeps the math backend
and its bits. The plan's check calls the same function.

``linear_attention_choice`` decides, once a run, how a Qwen3.5 model's Gated DeltaNet layers
compute (``poros.core.linear_attention``): the transformers reference, as 1.0.0, at every length
unless the config's ``linear_attention`` or, where it is unset, ``POROS_LINEAR_ATTENTION`` asks
for the kernel (or the windowed path: the reference's arithmetic in windows, bitwise where the
row is a multiple of 64 tokens, else within about 1e-7): opt-in only.
The MoE Qwen3.5 types stay on the reference.
"""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from typing import Any, Optional

__all__ = ["AttentionChoice", "Choice", "HeadChoice", "attention_choice", "choose", "head_choice",
           "logits_bytes", "pass_rows", "score_bytes", "triton_installed"]


@dataclass(frozen=True)
class Choice:
    """``choose``'s decision."""

    #: the fused compute (dense: the decoder layers; MoE: the extras beside fused experts)
    fused: bool
    #: a MoE model's expert compute: "fused", "auto" (fused where every layer qualifies, the
    #: model decides), "reference" or "grouped"; None for a dense model
    moe_expert: Optional[str]
    #: why a default took the slower compute, where it did (None: it did not, or as set)
    reason: Optional[str]
    #: why the fused compute cannot run here, whatever the setting (None: it can, or it is set
    #: off): the words a refused ``fused_compute: true`` gives
    blocked: Optional[str] = None


def triton_installed() -> bool:
    """Whether Triton can be imported here (found, not imported)."""
    return importlib.util.find_spec("triton") is not None


def choose(cfg: Any, *, entry: str, cuda: bool, triton: Optional[bool] = None,
           silu_experts: bool = True, gpu_reason: Optional[str] = None) -> Choice:
    """The compute a run of ``cfg`` takes on a machine with (``cuda``) or without a CUDA GPU and
    with ``triton`` (None: whether it is installed here). ``entry`` is ``"dense"`` or ``"moe"``;
    ``silu_experts=False`` for a MoE model whose experts the fused kernels cannot compute (the
    plan's knowledge: ``poros.moe.arch.experts_silu``; the trainer leaves it to the model).
    ``gpu_reason``: why this GPU cannot run the Triton kernels (``poros.core.card.triton_reason``),
    None where it can or is not known."""
    if triton is None:
        triton = triton_installed()
    if entry == "moe":
        expert, why = _moe_expert(cfg, cuda=cuda, triton=triton, silu_experts=silu_experts,
                                  gpu_reason=gpu_reason)
        return Choice(expert in ("fused", "auto") and cfg.fused_compute is not False, expert,
                      why)
    if cfg.fused_compute is False:
        return Choice(False, None, None)
    why = ("the fused compute needs CUDA" if not cuda
           else "the fused compute needs Triton, which is not installed" if not triton
           else gpu_reason)
    return Choice(why is None, None, why if cfg.fused_compute is None else None, why)


def _trains_here() -> bool:
    """Whether this machine has the training stack's torch (found, not imported): one without it
    trains nothing here, and plans a run of the install that has it (PEFT among it)."""
    return importlib.util.find_spec("torch") is not None


def allocator_env_expandable() -> Optional[bool]:
    """None unless the environment configures torch's allocator (PYTORCH_ALLOC_CONF or
    PYTORCH_CUDA_ALLOC_CONF, its older name, not empty), whose choice then wins; else whether
    expandable segments are on in what torch reads: the first of its variables that is set.
    The one reading the trainer (poros.train.trainer.apply_expandable_segments) and the plan's
    coverage take. Under WSL2, unset reads as off: its driver mapped the first segment, then
    refused one mid-run (an RTX 3090)."""
    import os

    if not any(os.environ.get(name) for name in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")):
        from poros.sss.pinning import _wsl

        return False if _wsl() else None
    for name in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        if name in os.environ:
            said = dict(part.split(":", 1) for part in os.environ[name].replace(" ", "").split(",")
                        if ":" in part)
            return said.get("expandable_segments") == "True"
    return None  # pragma: no cover - one of the two above is set


def peft_installed() -> bool:
    """Whether the run's loader will find PEFT: found here (not imported: the planner stays
    torch-free); on a machine without torch, the training install's PEFT. Where the import
    outcome itself matters to a plan (the measured-run coverage), peft_imports."""
    return importlib.util.find_spec("peft") is not None if _trains_here() else True


_PEFT_IMPORTS: Optional[bool] = None
#: why the probe answered as it did (peft_probe), for the record
PEFT_PROBE_REASON: Optional[str] = None
#: how long the probe's child may take (an import that hangs is no PEFT here)
PEFT_PROBE_SECONDS = 120


def peft_probe() -> tuple:
    """(whether ``import peft`` succeeds here as the loader meets it, why): the loader
    (poros.train.model._resolve_adapter_backend) imports it in its process. Decided once a
    process, in this order:
    - no torch here: the training install's PEFT (True);
    - not found: False;
    - imported in this process already (a train run's preflight after the load began): True,
      with nothing more imported;
    - else a short subprocess (``python -P -c``) imports it and says the file it imported. Any
      failure is no PEFT: a non-zero exit (an import that raises), a timeout, an OSError
      spawning it; and so is a child whose PEFT is not the file this process would import (a
      path only one of them sees).
    Only where its answer can change a plan (poros.preflight.fit.measured_placements, after
    every other field matched); it never raises."""
    global _PEFT_IMPORTS, PEFT_PROBE_REASON
    if not _trains_here():
        return True, "no torch here: the training install's PEFT"
    if _PEFT_IMPORTS is not None:
        return _PEFT_IMPORTS, PEFT_PROBE_REASON
    import os
    import subprocess
    import sys

    if sys.modules.get("peft") is not None:  # the loader's import, done in this process
        _PEFT_IMPORTS, PEFT_PROBE_REASON = True, "peft is imported in this process"
        return _PEFT_IMPORTS, PEFT_PROBE_REASON
    try:
        spec = importlib.util.find_spec("peft")
    except (ImportError, ValueError) as exc:  # a module whose spec is unreadable
        spec, why = None, f"peft's spec could not be read: {exc}"
    else:
        why = "peft is not installed"
    if spec is None:
        _PEFT_IMPORTS, PEFT_PROBE_REASON = False, why
    else:
        # the child says its PEFT's file as bytes on a tagged line (whatever its encoding, and
        # whatever an import may print), decoded here as a file name is
        script = ("import os, sys, peft; sys.stdout.flush(); "
                  f"sys.stdout.buffer.write(b'\\n' + {_PEFT_TAG!r} "
                  "+ os.fsencode(peft.__file__ or '') + b'\\n')")
        try:
            done = subprocess.run([sys.executable, "-P", "-c", script], capture_output=True,
                                  timeout=PEFT_PROBE_SECONDS)
        except subprocess.TimeoutExpired:
            _PEFT_IMPORTS, PEFT_PROBE_REASON = False, (
                f"import peft took over {PEFT_PROBE_SECONDS} s")
        except (OSError, ValueError) as exc:
            _PEFT_IMPORTS, PEFT_PROBE_REASON = False, f"the probe could not start: {exc}"
        else:
            child = _tagged_file(done.stdout)
            if done.returncode != 0:
                said = bytes(done.stderr or b"").decode("utf-8", "replace").strip()
                tail = said.splitlines()[-1:] or [""]
                _PEFT_IMPORTS, PEFT_PROBE_REASON = False, f"import peft failed: {tail[0]}"
            elif not child or not spec.origin or (
                    os.path.realpath(child) != os.path.realpath(spec.origin)):
                _PEFT_IMPORTS, PEFT_PROBE_REASON = False, (
                    f"the probe imported {child or 'no file'}, this process finds "
                    f"{spec.origin}")
            else:
                _PEFT_IMPORTS, PEFT_PROBE_REASON = True, f"import peft: {child}"
    return _PEFT_IMPORTS, PEFT_PROBE_REASON


_PEFT_TAG = b"POROS-PEFT-FILE:"


def _tagged_file(out: Optional[bytes]) -> str:
    """The file name on the probe child's tagged line (os.fsdecode), or "" where there is none."""
    import os

    found = ""
    for line in bytes(out or b"").splitlines():  # the last tagged line: the probe's own
        if line.startswith(_PEFT_TAG):
            found = os.fsdecode(line[len(_PEFT_TAG):]).strip()
    return found


def peft_imports() -> bool:
    """peft_probe's answer."""
    return peft_probe()[0]


#: adapter_backend_choice's word for adapter_backend: peft where PEFT does not import (the load
#: refuses it; the fused compute cannot take it).
PEFT_MISSING = "peft-missing"


def adapter_backend_choice(setting: str, peft: Optional[bool] = None) -> str:
    """The adapters a run loads, the one rule the loader (poros.train.model
    ._resolve_adapter_backend, which raises on PEFT_MISSING) and the plan take: "native" where
    set; else PEFT's where it imports (``peft``: None, this machine's, peft_installed); "auto"
    without it, the native fallback; "peft" without it, PEFT_MISSING."""
    if setting == "native":
        return "native"
    if peft is None:
        peft = peft_installed()
    if peft:
        return "peft"
    return PEFT_MISSING if setting == "peft" else "native"


def adapter_fused_reason(backend: Optional[str]) -> Optional[str]:
    """Why the dense fused compute cannot take adapters of ``backend``, or None: it computes
    PEFT's LoRA over NF4."""
    return None if backend == "peft" else "the fused compute needs PEFT adapters"


@dataclass(frozen=True)
class DenseFused:
    """dense_fused's: whether the dense fused compute runs, and why not where it does not."""

    fused: bool
    why: Optional[str]


def dense_fused(cfg: Any, *, cuda: bool, triton: Optional[bool] = None,
                gpu_reason: Optional[str] = None, adapter: Optional[str] = None,
                peft: Optional[bool] = None, rank_reason: Optional[str] = None) -> DenseFused:
    """A dense run's fused compute, the one decision the trainer takes at setup
    (RunCompute.install_dense, before its kernels' own availability) and the plan and the
    coverage take (poros.plan.receipts.Request.of): ``choose`` (the setting, CUDA, Triton, the
    card), then the adapters the loader takes (``adapter``, as loaded; None: as
    adapter_backend_choice chooses them, ``peft`` as there), then the card's capability at
    the LoRA rank (``rank_reason``: poros.core.card.fused_rank_reason, where the plan knows the
    card)."""
    choice = choose(cfg, entry="dense", cuda=cuda, triton=triton, gpu_reason=gpu_reason)
    if not choice.fused:
        return DenseFused(False, choice.blocked)
    why = adapter_fused_reason(adapter if adapter is not None
                               else adapter_backend_choice(cfg.adapter_backend, peft))
    if why is None:
        why = rank_reason
    return DenseFused(why is None, why)


def text_config_value(config: Any, name: str) -> Any:
    """``name`` of a LOADED model config, b7df188e1's trainer lookup exactly
    (PorosTrainer._final_logit_softcapping): its ``get_text_config()`` where that is callable
    (a transformers config's text sub-config, or itself where it has none), else the object
    itself, read by attribute only (a dict's keys are not its attributes). None where it has
    none. config.json as the planner reads it: json_text_value."""
    if config is None:
        return None
    get_text = getattr(config, "get_text_config", None)
    return getattr(get_text() if callable(get_text) else config, name, None)


def json_text_value(config_json: Any, name: str) -> Any:
    """``name`` of config.json (a dict) as the loaded config's get_text_config() would give it:
    its ``text_config`` where there is one (only it), else its top level. The planner's reading
    of what text_config_value reads from the loaded model."""
    if not isinstance(config_json, dict):
        return None
    text = config_json.get("text_config")
    return (text if isinstance(text, dict) else config_json).get(name)


def logit_softcap(*configs: Any) -> Optional[float]:
    """The final logit soft cap a model's loaded configs set (text_config_value), the first that
    sets one, or None: any value set is a cap (0.0 too). PorosTrainer._final_logit_softcapping;
    the planner's config.json: json_logit_softcap."""
    for config in configs:
        value = text_config_value(config, "final_logit_softcapping")
        if value is not None:
            return value
    return None


def logit_scale(*configs: Any) -> Optional[float]:
    """The factor a model's loaded configs multiply the LM head's logits by before any soft cap
    (``output_multiplier``, Muse Glimmer), the first that sets one, or None."""
    for config in configs:
        value = text_config_value(config, "output_multiplier")
        if value is not None:
            return value
    return None


def json_logit_softcap(config_json: Any) -> Optional[float]:
    """logit_softcap of config.json (json_text_value)."""
    return json_text_value(config_json, "final_logit_softcapping")


def attention_softcap(*configs: Any) -> Optional[float]:
    """The attention logit soft cap (attn_logit_softcapping) of loaded configs, as logit_softcap
    reads its cap; the planner's: json_attention_softcap."""
    for config in configs:
        value = text_config_value(config, "attn_logit_softcapping")
        if value is not None:
            return value
    return None


def json_attention_softcap(config_json: Any) -> Optional[float]:
    """attention_softcap of config.json (json_text_value)."""
    return json_text_value(config_json, "attn_logit_softcapping")


def head_loss_chunked(*, capped: bool, looped: bool, want: bool) -> bool:
    """Whether a head's loss runs a chunk of rows at a time with its soft cap
    (RunCompute.install_head_loss): a capped head, always on a looped decoder, else where
    chunked_softcap_loss is set (``want``; a resume's recorded loss in its place)."""
    return capped and (looped or want)


def classic_head(*, fused: bool, capped: bool, loss_chunked: bool, plain: bool = True) -> str:
    """The classic loop's LM head (DeviceHead.fused_dense_applies): "chunked", the fused head a
    chunk of rows at a time, where the dense fused compute ran, the head is a plain linear
    without a bias computing in fp32 (``plain``: no adapter on it, no bias), and it has no soft
    cap or its loss is the chunked soft-capped one; else "full", the logits."""
    return "chunked" if fused and plain and (loss_chunked or not capped) else "full"


def _moe_expert(cfg: Any, *, cuda: bool, triton: bool, silu_experts: bool,
                gpu_reason: Optional[str] = None) -> tuple[str, Optional[str]]:
    if cfg.moe_expert_compute is not None:
        return cfg.moe_expert_compute, None
    if cfg.moe_expert_grouping is not None:  # a setting of the reference compute's
        return "reference", (f"moe_expert_grouping: {cfg.moe_expert_grouping} groups the "
                             "reference compute's rows")
    why = ("the fused expert compute needs CUDA" if not cuda
           else "the fused expert compute needs Triton, which is not installed" if not triton
           else f"the fused expert compute: {gpu_reason}" if gpu_reason
           else f"torch_dtype {cfg.torch_dtype}: the fused expert compute is bf16"
           if cfg.torch_dtype != "bfloat16"
           else f"store {cfg.store}: the fused expert compute reads the RAM or SSD store"
           if cfg.store not in ("ram", "ssd")
           else "fused_compute: false" if cfg.fused_compute is False
           else "the model's experts are not SiLU, which the fused kernels compute"
           if not silu_experts
           else None)
    return ("reference", why) if why else ("auto", None)


# -- the attention kernel of a dense model ------------------------------------------------------

#: unset, the memory-efficient kernel runs where one fp32 score matrix of a micro-batch would take
#: more than this share of the GPU's total memory: the math backend holds it with its softmax in
#: the forward and two more in the backward (four in all, up to 40% of the card), beside the
#: block's weights and activations. Total, not free: the same config on the same card decides the
#: same every time, before the load or after, streamed or resident, in training, a resume or an
#: eval. Measured: the 27B at 8,192 tokens on an A100 40 GB held 37.9 GB on the math backend at
#: 0.2, 26.3 GB at 16,384 tokens on the efficient kernel.
SCORE_SHARE = 0.1

# What a run records (ran_compute's attention_reason) and the refusal of
# memory_efficient_attention: true where it cannot run.
ATTENTION_SET_ON = "memory_efficient_attention is set to true"
ATTENTION_SET_OFF = "memory_efficient_attention is set to false"
ATTENTION_LONG = ("the fp32 score matrix for {rows} x {length} tokens would take {scores}, above "
                  "{share:.0%} of the GPU's {total} memory")
ATTENTION_SHORT = ("the fp32 score matrix for {rows} x {length} tokens takes {scores}, within "
                   "{share:.0%} of the GPU's {total} memory")
ATTENTION_FREE = "deterministic is false, so torch chooses the SDPA kernel"
ATTENTION_NEEDS_CUDA = "memory_efficient_attention: true cannot run without a CUDA GPU"
ATTENTION_NOT_SDPA = "this model does not use transformers SDPA attention"
ATTENTION_UNROUTABLE = "this model uses {why}, which the memory-efficient kernel does not support"


def _gib(n: float) -> str:
    return f"{n / 2**30:.2f} GiB"


@dataclass(frozen=True)
class AttentionChoice:
    """``attention_choice``'s decision."""

    #: "efficient" (the memory-efficient kernel), "math" (the math backend, as 1.0.0) or "torch"
    #: (deterministic false: torch picks)
    kernel: str
    #: why, in words (ran_compute's attention_reason)
    reason: str


def score_bytes(length: int, heads: int, rows: int = 1) -> int:
    """Bytes of one fp32 [rows, heads, length, length] attention score matrix: what the math
    backend materializes per attention call."""
    return int(rows) * int(heads) * int(length) * int(length) * 4


def pass_rows(cfg: Any) -> int:
    """Rows one forward pass holds: ``per_device_batch_size``, twice that for preference pairs
    (chosen and rejected pass together): a pair recipe named, pair data as the recipe resolved
    it (``cfg._data_shape``, set once from ``poros.recipes.choose``; a recipe left "auto" on a
    pair file), or the pair recipe poros train resolved from the data (PorosConfig.tell_loop).
    The plan and the run both read it here. A caller that sees the first pass's rows decides
    from those."""
    from poros.recipes import PAIRS

    rows = int(getattr(cfg, "per_device_batch_size", 1) or 1)
    pairs = (getattr(cfg, "recipe", None) in PAIRS
             or getattr(cfg, "_data_shape", None) == "pairs"
             or getattr(cfg, "_loop", None) in PAIRS)
    return rows * (2 if pairs else 1)


def attention_choice(cfg: Any, *, heads: int, total_bytes: Optional[int],
                     rows: Optional[int] = None, sdpa: bool = True, dropout: float = 0.0,
                     attn_softcap: Optional[float] = None) -> AttentionChoice:
    """A dense model's attention kernel for a run of ``cfg`` on a CUDA GPU of ``total_bytes``
    total memory (None: unknown). Inputs that are the same for a config on a card every time,
    so the plan before the download and the run after the load decide alike, in this order:

    * ``sdpa``: the model runs transformers' SDPA attention (``attn_implementation`` unset or
      ``"sdpa"``); else "math" (nothing to route);
    * ``deterministic`` false: "torch" (torch picks; no [T, T] matrix is assumed), unless
      ``memory_efficient_attention`` is true;
    * ``dropout`` (the text config's ``attention_dropout``) above 0, or an attention soft cap
      (``attn_logit_softcapping``): "math", every call being one the kernel does not compute;
    * ``memory_efficient_attention``: where set, as set;
    * else "efficient" exactly where ``score_bytes(max_seq_length, heads, rows)`` >
      ``SCORE_SHARE`` x ``total_bytes`` (``rows``: ``pass_rows(cfg)`` unless given); total
      unknown: "math".
    """
    want = getattr(cfg, "memory_efficient_attention", None)
    if not sdpa:
        return AttentionChoice("math", ATTENTION_NOT_SDPA)
    if not getattr(cfg, "deterministic", True) and want is not True:
        return AttentionChoice("torch", ATTENTION_FREE)
    if dropout and float(dropout) > 0:
        return AttentionChoice("math", ATTENTION_UNROUTABLE.format(why="attention dropout"))
    if attn_softcap is not None:
        return AttentionChoice("math", ATTENTION_UNROUTABLE.format(why="an attention soft cap"))
    if want is True:
        return AttentionChoice("efficient", ATTENTION_SET_ON)
    if want is False:
        return AttentionChoice("math", ATTENTION_SET_OFF)
    rows = int(rows if rows is not None else pass_rows(cfg))
    length = int(cfg.max_seq_length)
    need = score_bytes(length, heads, rows)
    words = dict(rows=rows, length=length, scores=_gib(need), share=SCORE_SHARE,
                 total="unknown memory" if total_bytes is None else _gib(total_bytes))
    if total_bytes is not None and need > SCORE_SHARE * total_bytes:
        return AttentionChoice("efficient", ATTENTION_LONG.format(**words))
    return AttentionChoice("math", ATTENTION_SHORT.format(**words))


def restored_attention(recorded: Optional[str], own: Optional[str], *, deterministic: bool,
                       sdpa: bool) -> Optional[str]:
    """The attention kernel a resume (or an eval of a checkpoint) runs, from its checkpoint's
    recorded kernel (``recorded``; None or another word: none recorded, the math backend) and
    the kernel this run would choose (``own``): None where nothing is pinned and ``own`` stands
    (torch picked there; or torch picks here and the record is not the memory-efficient
    kernel); the math backend with determinism off is torch's pick; the memory-efficient kernel
    on a model that does not run SDPA cannot be installed and runs math. The one rule the run
    (RunCompute.keep_checkpoint_attention, apply_attention) and the plan
    (poros.plan.make.attention_kernel) both take."""
    if recorded == "torch" or (own == "torch" and recorded != "efficient"):
        return None
    kernel = recorded if recorded in ("efficient", "math") else "math"
    if kernel == "math" and not deterministic:
        return "torch"
    if kernel == "efficient" and not sdpa:
        return "math"  # apply_attention: install_long_sdpa takes no other attention
    return kernel


# -- poros.Run's LM head at long rows -------------------------------------------------------------

#: unset, poros.Run (chats, pairs, the Python API) takes its per-token log probabilities through the
#: chunked head where one pass's fp32 logits (rows x max_seq_length x vocabulary) would take more
#: than this share of the GPU's total memory: the full-logits route holds them with their
#: log-softmax and their gradient. Every published and certified run is far below it.
HEAD_SHARE = 0.125

# What a run records (ran_compute's run_head_reason) and the refusal of
# chunked_head: true where it cannot run.
HEAD_SET_ON = "chunked_head is set to true"
HEAD_SET_OFF = "chunked_head is set to false"
HEAD_LONG = ("full fp32 logits ({rows} x {length} tokens, vocab {vocab}) would take {logits}, "
             "above {share:.1%} of the GPU's {total} memory")
HEAD_SHORT = ("full fp32 logits ({rows} x {length} tokens, vocab {vocab}) take {logits}, within "
              "{share:.1%} of the GPU's {total} memory")
HEAD_NOT_PLAIN = "the LM head must be a frozen, bias-free fp32 linear layer without LoRA"
#: 1.0.5: a dense Qwen3.5 model's run head is chunked at every length (no published or certified
#: run is of one): only the positions with a target, in bf16 halves. At Qwen3.8-27B's head (RTX
#: 4090), its log probabilities within 5e-5 of the full fp32 logits' (|log p| up to 28: 2e-6
#: relative), the hidden state's gradient within 5e-5 (relative, norm), in about half the time
#: (1 x 2,048 tokens, a third without a target: 130 ms against 242).
HEAD_GRAPHED = ("a dense Qwen3.5 model's head: the logits of the positions with a target only, a "
                "chunk of rows at a time")


@dataclass(frozen=True)
class HeadChoice:
    """``head_choice``'s decision."""

    #: "chunked" (poros.core.fused.head.HeadTokenLogprobs) or "full" (the logits, as 1.0.0)
    kernel: str
    #: why, in words (ran_compute's run_head_reason)
    reason: str


def logits_bytes(length: int, vocab: int, rows: int = 1) -> int:
    """Bytes of one pass's fp32 logits [rows, length, vocab]."""
    return int(rows) * int(length) * int(vocab) * 4


def head_choice(cfg: Any, *, vocab: int, total_bytes: Optional[int], rows: Optional[int] = None,
                plain: bool = True, graphed: bool = False) -> HeadChoice:
    """How ``poros.Run`` takes a dense model's per-token log probabilities on a CUDA GPU of
    ``total_bytes`` total memory (None: unknown), decided once a run, from inputs that are the
    same for a config on a card every time (the plan before the download decides alike):

    * ``plain`` false (the head is not a frozen fp32-computing linear without a bias): "full";
    * ``chunked_head`` set: as set;
    * ``graphed`` (a dense Qwen3.5 model, 1.0.5): "chunked" (HEAD_GRAPHED);
    * else "chunked" exactly where ``logits_bytes(max_seq_length, vocab, rows)`` > ``HEAD_SHARE``
      x ``total_bytes`` (``rows``: ``pass_rows(cfg)`` unless given); total unknown: "full".
    """
    want = getattr(cfg, "chunked_head", None)
    if not plain:
        return HeadChoice("full", HEAD_NOT_PLAIN)
    if want is True:
        return HeadChoice("chunked", HEAD_SET_ON)
    if want is False:
        return HeadChoice("full", HEAD_SET_OFF)
    if graphed:
        return HeadChoice("chunked", HEAD_GRAPHED)
    rows = int(rows if rows is not None else pass_rows(cfg))
    length = int(cfg.max_seq_length)
    need = logits_bytes(length, vocab, rows)
    words = dict(rows=rows, length=length, vocab=vocab, logits=_gib(need), share=HEAD_SHARE,
                 total="unknown memory" if total_bytes is None else _gib(total_bytes))
    if total_bytes is not None and need > HEAD_SHARE * total_bytes:
        return HeadChoice("chunked", HEAD_LONG.format(**words))
    return HeadChoice("full", HEAD_SHORT.format(**words))


#: Rows poros.Run's chunked head takes a chunk at a time (poros.core.fused's run head).
RUN_HEAD_CHUNK = 512
# What a run records (ran_compute's run_head_reason): a head its chunked loss decides, and a head
# a resume takes from its checkpoint.
HEAD_BY_LOSS = "chunked_softcap_loss is active, which also chunks the poros.Run head"
HEAD_KEPT = "kept from the checkpoint's run: {reason}"
HEAD_UNRECORDED = "checkpoint recorded no head mode"


@dataclass(frozen=True)
class RunHeadInputs:
    """What decides poros.Run's head (run_head_decision): the run reads each from its loaded
    model and card; the plan, from config.json, the config and the card it plans for."""

    #: a dense model on a CUDA GPU (no Mac, no MoE store): only there is a run head chosen
    dense_cuda: bool
    #: the soft-capped head's loss runs in chunks (a looped decoder's; chunked_softcap_loss)
    loss_chunked: bool
    #: the LM head is a linear without a bias
    linear_no_bias: bool
    #: its weight does not train (freeze_lm_head, and no adapter on it)
    frozen: bool
    #: its table computes in fp32 (k-bit preparation's cast, an fp32 model)
    table_fp32: bool
    vocab: int
    #: the card's total memory, bytes (None: unknown)
    total_bytes: Optional[int]
    #: rows one pass holds
    rows: int
    #: a resume's checkpoint's recorded head ("chunked", "full"; "" for none recorded): it stands;
    #: None for a run that decides afresh
    pinned: Optional[str] = None
    #: why the checkpoint's run took its head, as it recorded it (with ``pinned``)
    pinned_reason: Optional[str] = None
    #: a dense Qwen3.5 model (poros.preflight.fit.graphed_model): its head is chunked unset
    graphed: bool = False


#: Rows the classic loop's fused head takes a chunk at a time (poros.core.fused.head.CHUNK_ROWS).
CLASSIC_HEAD_CHUNK = 1024


@dataclass(frozen=True)
class HeadHolds:
    """What an LM head holds on the device at once for one micro-batch (head_holds), beyond a
    table resident there: bytes of the head weight's device copies, of [rows, vocab] buffers,
    and of the hidden state's fp32 gradient a chunked head keeps; and, on its first call, the
    exactness probe's two copies of a resident table (DeviceHead.values_bf16), held alone before
    any of the rest."""

    weight: int
    vocab: int
    hidden: int
    probe: int = 0

    @property
    def total(self) -> int:
        return max(self.probe, self.weight + self.vocab + self.hidden)


def head_holds(head: str, *, vocab: int, hidden: int, tokens: int, capped: bool,
               bf16_values: bool, offloaded: bool, uploaded: bool,
               loss_chunked: bool = False, table_bf16: Optional[bool] = None,
               kept_logits: bool = False, first_call: bool = True) -> HeadHolds:
    """The bytes ``head`` holds at once, read off its code paths (one micro-batch of ``tokens``
    positions):

    ``head``: "chunked", the classic loop's fused head (poros.train.head.DeviceHead
    .fused_dense_loss: dense_head_inputs, then HeadCrossEntropy over 1,024 rows a chunk);
    "run-chunked", poros.Run's chunked head (run.hidden_logprobs: plain_head_inputs, or
    dense_head_inputs where its loss is the chunked soft-capped one, ``loss_chunked``; then
    HeadTokenLogprobs over 512 rows a chunk); "full", every position's logits
    (_logits_from_hidden, then the classic loss or run.token_logprobs).

    The table: ``table_bf16``, an offloaded table kept in bf16 as the run loaded it
    (torch_dtype bfloat16: it crosses as it is); ``bf16_values``, its values exactly bf16 ones
    (that, or an fp32 load of a bf16 checkpoint). A resident table is k-bit preparation's fp32.

    The weight: the fused head's inputs (dense_head_inputs) multiply a bf16 copy where the
    values are bf16: a resident table cast down (2 bytes a weight); an offloaded bf16 table
    crossing, or uploaded, as it is (2); an offloaded fp32 one crossing in fp32 (4), and cast
    down beside it where its values are bf16 (2 more). The fp32 heads (plain_head_inputs,
    _logits_from_hidden) use a resident table as it is; an offloaded one is cast to fp32 for
    the micro-batch (4), beside the block-major update's upload (``uploaded``: block_major.py
    keeps it for the head) where that crossed in bf16 (2 more). On its ``first_call`` the
    fused head's inputs decide whether a resident table's values are bf16 ones
    (DeviceHead.values_bf16): its bf16 copy and that copy widened, 6 bytes a weight, held
    together before any buffer of the head.

    The [rows, vocab] buffers (fp32 unless said):
    - the full logits: the logits, the shifted copy or a row's float, the log-softmax and its
      gradient: three; a soft cap's divide, tanh and product make it four; one more where the
      caller keeps the logits through the backward (``kept_logits``: poros.Run's head on the
      block-major path, block_major.py's ``logits`` until its autograd.grad returns);
    - the classic chunk: its logits, and, multiplying them back in bf16 pieces (_mm_f32's
      split), their bf16 head, that head widened, the difference, and its bf16 tail: 3.5
      buffers at the peak; 2 without the split;
    - poros.Run's chunk: the forward's logits and logsumexp's own temporary, with a cap its tanh
      and the previous chunk's tanh (still bound to ``_`` while the next chunk's logits are
      made: two chunks or more); the backward's logits, a cap's tanh, and the split's 2.5 where
      the weight is bf16 (a chunked soft-capped loss's dense inputs), else logsumexp's one."""
    w = vocab * hidden
    table_bf16 = bf16_values if table_bf16 is None else table_bf16
    fp32_copy = (4 * w + (2 * w if uploaded and table_bf16 else 0)) if offloaded else 0
    if head == "full":
        buffers = 3 + (1 if capped else 0) + (1 if kept_logits else 0)
        return HeadHolds(fp32_copy, buffers * tokens * vocab * 4, 0)
    dense_inputs = head == "chunked" or (head == "run-chunked" and loss_chunked)
    probe = 0
    if dense_inputs:
        if not offloaded:
            weight = 2 * w if bf16_values else 0
            probe = 6 * w if first_call else 0
        elif table_bf16:
            weight = 2 * w
        else:
            weight = 4 * w + (2 * w if bf16_values else 0)
    else:  # plain_head_inputs: fp32, the table's own where resident
        weight = fp32_copy
    if head == "chunked":
        rows = min(tokens, CLASSIC_HEAD_CHUNK)
        buffers = 3.5 if bf16_values else 2.0
    else:
        rows = min(tokens, RUN_HEAD_CHUNK)
        split = loss_chunked and bf16_values
        forward = 2 + (1 if capped else 0) + (1 if capped and tokens > RUN_HEAD_CHUNK else 0)
        backward = 1 + (1 if capped else 0) + (2.5 if split else 1)
        buffers = max(forward, backward)
    return HeadHolds(weight, int(buffers * rows * vocab * 4), tokens * hidden * 4, probe)


@dataclass(frozen=True)
class RunHead:
    """run_head_decision's: the head, why, and what it holds on the device (holds)."""

    #: "chunked" or "full"
    kernel: str
    reason: str
    #: rows a chunk of the chunked head (None: the full logits)
    chunk_rows: Optional[int]
    #: its loss is the chunked soft-capped one (its inputs the fused head's)
    loss_chunked: bool = False

    def holds(self, *, vocab: int, hidden: int, tokens: int, capped: bool, bf16_values: bool,
              offloaded: bool, uploaded: bool, table_bf16: Optional[bool] = None,
              block_major: bool = False) -> HeadHolds:
        """What this head holds at once on a path (head_holds): on the block-major path
        (``block_major``) its caller keeps the full logits through the backward."""
        return head_holds("run-chunked" if self.kernel == "chunked" else "full", vocab=vocab,
                          hidden=hidden, tokens=tokens, capped=capped, bf16_values=bf16_values,
                          offloaded=offloaded, uploaded=uploaded,
                          loss_chunked=self.loss_chunked, table_bf16=table_bf16,
                          kept_logits=block_major and self.kernel == "full")


def run_head_decision(cfg: Any, inputs: RunHeadInputs) -> RunHead:
    """poros.Run's head for ``cfg`` from ``inputs``, the one decision the run takes at its load
    (poros.train.compute.RunCompute) and the plan takes for the card it plans for
    (poros.plan.make.run_head): a chunked soft-capped loss chunks it; off a dense CUDA run, the
    full logits otherwise; a resume keeps its checkpoint's head (none recorded: the full
    logits); else head_choice (chunked_head, then one pass's logits against HEAD_SHARE of the
    card), a head that is not a frozen fp32 linear without a bias staying on the full logits."""
    if inputs.pinned is not None and inputs.dense_cuda:  # the record stands, whatever the loss
        kernel = inputs.pinned if inputs.pinned in ("chunked", "full") else "full"
        reason = (HEAD_KEPT.format(reason=inputs.pinned_reason or kernel)
                  if inputs.pinned in ("chunked", "full") else HEAD_UNRECORDED)
    elif inputs.loss_chunked:
        kernel, reason = "chunked", HEAD_BY_LOSS
    elif not inputs.dense_cuda:
        kernel, reason = "full", HEAD_NOT_PLAIN
    else:
        plain = inputs.linear_no_bias and inputs.frozen and inputs.table_fp32
        choice = head_choice(cfg, vocab=inputs.vocab, total_bytes=inputs.total_bytes,
                             rows=inputs.rows, plain=plain, graphed=inputs.graphed)
        kernel, reason = choice.kernel, choice.reason
    chunked = kernel == "chunked"
    return RunHead(kernel, reason, RUN_HEAD_CHUNK if chunked else None,
                   loss_chunked=inputs.loss_chunked)


# -- the Gated DeltaNet layers of a Qwen3.5 model ------------------------------------------------

#: 1.0.5: the kernel is the default on a CUDA GPU at every length, at the rule level where a
#: model's blocks stream (poros.train.compute). Measured on Qwen3.8-27B, RTX 4090, the
#: comparison's 1 x 4 rows (mean 316 tokens), path efficient, 30 updates: 7.06 s an update on the
#: graphed reference, 6.01 s on the kernel; 4 x 1: 4.55 s; relative error about 1.4e-6 of the
#: fp32 reference at 285 to 2,048 tokens; sequential and efficient bit for bit equal with it; a
#: line-by-line review of the kernels found no defect. Kept, the
#: evidence the opt-in rested on, the kernel then at the module level. Measured on
#: Qwen3.8-27B, RTX 4090, 1 row x 8 micro-batches, deterministic, the kernel at module level
#: (tree c38d84ff4), 2 to 4 updates each:
#:   512 tokens, efficient path: reference 13.2 to 14.5 s per update, kernel 16.4 to 16.7 s
#:     (about 15% slower), both 18.29 GiB peak;
#:   2,048, efficient: reference 53.9 s and 21.96 GiB, kernel 44.2 s and 18.83 GiB (windowed
#:     68.4 s, 18.83 GiB);
#:   4,096, sequential with tables in host RAM: reference 162 s and 11.96 GiB, kernel 135 to 136 s
#:     and 11.55 GiB (efficient: both out of memory).
#: 1,024 itself is unmeasured: the boundary only sits between 512 (reference faster) and 2,048
#: (kernel faster).
LINEAR_ATTENTION_REFERENCE_MAX = 1024
#: the model types whose Gated DeltaNet layers the switch routes, and the MoE ones it leaves alone
LINEAR_ATTENTION_DENSE = ("qwen3_5", "qwen3_5_text")
LINEAR_ATTENTION_MOE = ("qwen3_5_moe", "qwen3_5_moe_text")
#: The values of the config's linear_attention and of POROS_LINEAR_ATTENTION (``windowed``: the
#: reference's arithmetic in windows, bitwise where the row is a multiple of 64 tokens, else
#: within about 1e-7)
LINEAR_ATTENTION_MODES = ("reference", "windowed", "kernel")
LINEAR_ATTENTION_ENV = "POROS_LINEAR_ATTENTION"
#: the config field that sets the same switch (it wins where both are set and agree)
LINEAR_ATTENTION_FIELD = "linear_attention"

# What a run records (ran_compute's linear_attention_reason).
LINEAR_ATTENTION_SET = "{mode}: selected by POROS_LINEAR_ATTENTION"
LINEAR_ATTENTION_SET_FIELD = "{mode}: selected by the linear_attention setting"
#: The kernel where nothing asks for a mode, on a CUDA GPU (linear_attention_choice)
LINEAR_ATTENTION_DEFAULT = ("kernel: the default on a CUDA GPU (fp32, within about 1e-6 of the "
                            "reference; linear_attention=reference keeps the reference)")
LINEAR_ATTENTION_NO_CUDA = "reference: the kernel requires a CUDA GPU"
LINEAR_ATTENTION_WINDOWED_NO_CUDA = "reference: the windowed path requires a CUDA GPU"
LINEAR_ATTENTION_MOE_ONLY = ("reference: linear_attention and POROS_LINEAR_ATTENTION do not "
                             "apply to Qwen3.5/3.6 MoE models")
LINEAR_ATTENTION_PROBE = "reference: the GPU kernel probe did not pass: {why}"
# A POROS_LINEAR_ATTENTION value none of LINEAR_ATTENTION_MODES (linear_attention_forced).
LINEAR_ATTENTION_MODE_UNKNOWN = ("Unsupported linear-attention mode {env}={value!r}; this run "
                                 "stopped.")
LINEAR_ATTENTION_MODE_UNKNOWN_FIX = "Set {env} to one of {modes}, or unset it."
# The config's linear_attention and POROS_LINEAR_ATTENTION both set, to different modes.
LINEAR_ATTENTION_CLASH = ("Training stopped because linear_attention is {field} and {env} is "
                          "{env_value}. Poros cannot tell which mode to use.")
# The two set to different modes on a run that continues from a checkpoint (or scores one): not
# refused; the checkpoint's recorded mode runs, said once (RunCompute.keep_checkpoint_
# linear_attention).
LINEAR_ATTENTION_CLASH_KEPT = ("linear_attention is {field} and {env} is {env_value}. This run "
                               "continues from a checkpoint, so it keeps the recorded mode "
                               "({mode}) and ignores both.")
# poros train's resume of a kernel run that recorded path fast, where the check refuses fast for
# GPU memory and passes efficient (the same side of the rule: the same results with the kernel).
LINEAR_ATTENTION_PATH_ADOPTED_EFFICIENT = ("switched from the checkpoint's fast path to "
                                           "efficient because GPU memory is too tight for fast "
                                           "(efficient gives the same results with the kernel)")
LINEAR_ATTENTION_CLASH_FIX = ("Unset {env}, remove linear_attention from the config, or set "
                              "both to the same mode.")
# A training resume of a kernel run on the other kind of path: the kernel's sequential path and
# its efficient and fast paths end on different adapters (efficient and fast end on the same).
# Said by the trainer at its load (poros.train.compute) and, for a path you set, by poros train
# before the load (poros.preflight.resume.adopt_kernel_path).
LINEAR_ATTENTION_PATH_RESUME_REFUSED = ("Resume stopped because this kernel checkpoint trained "
                                        "on {ran}, while this run would use {now}. The "
                                        "linear-attention kernel gives different results on "
                                        "sequential versus efficient or fast.")
LINEAR_ATTENTION_PATH_RESUME_REMEDY = ("Pass path={ran} (or --path {ran} with a config file) to "
                                       "resume on the recorded path. Or start a new run from "
                                       "this adapter on the standard implementation with --from, "
                                       "linear_attention=reference and POROS_LINEAR_ATTENTION "
                                       "unset.")
# poros train's resume of a kernel checkpoint with path unset: the path its run trained on
# (ran_path), taken before the pre-run check (path_reason), and what the check's memory refusal
# of that path adds to its hint.
LINEAR_ATTENTION_PATH_ADOPTED = ("kept path {path} from the checkpoint because the kernel gives "
                                 "different results on sequential vs efficient or fast")
LINEAR_ATTENTION_PATH_ADOPTED_FIX = ("Free GPU memory and resume again (this resume keeps "
                                     "{path}, the path the kernel run trained on), or start a "
                                     "new run from this adapter with --from, "
                                     "linear_attention=reference and POROS_LINEAR_ATTENTION "
                                     "unset")
# The pre-run check's notes (the plan's warnings) on a dense Qwen3.5 model on a CUDA GPU: the
# kernel suggested at rows this long with the switch unset, and said to be slower at rows this
# short where it is set. Notes only: they decide nothing. (The figures: the measurements above
# LINEAR_ATTENTION_REFERENCE_MAX.)
LINEAR_ATTENTION_HINT_MIN = 2048
LINEAR_ATTENTION_HINT_LONG = ("rows this long ran faster in less GPU memory with the kernel, "
                              "the default where measured (linear_attention=reference is set)")
#: no longer said: at the rule level the kernel measured faster at every length (kept for the
#: filters that read LINEAR_ATTENTION_HINTS)
LINEAR_ATTENTION_HINT_SHORT = ("linear_attention=kernel measured slower than the standard "
                               "implementation on rows this short")
LINEAR_ATTENTION_HINTS = (LINEAR_ATTENTION_HINT_LONG, LINEAR_ATTENTION_HINT_SHORT)


def _env_mode() -> Optional[str]:
    """POROS_LINEAR_ATTENTION as this process has it, stripped and lower-cased (None: unset or
    empty), not yet judged."""
    import os

    return os.environ.get(LINEAR_ATTENTION_ENV, "").strip().lower() or None


def linear_attention_clash(cfg: Any) -> Optional[Exception]:
    """The refusal of ``cfg``'s ``linear_attention`` and POROS_LINEAR_ATTENTION set to different
    modes (a PorosConfigError, returned, not raised), else None. Refused only where a run starts
    fresh (``linear_attention_forced(fresh=True)``, PorosTrainer.train with no resume); a run that
    continues from a checkpoint, or scores one, runs the checkpoint's recorded mode instead."""
    from poros.core.errors import PorosConfigError

    field = getattr(cfg, LINEAR_ATTENTION_FIELD, None) if cfg is not None else None
    forced = _env_mode()
    if field is None or forced is None or forced == field or forced not in LINEAR_ATTENTION_MODES:
        return None
    return PorosConfigError(
        LINEAR_ATTENTION_CLASH.format(field=field, env=LINEAR_ATTENTION_ENV, env_value=forced),
        remediation=LINEAR_ATTENTION_CLASH_FIX.format(env=LINEAR_ATTENTION_ENV))


def linear_attention_forced(cfg: Any = None, *, fresh: bool = True) -> Optional[str]:
    """The linear-attention mode asked for: ``cfg``'s ``linear_attention`` where it is set, else
    POROS_LINEAR_ATTENTION as this process has it, stripped and lower-cased; None where neither
    is set (or the variable is empty), else one of ``LINEAR_ATTENTION_MODES``. A variable value
    none of them is refused (PorosConfigError): by ``poros train`` before its checks, and by the
    trainer at its load. The two set to different modes: refused where the run starts ``fresh``
    (``linear_attention_clash``); a continuation (``fresh`` False: a resume, Run.open, an eval)
    takes the field, and its checkpoint's recorded mode then wins
    (RunCompute.keep_checkpoint_linear_attention), the clash said once
    (LINEAR_ATTENTION_CLASH_KEPT)."""
    from poros.core.errors import PorosConfigError

    forced = _env_mode()
    if forced is not None and forced not in LINEAR_ATTENTION_MODES:
        raise PorosConfigError(
            LINEAR_ATTENTION_MODE_UNKNOWN.format(env=LINEAR_ATTENTION_ENV, value=forced),
            remediation=LINEAR_ATTENTION_MODE_UNKNOWN_FIX.format(
                env=LINEAR_ATTENTION_ENV, modes=", ".join(LINEAR_ATTENTION_MODES)))
    field = getattr(cfg, LINEAR_ATTENTION_FIELD, None) if cfg is not None else None
    if field is None:
        return forced
    if forced is not None and forced != field and fresh:
        raise linear_attention_clash(cfg)
    return field


def linear_attention_asked(cfg: Any) -> Optional[str]:
    """``linear_attention_forced`` for a note, never a refusal: the mode asked for, None where
    nothing is (a value it would refuse counts as nothing: poros train refuses it first)."""
    from poros.core.errors import PorosConfigError

    try:
        return linear_attention_forced(cfg)
    except PorosConfigError:
        return getattr(cfg, LINEAR_ATTENTION_FIELD, None)


def linear_attention_hint(cfg: Any, *, model_type: Optional[str], cuda: bool) -> Optional[str]:
    """The pre-run check's one note on linear attention, or None: on a dense Qwen3.5 model on a
    CUDA GPU, the kernel suggested where nothing asks for a mode and ``max_seq_length`` is at
    least LINEAR_ATTENTION_HINT_MIN; said to be slower where the kernel is asked for and
    ``max_seq_length`` is at most LINEAR_ATTENTION_REFERENCE_MAX. Nothing for a resume
    (``_resumed_linear_attention``, a mode recorded or not). Decides nothing."""
    if not cuda or model_type not in LINEAR_ATTENTION_DENSE:
        return None
    if isinstance(getattr(cfg, "_resumed_linear_attention", None), dict):
        # any resume keeps its checkpoint's mode (none recorded: the reference): the note is for
        # new runs
        return None
    asked = linear_attention_asked(cfg)
    length = getattr(cfg, "max_seq_length", 0) or 0
    if asked == "reference" and length >= LINEAR_ATTENTION_HINT_MIN:
        return LINEAR_ATTENTION_HINT_LONG
    return None


@dataclass(frozen=True)
class LinearAttentionChoice:
    """``linear_attention_choice``'s decision."""

    #: "reference", "windowed" or "kernel"
    mode: str
    #: why, in words (ran_compute's linear_attention_reason)
    reason: str
    #: set by the config's linear_attention or POROS_LINEAR_ATTENTION (a forced mode is not
    #: probed away to the reference)
    forced: bool = False


def linear_attention_choice(cfg: Any, *, model_type: Optional[str], cuda: bool,
                            forced: Optional[str] = None) -> Optional[LinearAttentionChoice]:
    """How a run's Gated DeltaNet layers compute, from ``model_type``, ``cuda`` and ``forced``
    alone (``cfg`` is read only for whether its linear_attention set ``forced``, which the
    recorded reason says; the row length plays no part): None for a model without them
    (nothing recorded); the reference for the MoE Qwen3.5 types (not routed); ``forced``
    (``linear_attention_forced``'s value, one of ``LINEAR_ATTENTION_MODES``) as set (the trainer
    probes the card for the kernel and keeps the reference where there is no CUDA GPU or the
    probe refuses), the kernel and the windowed path alike the reference without a CUDA GPU;
    unset, the kernel on a CUDA GPU, else the reference."""
    if model_type in LINEAR_ATTENTION_MOE:
        return LinearAttentionChoice("reference", LINEAR_ATTENTION_MOE_ONLY)
    if model_type not in LINEAR_ATTENTION_DENSE:
        return None
    if forced is not None:
        if forced not in LINEAR_ATTENTION_MODES:
            raise ValueError(f"Unsupported value {LINEAR_ATTENTION_ENV}={forced!r}; expected one "
                             f"of {', '.join(LINEAR_ATTENTION_MODES)}.")
        if forced == "kernel" and not cuda:
            return LinearAttentionChoice("reference", LINEAR_ATTENTION_NO_CUDA, True)
        if forced == "windowed" and not cuda:  # measured on CUDA only: a Mac keeps the reference
            return LinearAttentionChoice("reference", LINEAR_ATTENTION_WINDOWED_NO_CUDA, True)
        by_field = getattr(cfg, LINEAR_ATTENTION_FIELD, None) == forced
        said = LINEAR_ATTENTION_SET_FIELD if by_field else LINEAR_ATTENTION_SET
        return LinearAttentionChoice(forced, said.format(mode=forced), True)
    if cuda:
        return LinearAttentionChoice("kernel", LINEAR_ATTENTION_DEFAULT)
    return LinearAttentionChoice("reference", LINEAR_ATTENTION_NO_CUDA)


#: What a run's allocator leaves cached, and one capture past the budget, beside the layer graphs.
GRAPHS_MARGIN = 768 << 20


def glimmer_two_passes(cfg: Any, block_size: Optional[int] = None) -> bool:
    """Whether a Muse Glimmer run set as ``cfg`` may take the two passes written for it
    (poros.core.fused.two_passes), which the plan reads too: only what is proven to train the same
    bits on them, and faster. One layer a block, streamed from host RAM, NF4 in bf16 at full
    precision, no dropout, GEMMs not pinned, a LoRA on every linear layer (the default, all-linear
    or their names; a pattern's reach is not known here). The model's own half is
    RunCompute.two_passes'."""
    named = cfg.lora_target_modules
    every = named in (None, "all-linear") or isinstance(named, (list, tuple)) and set(named) >= {
        f"{p}_proj" for p in ("q", "k", "v", "o", "gate", "up", "down")}
    return (every and (block_size or cfg.block_size) == 1 and not cfg.resident_blocks
            and cfg.store != "ssd" and cfg.quantization == "nf4" and cfg.torch_dtype == "bfloat16"
            and cfg.precision != "fast" and not cfg.lora_dropout
            and os.environ.get("POROS_PACK_MICRO_BATCHES", "0").strip() != "1")


def graphs_room(usable: float, need: float, slab: float) -> int:
    """Bytes the layer graphs (poros.core.fused.layer_graphs) may take of ``usable``, beside the
    ``need`` of an update without them; 0 where not even their ``slab`` (one layer's dequantized
    weights) fits. How many graphs a run has never changes a value, so this may follow the room."""
    left = usable - need - GRAPHS_MARGIN
    return int(left) if left >= slab else 0


def head_pass_bytes(vocab: int, tokens: int) -> int:
    """The logits' buffers of poros.Run's chunked head on a soft-capped head (head_holds: four of
    RUN_HEAD_CHUNK rows at most)."""
    return 4 * min(RUN_HEAD_CHUNK, tokens) * vocab * 4

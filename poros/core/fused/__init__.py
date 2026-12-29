"""Fused compute for LoRA over a frozen NF4 base (CUDA, Triton).

PEFT's LoRA layer over a bitsandbytes ``Linear4bit`` runs ~10 elementwise passes per linear on
fp32 activations (cast, clone, scale, add, ...), and a SwiGLU MLP adds its activation and product
on fp32 tensors 3.6x the hidden width. ``install`` routes those modules through the autograd
Functions of ``poros.core.fused.lora`` instead: the same precisions (bf16 frozen GEMMs, fp32
adapter path and activations), a few fused kernels instead of the pass chains. It covers:

* a Qwen2 decoder layer whole (``_layer_forward``: transformers' layer and attention code over
  the fused Functions): RMSNorm, q/k/v with the rotary embedding in their epilogue, the model's
  attention (the memory-efficient SDPA kernel where it computes the call as specified:
  ``poros.core.fused.attention``), o with the residual add, RMSNorm, SwiGLU with the residual add;
* every other PEFT LoRA layer over a ``Linear4bit`` with one plain adapter (fp32 LoRA weights,
  no DoRA, no LoRA bias): its forward becomes ``LoraLinears`` on that linear alone;
* a Qwen2/Qwen3/Llama/Mistral-style attention's q/k/v (called in that order on one input): one
  ``LoraLinears`` over the three, the input cast once;
* a SwiGLU MLP of those classes: one ``SwiGLUMLP``;
* a Qwen3.5 decoder layer: transformers' forward, its two residual adds made by the token mixer's
  output linear and the MLP in their epilogues (``_zc_layer_forward``).

Anything else keeps PEFT's forward. Every Poros path runs the same installed modules, so streamed,
resident, sequential and block-major stay bitwise-equal to each other; against PEFT's own modules
the values agree to fp32 rounding (the sums are formed in another order), within what a one-ulp
change of an fp32 input already moves the stock modules by (their frozen GEMMs take bf16
inputs). ``uninstall`` restores the original forwards.

``output_unused(layer)``: within it, the layer's MLP skips its frozen down GEMM -- for a
rematerialization whose output only roots the gradient (the last layer of a recomputed block):
no gradient reads that output's value, so every gradient is unchanged (tested bitwise).
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import types
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
from torch import nn

from poros.core.fused_tiles import pad, rope_kernel_head_dim

logger = logging.getLogger(__name__)

# Attention / MLP classes whose forward is the pattern fused here (checked by name: no import of
# any one family is needed). q/k/v are called in that order on one tensor; the MLP is
# down(act(gate(x)) * up(x)) with act SiLU; the decoder layer adds the MLP output straight to the
# residual (no norm after the MLP), which is what lets ``output_unused`` skip the down GEMM.
QKV_ATTENTION = ("Qwen2Attention", "Qwen3Attention", "LlamaAttention", "MistralAttention",
                 "Qwen3_5Attention", "MuseGlimmerTextAttention")
SWIGLU_MLP = ("Qwen2MLP", "Qwen3MLP", "LlamaMLP", "MistralMLP", "Qwen3_5MLP", "MuseGlimmerTextMLP")
# A Gated DeltaNet's input projections run as one group over their shared input, as q/k/v do
# (in_proj_a, the fourth, alone): one cast of the input, one product of the stacked A's, one
# input gradient for the three. Named in the order the layer calls them.
GDN_INPUTS = {"Qwen3_5GatedDeltaNet": ("in_proj_qkv", "in_proj_z", "in_proj_b")}
# Qwen3.5 decoder layers whose two residual adds the token mixer's output linear and the fused
# MLP's down linear make in their epilogues (``_zc_layer_forward``): the same fp32 sums, two
# passes over the hidden states fewer
RESIDUAL_EPILOGUE_LAYERS = ("Qwen3_5DecoderLayer",)
# Muse Glimmer's decoder layers: transformers' forward over the fused pieces and three kernels of
# its own (poros.core.fused.glimmer: q/k norm with the rotary, the output gate, the post norms with
# their residual adds)
GLIMMER_LAYERS = ("MuseGlimmerTextDecoderLayer",)
RESIDUAL_MLP_LAYERS = ("Qwen2DecoderLayer", "Qwen3DecoderLayer", "LlamaDecoderLayer",
                       "MistralDecoderLayer", "Qwen3_5DecoderLayer")

# Qwen3.5's RMSNorms: zero-centred (the normalized fp32 row times 1 + weight) through the fused
# RMSNorm (``lora.RMSNorm`` with the weight 1 + w), and the linear attention's gated RMSNorm
# (weight times the normalized row times silu(gate)) through one kernel each way
# (``poros.moe.qwen4.gdn_kernels._RMSNormGatedFn``). fp32 inputs, frozen weights; the row's mean
# is a tree sum, so values differ from transformers' by fp32 rounding.
ZC_RMS_NORMS = ("Qwen3_5RMSNorm", "MuseGlimmerTextCenteredRMSNorm")
# Qwen3.5's full attention: its unmasked causal fp32 calls (every training row's) through
# ``attention.fp32_attention_forward`` (poros.core.fused.attn32: fp32 accuracy on the tensor
# cores) instead of SDPA's math backend or its memory-efficient kernel; values differ from
# theirs by fp32 rounding. A masked call keeps the model's attention.
FP32_ATTENTION = ("Qwen3_5Attention", "MuseGlimmerTextAttention")
GATED_RMS_NORMS = ("Qwen3_5RMSNormGated",)

# Decoder layers run whole by ``_layer_forward`` (transformers' Qwen2 layer + attention code,
# over the fused Functions); their norms must be one of these RMSNorm classes.
FUSED_LAYERS = ("Qwen2DecoderLayer",)
RMS_NORMS = ("Qwen2RMSNorm",)

_ATTR = "_poros_fused"
_REFUSED_ATTR = "_poros_fused_refused"


def available(device: Any = None) -> Optional[str]:
    """None if the fused compute can run here (on ``device``: the current CUDA device by
    default), else why not (in words)."""
    if not torch.cuda.is_available():
        return "no CUDA device"
    from poros.core import card

    why = card.triton_reason(card.capability(device))
    if why is not None:
        return why
    try:
        import triton  # noqa: F401
    except ImportError:
        return "triton is not installed"
    try:
        import bitsandbytes  # noqa: F401
        import peft  # noqa: F401
    except ImportError:
        return "bitsandbytes / peft are not installed"
    return None


def _adapter(mod: nn.Module) -> Optional[str]:
    """The adapter name if ``mod`` is a PEFT LoRA layer over a ``Linear4bit`` that the fused
    linear computes as PEFT's forward does; else None. The static part (types) is decided once per
    module, the rest (merged / disabled / active adapter / dtypes) on every call."""
    ok = getattr(mod, "_poros_lin_ok", None)
    if ok is None:
        ok = _static_ok(mod)
        try:
            mod._poros_lin_ok = ok
        except AttributeError:  # pragma: no cover - not a module
            return None
    if not ok or mod.merged or mod.disable_adapters:
        return None
    active = mod.active_adapters
    if len(active) != 1 or active[0] not in mod.lora_A:
        return None
    name = active[0]
    if mod.use_dora.get(name, False) or name in getattr(mod, "lora_variant", {}):
        return None
    A, B = mod.lora_A[name], mod.lora_B[name]
    if not (isinstance(A, nn.Linear) and isinstance(B, nn.Linear)) or A.bias is not None \
            or B.bias is not None:
        return None
    if A.weight.dtype != torch.float32 or B.weight.dtype != torch.float32:
        return None
    if not isinstance(mod.lora_dropout[name], (nn.Dropout, nn.Identity)):
        return None
    if mod.base_layer.compute_dtype not in (torch.bfloat16, torch.float16):
        return None
    return name


def _static_ok(mod: nn.Module) -> bool:
    try:
        import bitsandbytes as bnb
        from peft.tuners.lora import LoraLayer
    except ImportError:
        return False
    return isinstance(mod, LoraLayer) and isinstance(getattr(mod, "base_layer", None),
                                                     bnb.nn.Linear4bit)


def _lin(mod: nn.Module) -> Any:
    from poros.core.fused.lora import Lin

    return Lin(mod, mod.active_adapters[0])


def _params(lins: List[Any]) -> List[torch.Tensor]:
    return [p for lin in lins for p in (lin.A, lin.B)]


def _usable(x: torch.Tensor) -> bool:
    return (x.is_cuda and x.dtype == torch.float32 and x.numel() > 0
            and not torch.is_autocast_enabled())


def _linear_forward(self: nn.Module, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
    """A LoRA layer's forward through ``LoraLinears`` (PEFT's own forward when not applicable)."""
    group = getattr(self, "_poros_qkv", None)
    if group is not None:
        out = group.take(self, x)
        if out is not None:
            return out
    if args or kwargs or not _usable(x) or _adapter(self) is None:
        return self._poros_peft_forward(x, *args, **kwargs)  # a residual left: the layer adds it
    from poros.core.fused.lora import LoraLinears

    lin = _lin(self)
    res = vars(self).pop(_RES, None)  # the layer's residual (_zc_layer_forward), added here
    return LoraLinears.apply(x, res, [lin], -1, None, lin.A, lin.B)[0]


_RES = "_poros_res"


def _plus_residual(mod: nn.Module, res: torch.Tensor, out: Any) -> Any:
    """``res + out`` where ``mod``'s fused forward did not add ``res`` itself (its own forward
    ran): transformers' residual add, as the layer makes it."""
    if vars(mod).pop(_RES, None) is None:
        return out
    return res + out


def _zc_layer_forward(self: nn.Module, hidden_states: torch.Tensor,
                      position_embeddings: Any = None, attention_mask: Any = None,
                      position_ids: Any = None, past_key_values: Any = None,
                      **kwargs: Any) -> torch.Tensor:
    """transformers' Qwen3.5 decoder layer forward, its two residual adds made by the token
    mixer's output linear and the MLP's down linear in their epilogues (``LoraLinears`` and
    ``SwiGLUMLP`` with ``res``): the same fp32 sums (res + out), without two passes over the
    hidden states. Where either runs its own forward, the layer adds as before."""
    linear = getattr(self, "block_type", None) == "linear_attention"
    mixer = getattr(self, "linear_attn" if linear else "self_attn", None)
    out = getattr(mixer, "out_proj" if linear else "o_proj", None)
    if (past_key_values is not None or out is None or not _usable(hidden_states)
            or getattr(self, "block_type", None) not in ("linear_attention", "full_attention")):
        return self._poros_orig_forward(
            hidden_states, position_embeddings=position_embeddings,
            attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=past_key_values, **kwargs)
    residual = hidden_states
    h = self.input_layernorm(hidden_states)
    vars(out)[_RES] = residual
    try:
        if linear:
            h = mixer(hidden_states=h, cache_params=past_key_values,
                      attention_mask=attention_mask, **kwargs)
        else:
            h, _ = mixer(hidden_states=h, attention_mask=attention_mask,
                         position_ids=position_ids, past_key_values=past_key_values,
                         position_embeddings=position_embeddings, **kwargs)
    except BaseException:
        vars(out).pop(_RES, None)
        raise
    h = _plus_residual(out, residual, h)
    vars(self.mlp)[_RES] = residual = h
    try:
        h = self.mlp(self.post_attention_layernorm(h))
    except BaseException:
        vars(self.mlp).pop(_RES, None)
        raise
    return _plus_residual(self.mlp, residual, h)


class _QKV:
    """q/k/v of one attention: q's call computes all three over its input, k's and v's calls on
    the same tensor take theirs. The dropouts draw in q, k, v order at q's call, as PEFT's three
    calls would draw them (nothing else draws between them in these attention classes)."""

    def __init__(self, q: nn.Module, k: nn.Module, v: nn.Module) -> None:
        self.mods = (q, k, v)
        self.x: Optional[torch.Tensor] = None
        self.out: Dict[int, torch.Tensor] = {}

    def take(self, mod: nn.Module, x: torch.Tensor) -> Optional[torch.Tensor]:
        q, k, v = self.mods
        if mod is q:
            self.x, self.out = None, {}
            if not _usable(x) or any(_adapter(m) is None for m in self.mods):
                return None
            from poros.core.fused.lora import LoraLinears

            lins = [_lin(m) for m in self.mods]
            outs = LoraLinears.apply(x, None, lins, -1, None, *_params(lins))
            self.x = x
            self.out = {id(k): outs[1], id(v): outs[2]}
            return outs[0]
        if self.x is not None and x is self.x and id(mod) in self.out:
            out = self.out.pop(id(mod))
            if not self.out:
                self.x = None
            return out
        return None


def _attn32_forward(self: nn.Module, hidden_states: torch.Tensor, position_embeddings: Any = None,
                    attention_mask: Any = None, past_key_values: Any = None,
                    **kwargs: Any) -> Any:
    from poros.core.fused import attention as fa

    cfg = self.config
    was = getattr(cfg, "_attn_implementation", None)
    if (attention_mask is not None or past_key_values is not None or not _usable(hidden_states)
            or was not in ("sdpa", fa.LONG_NAME)):
        return self._poros_orig_forward(hidden_states, position_embeddings=position_embeddings,
                                        attention_mask=attention_mask,
                                        past_key_values=past_key_values, **kwargs)
    fa.register_fp32()
    cfg._attn_implementation = fa.FP32_NAME  # this call's attention function, then back
    try:
        return self._poros_orig_forward(hidden_states, position_embeddings=position_embeddings,
                                        attention_mask=None, past_key_values=None, **kwargs)
    finally:
        cfg._attn_implementation = was


def attn32_installed(model: nn.Module) -> bool:
    """Whether ``install`` routed a full attention's causal unmasked calls through
    ``poros.core.fused.attn32`` (``_attn32_forward``): the run's record says so."""
    modules = getattr(model, "modules", None)
    return callable(modules) and any(
        getattr(vars(m).get("forward"), "__func__", None) is _attn32_forward for m in modules())


def _mlp_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    mods = (self.gate_proj, self.up_proj, self.down_proj)
    if not _usable(x) or any(_adapter(m) is None for m in mods):
        return self._poros_orig_forward(x)  # a residual left: the layer adds it
    from poros.core.fused.lora import SwiGLUMLP

    gate, up, down = (_lin(m) for m in mods)
    if not (gate.r == up.r == down.r):
        return self._poros_orig_forward(x)
    skip = bool(getattr(self, "_poros_output_unused", False))
    res = vars(self).pop(_RES, None)  # the layer's residual (_zc_layer_forward), added here
    from poros.core.fused import down_keep

    kept = down_keep.slot(self, x)
    out = SwiGLUMLP.apply(x, res, gate, up, down, skip, kept, gate.A, gate.B, up.A, up.B, down.A,
                          down.B)
    down_keep.done(self, kept)
    return out


def _frozen_f32(w: Any, x: torch.Tensor) -> bool:
    return (isinstance(w, torch.Tensor) and w.dtype == torch.float32 and not w.requires_grad
            and w.device == x.device)


def _zc_norm_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    w = self.weight
    if not (_usable(x) and _frozen_f32(w, x) and isinstance(getattr(self, "eps", None), float)):
        return self._poros_orig_forward(x)
    from poros.core.fused.lora import RMSNorm

    return RMSNorm.apply(x, w, self.eps, True)  # the weight 1 + w, formed in its kernels


def _gated_norm_forward(self: nn.Module, hidden_states: torch.Tensor,
                        gate: torch.Tensor) -> torch.Tensor:
    w = self.weight
    D = hidden_states.shape[-1]
    if not (_usable(hidden_states) and _frozen_f32(w, hidden_states)
            and gate.dtype == torch.float32 and gate.shape == hidden_states.shape
            and getattr(self, "activation", None) == "silu" and D & (D - 1) == 0
            and isinstance(getattr(self, "variance_epsilon", None), float)):
        return self._poros_orig_forward(hidden_states, gate)
    from poros.moe.qwen4.gdn_kernels import _RMSNormGatedFn

    return _RMSNormGatedFn.apply(hidden_states, gate, w, self.variance_epsilon, False)


def _silu(mod: nn.Module) -> bool:
    """Whether an MLP's activation is SiLU (poros.core.activation.is_silu, which the fused MoE
    experts check too)."""
    from poros.core.activation import is_silu

    return is_silu(getattr(mod, "act_fn", None))


def _norm_ok(norm: nn.Module) -> bool:
    w = getattr(norm, "weight", None)
    return (type(norm).__name__ in RMS_NORMS and isinstance(w, torch.Tensor)
            and w.dtype == torch.float32 and not w.requires_grad
            and isinstance(getattr(norm, "variance_epsilon", None), float))


def _rope(pe: Tuple[torch.Tensor, torch.Tensor], x: torch.Tensor, head_dim: int) -> Any:
    """The rotary embedding as the q/k epilogue applies it (transformers' apply_rotary_pos_emb
    with cos/sin [B or 1, S, head_dim] fp32), or None (then transformers' own function runs)."""
    cos, sin = pe
    B, S = x.shape[0], x.shape[1]
    if (cos.dtype != torch.float32 or sin.dtype != torch.float32 or cos.dim() != 3
            or cos.shape != sin.shape or cos.shape[1] != S or cos.shape[2] != head_dim
            or cos.shape[0] not in (1, B) or rope_kernel_head_dim(head_dim) is None):
        return None
    from poros.core.fused.lora import Rope

    return Rope(cos, sin, 2)


def _causal_kernel(attn: nn.Module, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                   mask: Any, dropout: float, kwargs: Dict[str, Any]) -> bool:
    """Whether this attention call is transformers' SDPA attention with no mask -- causal over
    the whole sequence -- which ``poros.core.fused.attention`` computes; else the model's own."""
    from poros.core.fused import attention

    # LONG_NAME: SDPA, its calls with a mask through the memory-efficient kernel (long rows);
    # a call with none is this layer's as with plain SDPA
    if getattr(attn.config, "_attn_implementation", None) not in ("sdpa", attention.LONG_NAME) \
            or kwargs:
        return False
    if not getattr(attn, "is_causal", False) or q.shape[2] < 2:
        return False

    return attention.usable(q, k, v, mask, dropout)


def _layer_forward(self: nn.Module, hidden_states: torch.Tensor,
                   attention_mask: Optional[torch.Tensor] = None,
                   position_ids: Optional[torch.Tensor] = None, past_key_values: Any = None,
                   use_cache: Optional[bool] = False,
                   position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                   **kwargs: Any) -> torch.Tensor:
    """A Qwen2 decoder layer (transformers' ``Qwen2DecoderLayer`` + ``Qwen2Attention`` forward)
    over the fused Functions: norm, q/k/v, the model's own rotary and attention function, o with
    the residual add, norm, SwiGLU with the residual add. Falls back to the layer's own forward
    whenever any piece is not the fused case."""
    attn, mlp = self.self_attn, self.mlp
    ln1, ln2 = self.input_layernorm, self.post_attention_layernorm
    mods = (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj, mlp.gate_proj, mlp.up_proj,
            mlp.down_proj)
    if (past_key_values is not None or use_cache or position_embeddings is None
            or not _usable(hidden_states) or getattr(attn, "sliding_window", None) is not None
            or not (_norm_ok(ln1) and _norm_ok(ln2)) or not _silu(mlp)
            or any(_adapter(m) is None for m in mods)):
        return self._poros_orig_forward(
            hidden_states, attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=past_key_values, use_cache=use_cache,
            position_embeddings=position_embeddings, **kwargs)
    from poros.core.fused.lora import LoraLinears, RMSNorm, SwiGLUMLP

    lq, lk, lv, lo, lg, lu, ld = (_lin(m) for m in mods)
    if not (lg.r == lu.r == ld.r):
        return self._poros_orig_forward(
            hidden_states, attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=past_key_values, use_cache=use_cache,
            position_embeddings=position_embeddings, **kwargs)
    hf = sys.modules[type(attn).__module__]
    lead = hidden_states.shape[:-1]
    shape = (*lead, -1, attn.head_dim)
    n1 = RMSNorm.apply(hidden_states, ln1.weight, ln1.variance_epsilon)
    rope = _rope(position_embeddings, hidden_states, attn.head_dim)
    q, k, v = LoraLinears.apply(n1, None, [lq, lk, lv], -1, rope, *_params([lq, lk, lv]))
    q, k, v = (t.view(shape).transpose(1, 2) for t in (q, k, v))
    if rope is None:
        cos, sin = position_embeddings
        q, k = hf.apply_rotary_pos_emb(q, k, cos, sin)
    dropout = 0.0 if not attn.training else attn.attention_dropout
    if _causal_kernel(attn, q, k, v, attention_mask, dropout, kwargs):
        from poros.core.fused import attention as fa

        if fa._BF16 and fa.flash_usable(q):
            o = fa.sdpa_bf16(q, k, v, float(attn.scaling))
        else:
            o = fa.sdpa_efficient(q, k, v, float(attn.scaling))
    else:
        attention = hf.ALL_ATTENTION_FUNCTIONS.get_interface(
            attn.config._attn_implementation, hf.eager_attention_forward)
        o, _ = attention(attn, q, k, v, attention_mask, dropout=dropout, scaling=attn.scaling,
                         sliding_window=None, **kwargs)
    o = o.reshape(*lead, -1).contiguous()
    h1 = LoraLinears.apply(o, hidden_states, [lo], -1, None, lo.A, lo.B)[0]
    n2 = RMSNorm.apply(h1, ln2.weight, ln2.variance_epsilon)
    skip = bool(getattr(mlp, "_poros_output_unused", False))
    return SwiGLUMLP.apply(n2, h1, lg, lu, ld, skip, None, *_params([lg, lu, ld]))


def install(model: nn.Module) -> Dict[str, int]:
    """Route ``model``'s eligible LoRA linears, q/k/v groups and SwiGLU MLPs through the fused
    Functions. Idempotent. Returns counts of what was routed."""
    counts = {"layers": 0, "linears": 0, "qkv_groups": 0, "swiglu_mlps": 0}
    if getattr(model, _ATTR, None) is not None:
        return dict(model._poros_fused)
    refused: List[str] = _keep_unfit_ranks(model)
    for mod in model.modules():
        name = type(mod).__name__
        if name in FUSED_LAYERS and "_poros_orig_forward" not in vars(mod) and not any(
                getattr(m, "_poros_lin_ok", None) is False for m in mod.modules()):
            why = _layer_refusal(mod)
            if why is None:
                mod._poros_orig_forward = mod.forward
                mod.forward = types.MethodType(_layer_forward, mod)
                counts["layers"] += 1
            elif why not in refused:
                refused.append(why)
        if name in RESIDUAL_EPILOGUE_LAYERS and "_poros_orig_forward" not in vars(mod):
            mod._poros_orig_forward = mod.forward
            mod.forward = types.MethodType(_zc_layer_forward, mod)
        if name in GLIMMER_LAYERS and torch.cuda.is_available() \
                and "_poros_orig_forward" not in vars(mod):
            from poros.core.fused.glimmer import glimmer_layer_forward

            mod._poros_orig_forward = mod.forward
            mod.forward = types.MethodType(glimmer_layer_forward, mod)
            mod.mlp._poros_keep_down = True  # its post-FFN norm reads the MLP's output
        if (name in ZC_RMS_NORMS or name in GATED_RMS_NORMS) \
                and "_poros_orig_forward" not in vars(mod):
            mod._poros_orig_forward = mod.forward
            mod.forward = types.MethodType(
                _zc_norm_forward if name in ZC_RMS_NORMS else _gated_norm_forward, mod)
        if name in FP32_ATTENTION and torch.cuda.is_available() \
                and "_poros_orig_forward" not in vars(mod):
            mod._poros_orig_forward = mod.forward
            mod.forward = types.MethodType(_attn32_forward, mod)
        if name in SWIGLU_MLP and _silu(mod) and all(
                _adapter(getattr(mod, p, None)) is not None
                for p in ("gate_proj", "up_proj", "down_proj")):
            mod._poros_orig_forward = mod.forward
            mod.forward = types.MethodType(_mlp_forward, mod)
            counts["swiglu_mlps"] += 1
        elif name in QKV_ATTENTION and all(_adapter(getattr(mod, p, None)) is not None
                                           for p in ("q_proj", "k_proj", "v_proj")):
            group = _QKV(mod.q_proj, mod.k_proj, mod.v_proj)
            for m in group.mods:
                m._poros_qkv = group
            counts["qkv_groups"] += 1
        elif name in GDN_INPUTS and all(_adapter(getattr(mod, p, None)) is not None
                                        for p in GDN_INPUTS[name]):
            group = _QKV(*(getattr(mod, p) for p in GDN_INPUTS[name]))
            for m in group.mods:
                m._poros_qkv = group
    for mod in model.modules():
        if _static_ok(mod) and getattr(mod, "_poros_lin_ok", True) \
                and "_poros_peft_forward" not in vars(mod):
            mod._poros_peft_forward = mod.forward
            mod.forward = types.MethodType(_linear_forward, mod)
            counts["linears"] += 1
    pin_gemms(model, os.environ.get("POROS_PACK_MICRO_BATCHES", "0").strip() == "1")
    setattr(model, _ATTR, counts)
    setattr(model, _REFUSED_ATTR, refused)
    for why in refused:
        logger.warning("fused compute: %s; those layers run their own forward", why)
    logger.info("fused compute installed: %s", counts)
    return dict(counts)


def glimmer_layers(model: nn.Module) -> List[nn.Module]:
    """``model``'s Muse Glimmer decoder layers that run fused, in order."""
    return [m for m in model.modules()
            if type(m).__name__ in GLIMMER_LAYERS and "_poros_orig_forward" in vars(m)]


def glimmer_ranks(layer: nn.Module) -> Optional[Tuple[int, ...]]:
    """The LoRA ranks of a Muse Glimmer layer's eight linears where all are LoRA'd NF4 ones in bf16
    and the MLP's pad to one rank, as its own two passes (``two_passes``) take them; else None."""
    from poros.core.fused_tiles import pad

    attn, mlp = layer.self_attn, layer.mlp
    linears = (attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj, attn.o_proj,
               mlp.gate_proj, mlp.up_proj, mlp.down_proj)
    if not all(_static_ok(m) and _adapter(m) is not None
               and m.base_layer.compute_dtype == torch.bfloat16 for m in linears):
        return None
    ranks = tuple(int(m.lora_A[_adapter(m)].weight.shape[0]) for m in linears)
    return ranks if len({pad(r) for r in ranks[5:]}) == 1 else None


def two_passes(layers: List[nn.Module], on: bool) -> None:
    """``on``: Muse Glimmer's ``layers`` run block-major's two passes as ``glimmer_layer`` writes
    them out, both from layer graphs in short rows, and keep values between them (``frozen_keep``).
    Else, as installed: the fused pieces under autograd, the down linear's output alone kept
    (``down_keep``). The same bits either way; ``RunCompute.two_passes`` decides, before a pass
    runs."""
    from poros.core.fused import frozen_keep

    for layer in layers:
        layer._poros_two_passes, layer.mlp._poros_keep_down = on, not on
        for found in ("_poros_lg_kind", "_poros_lg_owners"):  # the layer graphs', of the other way
            layer.__dict__.pop(found, None)
    frozen_keep.mark(layers, on)


def pin_gemms(model: nn.Module, on: bool) -> bool:
    """``on`` (a run's ``POROS_PACK_MICRO_BATCHES=1``, or its checkpoint's): a Muse Glimmer's
    frozen GEMMs through ``fixed_gemm`` (a row's bits the same at any row count, so its
    micro-batches may run as one, every path alike: ``block_major._pack``): all its LoRA'd NF4
    linears or, where any shape has no such algorithm, none (and nothing packs). Returns whether
    they are. Off by default: torch's cuBLAS is faster where nothing packs (1 x 4 at 1,024 tokens,
    RTX 4090: 2.673 s an update against 2.735)."""
    layers = glimmer_layers(model)
    if not layers:
        return False
    import bitsandbytes as bnb

    from poros.core.fused import fixed_gemm

    bases = [m.base_layer for layer in layers for m in layer.modules() if _static_ok(m)]
    nf4 = [m for layer in layers for m in layer.modules() if isinstance(m, bnb.nn.Linear4bit)]
    on = (on and len(bases) == len(nf4) > 0  # every frozen linear adapted, or none pinned
          and all(b.compute_dtype == torch.bfloat16 and b.bias is None for b in bases)
          and fixed_gemm.ready((b.in_features, b.out_features) for b in bases))
    for m in (*bases, *layers):
        m._poros_fixed = on
    return on


def fixed_gemms(module: nn.Module) -> bool:
    """Whether ``module``'s frozen GEMMs run through ``fixed_gemm`` (``pin_gemms``)."""
    return any(m.__dict__.get("_poros_fixed") for m in module.modules())


def _keep_unfit_ranks(model: nn.Module) -> List[str]:
    """The LoRA layers whose rank the fused kernels cannot run on this GPU (their tiles exceed
    its shared memory: ``poros.core.fused.fit``) are marked to keep PEFT's forward; returns why,
    once per rank. Decided before training, so every pass of every path computes them alike."""
    if not torch.cuda.is_available():
        return []
    head_dim = next((int(m.self_attn.head_dim) for m in model.modules()
                     if type(m).__name__ in FUSED_LAYERS
                     and isinstance(getattr(getattr(m, "self_attn", None), "head_dim", None), int)),
                    None)
    head_dim = rope_kernel_head_dim(head_dim)  # None: transformers' rotary function (_rope)
    from poros.core.fused import fit

    why: List[str] = []
    for mod in model.modules():
        if not _static_ok(mod) or "_poros_peft_forward" in vars(mod):
            continue
        dtype = mod.base_layer.compute_dtype
        for A in mod.lora_A.values():
            r = int(A.weight.shape[0])
            unfit = fit.reason(pad(r), dtype, head_dim)
            if unfit is not None:
                mod._poros_lin_ok = False
                if unfit not in why:
                    why.append(unfit)
    return why


def _layer_refusal(layer: nn.Module) -> Optional[str]:
    """Why a decoder layer cannot take the fused layer forward, or None. The fused layer computes
    a SwiGLU MLP (silu(gate) * up): any other activation keeps the layer's own forward."""
    mlp = getattr(layer, "mlp", None)
    if mlp is None or not _silu(mlp):
        act = getattr(getattr(mlp, "config", None), "hidden_act", None)
        if act in (None, "silu", "swish"):  # config.json's name is not what runs: the callable's
            fn = getattr(mlp, "act_fn", None)
            act = getattr(fn, "__name__", None) or type(fn).__name__
        return f"{type(layer).__name__}: MLP activation {act!r} is not SiLU"
    return None


def refusals(model: nn.Module) -> List[str]:
    """Why ``install`` left decoder layers on their own forward (empty when none were)."""
    return list(getattr(model, _REFUSED_ATTR, []) or [])


def uninstall(model: nn.Module) -> None:
    """Restore every forward ``install`` replaced (and a dense Qwen3.5's layer graphs)."""
    from poros.core.fused import layer_graphs

    if any(layer_graphs._ORIG in vars(m) for m in model.modules()):
        layer_graphs.uninstall(model)
        layer_graphs.clear()
    for mod in model.modules():
        for attr in ("_poros_orig_forward", "_poros_peft_forward"):
            if attr in vars(mod):
                del mod.forward
                delattr(mod, attr)
        if "_poros_qkv" in vars(mod):
            del mod._poros_qkv
        for attr in ("_poros_output_unused", _RES):
            if attr in vars(mod):
                delattr(mod, attr)
    for attr in (_ATTR, _REFUSED_ATTR):
        if attr in vars(model):
            delattr(model, attr)


def installed(model: nn.Module) -> bool:
    return getattr(model, _ATTR, None) is not None


@contextlib.contextmanager
def output_unused(layers: List[nn.Module]) -> Iterator[None]:
    """For a rematerialization of ``layers`` whose output only roots ``autograd.grad``: the last
    layer's fused MLP skips its frozen down GEMM (its output becomes the residual plus zeros).
    A no-op unless that layer is a residual-after-MLP decoder layer with an installed SwiGLU."""
    mlp = None
    if layers:
        last = layers[-1]
        cand = getattr(last, "mlp", None)
        if (type(last).__name__ in RESIDUAL_MLP_LAYERS and cand is not None
                and "_poros_orig_forward" in vars(cand)):
            mlp = cand
        elif vars(last).get("_poros_two_passes"):
            mlp = last  # its down GEMM runs (the norm after it reads it): one graph for both passes
    if mlp is None:
        yield
        return
    mlp._poros_output_unused = True
    try:
        yield
    finally:
        mlp._poros_output_unused = False

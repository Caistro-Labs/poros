"""Resident LoRA adapters for fused expert projections.

Mirrors the dense path's ``NativeLoraLinear`` conventions
(``poros.train.adapters.NativeLoraLinear``) — kaiming-uniform A / zero B init,
``scaling = alpha / rank``, dropout on the adapter branch, and
``base + delta`` at the projection output — lifted to the fused expert
layout: one ``[num_experts, rank, in]`` A and ``[num_experts, out, rank]``
B per fused projection (``gate_up_proj``, ``down_proj``). Adapters are
resident and trainable; the router is never adapted.
``poros.moe.export`` merges them into a plain checkpoint.

Beside the experts, a run adapts the decoder layers' other linears by default
(``attach_layer_adapters``): attention, linear attention (Gated DeltaNet), Qwen4's
hyper-connection mixes, the shared expert and dense MLP layers. Those are fp32
``NativeLoraLinear`` wrappers around the frozen base linear, as Inkling 2 Mini's attention
adapters are; ``lora_target_modules`` picks among them (``layer_targets``).

The factors are bf16, what the fused expert kernels read. Their AdamW is
``poros.train.expert_adamw.ExpertAdamW``: it keeps each weight's bf16 remainder and its moments
in its state, so a bf16 factor loses no update torch's AdamW in fp32 would make.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch import nn

from poros.moe.arch import EXPERTS_ONLY, LAYER_TARGETS, layer_targets
from poros.train.adapters import NativeLoraLinear

if TYPE_CHECKING:
    from poros.moe.arch import MoeArch

__all__ = [
    "EXPERTS_ONLY",
    "LAYER_TARGETS",
    "ExpertLoraAdapter",
    "LayerLoraLinear",
    "attach_expert_adapters",
    "attach_layer_adapters",
    "layer_adapter_names",
    "layer_targets",
]

class ExpertLoraAdapter(nn.Module):
    """Trainable LoRA for one MoE layer's fused gate_up_proj and down_proj.

    Per selected expert the forward math is exactly NativeLoraLinear's
    ``base_out + update.to(base_out.dtype) * scaling``, with
    ``update = B(A(dropout(x)))``. All parameters are resident and require
    grad.
    """

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        *,
        rank: int,
        alpha: int,
        dropout: float = 0.0,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}")
        self.num_experts = int(num_experts)
        self.rank = int(rank)
        self.alpha = int(alpha)
        self.scaling = float(alpha) / float(rank)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_A_gate_up = nn.Parameter(
            torch.empty(num_experts, rank, hidden_size, dtype=dtype, device=device)
        )
        self.lora_B_gate_up = nn.Parameter(
            torch.zeros(num_experts, 2 * intermediate_size, rank, dtype=dtype, device=device)
        )
        self.lora_A_down = nn.Parameter(
            torch.empty(num_experts, rank, intermediate_size, dtype=dtype, device=device)
        )
        self.lora_B_down = nn.Parameter(
            torch.zeros(num_experts, hidden_size, rank, dtype=dtype, device=device)
        )
        # Per-expert 2-D slices so fan_in matches NativeLoraLinear exactly.
        for e in range(num_experts):
            nn.init.kaiming_uniform_(self.lora_A_gate_up[e], a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.lora_A_down[e], a=math.sqrt(5))

    def factors(self, experts: torch.Tensor) -> list[torch.Tensor]:
        """``[A_gate_up, B_gate_up, A_down, B_down]`` rows for ``experts``, one gather each."""
        fused = (self.lora_A_gate_up, self.lora_B_gate_up, self.lora_A_down, self.lora_B_down)
        return [p[experts] for p in fused]

    def delta(self, x: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """``(x @ Aᵀ @ Bᵀ) * scaling``; leading dims batch experts, as ``torch.matmul`` does."""
        update = self.dropout(x).to(a.dtype) @ a.mT @ b.mT
        return update.to(x.dtype) * self.scaling


def attach_expert_adapters(
    model: nn.Module, *, rank: int, alpha: int, dropout: float = 0.0
) -> int:
    """Attach one ``ExpertLoraAdapter`` to every managed MoE block in ``model``.

    Device follows the managed block's router (the model's compute device).
    Dtype follows the expert store's compute dtype, matching dequantized
    base weights — the same rule NativeLoraLinear uses for a floating base.

    Returns the number of adapters attached; blocks already carrying an
    adapter are left alone.
    """
    from poros.moe.modules import ManagedMoeBlock

    attached = 0
    for module in [*model.modules()]:  # a layer that routes for itself takes it as a new submodule
        if isinstance(module, ManagedMoeBlock) and module.adapter is None:
            # The router's device and dtype, or a whole layer's where the layer routes for itself.
            near = module.gate.weight if module.gate is not None else next(model.parameters())
            module.attach(
                ExpertLoraAdapter(
                    module.num_experts,
                    module.hidden_size,
                    module.intermediate_size,
                    rank=rank,
                    alpha=alpha,
                    dropout=dropout,
                    dtype=getattr(module.store, "compute_dtype", near.dtype),
                    device=near.device,
                )
            )
            attached += 1
    return attached


def layer_adapter_names(
    model: nn.Module, arch: "MoeArch", spec: "str | list[str] | tuple[str, ...] | None"
) -> list[str]:
    """The decoder layers' ``nn.Linear`` modules ``spec`` selects, in model order: a name
    matches a module whose dotted name ends with it (``q_proj``, or
    ``shared_expert.gate_proj``). Never the experts, a router, or anything outside the layers.
    A name in an explicit ``spec`` that matches nothing is a ``PorosConfigError``."""
    targets = layer_targets(spec)
    if not targets:
        return []
    from poros.moe.modules import ManagedMoeBlock

    prefix = arch.layer_path + "."
    routers = {arch.router_module(i) for i in arch.moe_layer_indices}
    # a managed block keeps its router as ``gate``: never a target, whatever its class
    routers |= {f"{n}.gate" for n, m in model.named_modules() if isinstance(m, ManagedMoeBlock)}
    names, hit = [], set()
    for name, module in model.named_modules():
        if (not name.startswith(prefix) or not isinstance(module, nn.Linear)
                or ".experts." in f"{name}."
                or any(name == r or name.startswith(f"{r}.") for r in routers)):
            continue
        matched = [t for t in targets if f".{name}".endswith(f".{t}")]
        if matched:
            names.append(name)
            hit.update(matched)
    missed = [t for t in targets if t not in hit]
    if spec is not None and missed:
        from poros.core.errors import PorosConfigError

        raise PorosConfigError(
            f"lora_target_modules names {', '.join(missed)}, which matches no linear in this "
            "model's decoder layers outside its experts and routers.",
            remediation="Name linears the layers have (e.g. q_proj, o_proj, gate_proj), set "
            "lora_target_modules: experts for the experts alone, or leave it unset.")
    return names


def attach_layer_adapters(
    model: nn.Module,
    arch: "MoeArch",
    spec: "str | list[str] | tuple[str, ...] | None",
    *,
    rank: int,
    alpha: int,
    dropout: float = 0.0,
    seed: int,
) -> list[str]:
    """Wrap the linears ``spec`` selects (``layer_adapter_names``) in ``LayerLoraLinear``: the
    base frozen, fp32 adapters (``NativeLoraLinear``'s), initialised from ``seed + 1`` (the
    experts' adapters take ``seed``) without moving the caller's random stream, as Inkling 2
    Mini's attention adapters are. Returns the wrapped names."""
    names = layer_adapter_names(model, arch, spec)
    with torch.random.fork_rng():
        torch.manual_seed(seed + 1)
        for name in names:
            parent_name, _, child = name.rpartition(".")
            parent = model.get_submodule(parent_name)
            setattr(parent, child, LayerLoraLinear(getattr(parent, child), rank, alpha, dropout))
    share_inputs(model)
    return names


#: Sibling linears a decoder layer calls on one input, one after the other (q, k and v; a Gated
#: DeltaNet's input projections; a hyper-connection's mix and inject; an MLP's gate and up): the
#: first one called computes every sibling's output in one autograd node (``_SharedInput``).
SHARED_INPUT = (("q_proj", "k_proj", "v_proj"), ("q_a_proj", "kv_a_proj_with_mqa"),
                ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"),
                ("input_mix_weight_down", "block_inject_weight"), ("gate_proj", "up_proj"))


def share_inputs(model: nn.Module) -> int:
    """Group each set of ``SHARED_INPUT`` siblings that are ``LayerLoraLinear`` on a plain
    bias-free linear with no dropout (each would draw its own mask) into a ``_SharedInput``.
    Returns the groups made."""
    made = 0
    for parent in model.modules():
        for siblings in SHARED_INPUT:
            members = [m for m in (getattr(parent, n, None) for n in siblings)
                       if isinstance(m, LayerLoraLinear) and m._fused
                       and m.base_layer.bias is None]
            if len(members) > 1 and len({(m.in_features, m.rank, m.scaling)
                                         for m in members}) == 1:
                group = _SharedInput(members)
                for m in members:
                    m._shared = group
                made += 1
    return made


class _LoraAdd(torch.autograd.Function):
    """``base + scaling * (x @ a.T) @ b.T`` in the base output's dtype, one autograd node: ``a``
    and ``b`` are the fp32 factors ``A`` and ``B`` cast to that dtype, and the adapter's GEMMs
    run in it (the last as an ``addmm`` into the base output). Its gradients are the same GEMMs
    the other way, returned to ``A`` and ``B`` in fp32."""

    @staticmethod
    def forward(ctx, base, x, A, B, a, b, scaling):  # noqa: N803 (the factors' own names)
        x2 = x.reshape(-1, x.shape[-1])
        u = torch.mm(x2, a.t())
        out = torch.addmm(base.reshape(-1, base.shape[-1]), u, b.t(), alpha=scaling)
        ctx.save_for_backward(x2, u, a, b)
        ctx.scaling, ctx.shape, ctx.dtypes = scaling, x.shape, (A.dtype, B.dtype)
        return out.view(base.shape)

    @staticmethod
    def backward(ctx, g):
        x2, u, a, b = ctx.saved_tensors
        s = ctx.scaling
        g2 = g.reshape(-1, g.shape[-1])
        gu = torch.mm(g2, b)
        if s != 1.0:
            gu.mul_(s)
        dB = _mm_fp32(g2.t(), u).to(ctx.dtypes[1])  # noqa: N806  (fp32, as _LoraLinear's)
        if s != 1.0:
            dB.mul_(s)
        dA = _mm_fp32(gu.t(), x2).to(ctx.dtypes[0])  # noqa: N806
        dx = torch.mm(gu, a).view(ctx.shape) if ctx.needs_input_grad[1] else None
        return g, dx, dA, dB, None, None, None


def _mm_fp32(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """``p @ q`` in fp32: on a GPU the GEMM writes fp32 itself (bf16 or fp16 inputs), else cast."""
    if p.is_cuda and p.dtype in (torch.bfloat16, torch.float16):
        return torch.mm(p, q, out_dtype=torch.float32)
    return torch.mm(p, q).float()


def _lora_linear(x, W, bias, a, b, scaling):  # noqa: N803
    """``_LoraLinear``'s forward arithmetic, op for op (a pass without grad runs it directly:
    the same bits, without the autograd node)."""
    x2 = x.reshape(-1, x.shape[-1])
    out = torch.mm(x2, W.t()) if bias is None else torch.addmm(bias, x2, W.t())
    u = torch.mm(x2, a.t())
    out.addmm_(u, b.t(), alpha=scaling)
    return x2, u, out.view(*x.shape[:-1], W.shape[0])


class _LoraLinear(torch.autograd.Function):
    """A plain linear and its adapter in one autograd node, no dropout: ``x @ W.T (+ bias)``,
    then ``scaling * (x @ a.T) @ b.T`` added into it in place, ``a`` and ``b`` the fp32 factors
    cast to the input's dtype. The backward: ``x``'s gradient through ``W`` and the adapter in
    two GEMMs (the second added in place), each factor's gradient one GEMM written in fp32. Six
    GEMMs a forward and backward and no elementwise kernel, against the eight kernels and five
    autograd nodes of a frozen linear beside a separate adapter."""

    @staticmethod
    def forward(ctx, x, W, bias, A, B, a, b, scaling):  # noqa: N803 (the factors' own names)
        x2, u, out = _lora_linear(x, W, bias, a, b, scaling)
        ctx.save_for_backward(x2, W, u, a, b)
        ctx.scaling, ctx.shape = scaling, x.shape
        return out

    @staticmethod
    def backward(ctx, g):
        x2, W, u, a, b = ctx.saved_tensors  # noqa: N806
        s = ctx.scaling
        g2 = g.reshape(-1, g.shape[-1])
        gu = torch.mm(g2, b)
        if s != 1.0:
            gu.mul_(s)
        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.mm(g2, W)
            dx.addmm_(gu, a)
            dx = dx.view(ctx.shape)
        dB = _mm_fp32(g2.t(), u)  # noqa: N806
        if s != 1.0:
            dB.mul_(s)
        dA = _mm_fp32(gu.t(), x2)  # noqa: N806
        return dx, None, None, dA, dB, None, None, None


def _group_linear(x, Ws, a, bs, scaling, rank):  # noqa: N803
    """Every sibling's ``x @ W.T + scaling * (x @ a_i.T) @ b_i.T``: one GEMM for all the
    adapters' first factors (``a`` stacked), then each sibling's base GEMM with its adapter
    added in place. Returns the flat input, the stacked products and the outputs."""
    x2 = x.reshape(-1, x.shape[-1])
    u = torch.mm(x2, a.t())
    outs = []
    for i, (W, b) in enumerate(zip(Ws, bs)):  # noqa: N806
        o = torch.mm(x2, W.t())
        o.addmm_(u[:, i * rank:(i + 1) * rank], b.t(), alpha=scaling)
        outs.append(o.view(*x.shape[:-1], W.shape[0]))
    return x2, u, outs


class _GroupLinear(torch.autograd.Function):
    """Sibling linears on one input and their adapters, one autograd node (``_group_linear``).
    Inputs: ``x``, the stacked cast ``a``, the block-diagonal cast ``B`` of every sibling (for
    the input's gradient), then per sibling its frozen ``W``, its fp32 ``A`` and ``B`` and its
    cast ``b``. The backward: every adapter's input gradient in one GEMM, ``x``'s gradient
    through every ``W`` and the stacked ``a`` added in place, each ``B``'s gradient one GEMM
    and every ``A``'s together in one, written in fp32."""

    @staticmethod
    def forward(ctx, x, a, bd, scaling, rank, n, *per):
        Ws, As, Bs, bs = (per[i * n:(i + 1) * n] for i in range(4))  # noqa: N806
        x2, u, outs = _group_linear(x, Ws, a, bs, scaling, rank)
        ctx.save_for_backward(x2, u, a, bd, *Ws)
        ctx.meta = (scaling, rank, n, x.shape, [W.shape[0] for W in Ws])
        return tuple(outs)

    @staticmethod
    def backward(ctx, *grads):
        x2, u, a, bd, *Ws = ctx.saved_tensors  # noqa: N806
        s, r, n, shape, widths = ctx.meta
        g2 = [g.reshape(-1, w) if g is not None else x2.new_zeros(x2.shape[0], w)
              for g, w in zip(grads, widths)]
        gu = torch.mm(torch.cat(g2, dim=1), bd)
        if s != 1.0:
            gu.mul_(s)
        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.mm(g2[0], Ws[0])
            for gi, W in zip(g2[1:], Ws[1:]):  # noqa: N806
                dx.addmm_(gi, W)
            dx.addmm_(gu, a)
            dx = dx.view(shape)
        dBs = []  # noqa: N806
        for i, gi in enumerate(g2):
            dB = _mm_fp32(gi.t(), u[:, i * r:(i + 1) * r])  # noqa: N806
            dBs.append(dB.mul_(s) if s != 1.0 else dB)
        dAs = _mm_fp32(gu.t(), x2).split(r, dim=0)  # noqa: N806
        return (dx, None, None, None, None, None, *[None] * n, *dAs, *dBs, *[None] * n)


class _SharedInput:
    """Sibling ``LayerLoraLinear`` called on one input (``SHARED_INPUT``): the first one called
    computes every sibling's output (``_GroupLinear``), and each sibling then takes its own.
    Those outputs serve that very input tensor, once per sibling, in the grad mode they were
    made in; anything else (a sibling called twice, another input) computes them again, so no
    output ever comes from another call's input."""

    def __init__(self, members: list) -> None:
        self.members = members
        self.index = {id(m): i for i, m in enumerate(members)}
        self.rank, self.scaling = members[0].rank, members[0].scaling
        self._casts: tuple = ((), None, None)
        self._pending: tuple | None = None

    def _factors(self, dtype: torch.dtype) -> tuple:
        """The stacked ``a`` and the block-diagonal ``B`` in ``dtype``, made again only when a
        factor changed (an optimizer step, a load)."""
        key = tuple((m.lora_A._version, m.lora_B._version, m.lora_A.data_ptr(),
                     m.lora_B.data_ptr()) for m in self.members) + (dtype,)
        if self._casts[0] != key:
            a = torch.cat([m.lora_A.detach() for m in self.members]).to(dtype)
            r = self.rank
            widths = [m.out_features for m in self.members]
            bd = a.new_zeros(sum(widths), r * len(self.members))
            row = 0
            for i, (m, w) in enumerate(zip(self.members, widths)):
                bd[row:row + w, i * r:(i + 1) * r] = m.lora_B.detach().to(dtype)
                row += w
            self._casts = (key, a, bd)
        return self._casts[1], self._casts[2]

    def output(self, member: "LayerLoraLinear", x: torch.Tensor) -> torch.Tensor:
        grad = torch.is_grad_enabled()
        p = self._pending
        if p is None or p[0] is not x or id(member) in p[2] or p[3] != grad:
            ms = self.members
            a, bd = self._factors(x.dtype)
            bs = [m._factors(x.dtype)[1] for m in ms]
            Ws = [m.base_layer.weight for m in ms]  # noqa: N806
            if grad:
                outs = _GroupLinear.apply(x, a, bd, self.scaling, self.rank, len(ms), *Ws,
                                          *[m.lora_A for m in ms], *[m.lora_B for m in ms], *bs)
            else:  # a block-major forward: the same arithmetic, no node
                outs = _group_linear(x, Ws, a, bs, self.scaling, self.rank)[2]
            p = self._pending = (x, outs, set(), grad)
        p[2].add(id(member))
        out = p[1][self.index[id(member)]]
        if len(p[2]) == len(self.members):
            self._pending = None
        return out


class LayerLoraLinear(NativeLoraLinear):
    """A MoE run's adapter on a non-expert linear: ``NativeLoraLinear``'s parameters, names and
    init (fp32 ``lora_A`` kaiming-uniform, ``lora_B`` zeros, ``base_layer`` frozen; it saves,
    loads, merges and exports as that one does), its forward one autograd node: ``_LoraLinear``
    (the base GEMM and the adapter's together; with dropout, or a base that is not a plain
    ``nn.Linear``, ``_LoraAdd`` after the base's own call), the adapter computed in the base's
    dtype from the fp32 factors (cast once per update, not per call). A MoE model has hundreds
    of these linears, and an fp32 adapter path's many small kernels per call set the step's
    time (Qwen4-35B-A3B on an RTX 4090: 8.0 s an update against 5.1 s for the experts alone)."""

    def __init__(self, base_layer: nn.Linear, rank: int, alpha: int, dropout: float = 0.0) -> None:
        super().__init__(base_layer, rank, alpha, dropout)
        self._casts: tuple = ((), None, None)
        self._fused = type(base_layer) is nn.Linear and type(self.dropout) is nn.Identity
        self._shared: _SharedInput | None = None  # siblings on one input (share_inputs)

    def _factors(self, dtype: torch.dtype) -> tuple:
        """``lora_A`` and ``lora_B`` in ``dtype``, made again only when either changed (an
        optimizer step, a load)."""
        A, B = self.lora_A, self.lora_B  # noqa: N806
        key = (A._version, B._version, A.data_ptr(), B.data_ptr(), dtype)
        if self._casts[0] != key:
            self._casts = (key, A.detach().to(dtype), B.detach().to(dtype))
        return self._casts[1], self._casts[2]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.base_layer
        if self.merged:
            return base(x)
        if self._shared is not None:
            return self._shared.output(self, x)
        if self._fused:
            a, b = self._factors(x.dtype)
            if not torch.is_grad_enabled():  # a block-major forward: no node to build
                return _lora_linear(x, base.weight, base.bias, a, b, self.scaling)[2]
            return _LoraLinear.apply(x, base.weight, base.bias, self.lora_A, self.lora_B, a, b,
                                     self.scaling)
        result = base(x)
        a, b = self._factors(result.dtype)
        return _LoraAdd.apply(result, self.dropout(x), self.lora_A, self.lora_B, a, b,
                              self.scaling)

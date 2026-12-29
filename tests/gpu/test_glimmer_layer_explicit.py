"""Bitwise parity tests for ``poros.core.fused.glimmer_layer`` against ``_glimmer_body``."""

from __future__ import annotations

import contextlib
import math
from typing import Any, Dict, List, Optional, Tuple

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():  # pragma: no cover - CPU-only hosts
    pytest.skip("needs a CUDA GPU", allow_module_level=True)
bnb = pytest.importorskip("bitsandbytes")
pytest.importorskip("triton")

from peft import LoraConfig  # noqa: E402
from peft.tuners.lora.bnb import Linear4bit as PeftLinear4bit  # noqa: E402
from torch import nn  # noqa: E402

from poros.core.fused import frozen_keep, glimmer, glimmer_layer, lora  # noqa: E402


class _ZeroRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float, device: torch.device) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim, dtype=torch.float32, device=device) * 0.1,
                                   requires_grad=False)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return lora.RMSNorm.apply(x, self.weight, float(self.eps), True)


class _QKNorm(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.with_scale = False


def _make_lora_nf4(
    in_features: int, out_features: int, r: int, device: torch.device,
) -> PeftLinear4bit:
    base = bnb.nn.Linear4bit(
        in_features, out_features, bias=False,
        compute_dtype=torch.bfloat16, compress_statistics=True, quant_type="nf4",
    )
    with torch.no_grad():
        base.weight.data.normal_(0.0, 0.02)
    base = base.to(device)
    mod = PeftLinear4bit(base, "default", LoraConfig(r=r, lora_alpha=r), r=r, lora_alpha=r)
    mod.lora_A["default"].to(device=device, dtype=torch.float32)
    mod.lora_B["default"].to(device=device, dtype=torch.float32)
    with torch.no_grad():
        mod.lora_A["default"].weight.normal_(0.0, 0.05)
        mod.lora_B["default"].weight.normal_(0.0, 0.05)
    mod.lora_A["default"].weight.requires_grad_(True)
    mod.lora_B["default"].weight.requires_grad_(True)
    return mod


def _wire_fused_forwards(layer: nn.Module) -> None:
    """Attach the exact ``LoraLinears`` / ``SwiGLUMLP`` forwards that ``_glimmer_body`` calls."""
    attn, mlp = layer.self_attn, layer.mlp
    cache: List[torch.Tensor] = []

    def q_fwd(h: torch.Tensor) -> torch.Tensor:
        lins = [lora.Lin(m, "default") for m in (attn.q_proj, attn.k_proj, attn.v_proj)]
        params = [p for lin in lins for p in (lin.A, lin.B)]
        q2, k2, v2 = lora.LoraLinears.apply(h, None, lins, -1, None, *params)
        cache[:] = [k2, v2]
        return q2

    def k_fwd(_h: torch.Tensor) -> torch.Tensor:
        return cache[0]

    def v_fwd(_h: torch.Tensor) -> torch.Tensor:
        out = cache[1]
        cache.clear()
        return out

    def single_fwd(mod: nn.Module):
        def _fwd(h: torch.Tensor) -> torch.Tensor:
            lin = lora.Lin(mod, "default")
            return lora.LoraLinears.apply(h, None, [lin], -1, None, lin.A, lin.B)[0]
        return _fwd

    def mlp_fwd(h: torch.Tensor) -> torch.Tensor:
        mg = lora.Lin(mlp.gate_proj, "default")
        mu = lora.Lin(mlp.up_proj, "default")
        md = lora.Lin(mlp.down_proj, "default")
        return lora.SwiGLUMLP.apply(
            h, None, mg, mu, md, False, None, mg.A, mg.B, mu.A, mu.B, md.A, md.B,
        )

    attn.q_proj.forward = q_fwd
    attn.k_proj.forward = k_fwd
    attn.v_proj.forward = v_fwd
    attn.gate_proj.forward = single_fwd(attn.gate_proj)
    attn.o_proj.forward = single_fwd(attn.o_proj)
    mlp.forward = mlp_fwd


def _build_glimmer_layer(
    H: int = 6656, Hq: int = 32, Hkv: int = 2, head_dim: int = 128, Ni: int = 19968,
    r: int = 16, seed: int = 1234,
) -> nn.Module:
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    dev = torch.device("cuda")
    layer = nn.Module()
    layer.input_layernorm = _ZeroRMSNorm(H, 1e-6, dev)
    layer.post_attention_layernorm = _ZeroRMSNorm(H, 1e-6, dev)
    layer.pre_feedforward_layernorm = _ZeroRMSNorm(H, 1e-6, dev)
    layer.post_feedforward_layernorm = _ZeroRMSNorm(H, 1e-6, dev)

    attn = nn.Module()
    attn.head_dim = head_dim
    attn.qk_scale_factor = 1.0 / math.sqrt(head_dim)
    attn.scaling = 1.0 / math.sqrt(head_dim)
    attn.sliding_window = None
    attn.attention_dropout = 0.0
    attn.qk_norm = _QKNorm(1e-6)
    attn.q_proj = _make_lora_nf4(H, Hq * head_dim, r, dev)
    attn.k_proj = _make_lora_nf4(H, Hkv * head_dim, r, dev)
    attn.v_proj = _make_lora_nf4(H, Hkv * head_dim, r, dev)
    attn.gate_proj = _make_lora_nf4(H, Hq * head_dim, r, dev)
    attn.o_proj = _make_lora_nf4(Hq * head_dim, H, r, dev)
    layer.self_attn = attn

    mlp = nn.Module()
    mlp.gate_proj = _make_lora_nf4(H, Ni, r, dev)
    mlp.up_proj = _make_lora_nf4(H, Ni, r, dev)
    mlp.down_proj = _make_lora_nf4(Ni, H, r, dev)
    layer.mlp = mlp

    _wire_fused_forwards(layer)
    return layer


def _layer_linears(layer: nn.Module) -> Tuple[nn.Module, ...]:
    attn, mlp = layer.self_attn, layer.mlp
    return (attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj, attn.o_proj,
            mlp.gate_proj, mlp.up_proj, mlp.down_proj)


def _set_scale(layer: nn.Module, scale: float) -> None:
    for m in _layer_linears(layer):
        m.scaling["default"] = scale


def _lora_params(layer: nn.Module) -> List[torch.Tensor]:
    out: List[torch.Tensor] = []
    for m in _layer_linears(layer):
        out.append(m.lora_A["default"].weight)
        out.append(m.lora_B["default"].weight)
    return out


class _KeepStore:
    """Minimal eager ``frozen_keep`` store exercising pop-once ``take`` and ``dest``."""

    def __init__(self, specs: Dict[Tuple[int, str], Tuple[int, torch.dtype]],
                 device: torch.device) -> None:
        self.specs = specs
        self.device = device
        self.data: Dict[Tuple[int, str], torch.Tensor] = {}

    def room(self, module: nn.Module, what: str, _key: Any, rows: int) -> Optional[torch.Tensor]:
        spec = self.specs.get((id(module), what))
        if spec is None:
            return None
        width, dtype = spec
        buf = torch.empty((rows, width), dtype=dtype, device=self.device)
        self.data[(id(module), what)] = buf
        return buf

    def pop(self, module: nn.Module, what: str, _key: Any, _replays: bool
            ) -> Optional[torch.Tensor]:
        return self.data.pop((id(module), what), None)


@contextlib.contextmanager
def _keep_scope(store: Optional[_KeepStore], mode: str):
    prev_scope, frozen_keep._SCOPE = (frozen_keep._SCOPE,
                                      None if store is None else (store, 0, mode))
    try:
        yield
    finally:
        frozen_keep._SCOPE = prev_scope


def _keep_specs(layer: nn.Module, mode: str) -> Dict[Tuple[int, str], Tuple[int, torch.dtype]]:
    if mode == "none":
        return {}
    attn = layer.self_attn
    lins = [lora.Lin(m, "default") for m in _layer_linears(layer)]
    q, k, v, ag, o, mg, mu, md = lins
    bf16, f32 = torch.bfloat16, torch.float32
    Hq = q.N // attn.head_dim
    full: Dict[Tuple[int, str], Tuple[int, torch.dtype]] = {
        (id(q.mod), ""): (q.rp + k.rp + v.rp, f32),
        (id(q.base), ""): (q.N, bf16),
        (id(k.base), ""): (k.N, bf16),
        (id(v.base), ""): (v.N, bf16),
        (id(attn), "out"): (q.N, f32),
        (id(attn), "lse"): (Hq, f32),
        (id(ag.mod), ""): (ag.rp, f32),
        (id(ag.base), ""): (ag.N, bf16),
        (id(o.mod), ""): (o.rp, f32),
        (id(o.base), ""): (o.N, bf16),
        (id(mg.mod), ""): (mg.rp + mu.rp, f32),
        (id(mg.base), ""): (mg.N, bf16),
        (id(mu.base), ""): (mu.N, bf16),
        (id(md.mod), ""): (md.rp, f32),
        (id(md.base), ""): (md.N, bf16),
        (id(layer.post_feedforward_layernorm), ""): (1, f32),
    }
    if mode == "all":
        return full
    if mode == "some_a":
        # Mixed kept/unkept inside QKV+gate and MLP, down.base kept without ad, plus attn & pf rstd.
        keys = [
            (id(q.base), ""), (id(ag.base), ""), (id(attn), "out"), (id(attn), "lse"),
            (id(mg.base), ""), (id(md.base), ""), (id(layer.post_feedforward_layernorm), ""),
        ]
        return {k_: full[k_] for k_ in keys}
    if mode == "some_b":
        # the input norm's consumers (no bf16 copy) and o's kept, down's A product alone
        keys = [
            (id(q.mod), ""), (id(q.base), ""), (id(k.base), ""), (id(v.base), ""),
            (id(ag.base), ""), (id(o.base), ""), (id(md.mod), ""),
        ]
        return {k_: full[k_] for k_ in keys}
    raise ValueError(mode)


def _ref_forward_and_remat(
    layer: nn.Module,
    x: torch.Tensor,
    cos: Optional[torch.Tensor],
    sin: Optional[torch.Tensor],
    grad_out: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
    B, S = x.shape[:2]
    attn = layer.self_attn
    Hkv = attn.k_proj.base_layer.out_features // attn.head_dim
    x_req = x.detach().requires_grad_(True)
    with torch.enable_grad():
        y = glimmer._glimmer_body(layer, x_req, cos, sin, B, S, Hkv, None)
        grads = torch.autograd.grad(y, (x_req, *_lora_params(layer)), grad_out)
    return y.detach(), grads[0], list(grads[1:])


def _assert_layer_bitwise(
    layer: nn.Module,
    B: int,
    S: int,
    use_rope: bool,
    scale: float,
    keep_mode: str,
    bc: int = 1,
    seed: int = 0,
) -> None:
    _set_scale(layer, scale)
    dev = torch.device("cuda")
    H = layer.input_layernorm.weight.shape[0]
    D = layer.self_attn.head_dim
    g = torch.Generator(device=dev).manual_seed(seed + 1000 * S + int(scale * 100))
    x = torch.randn((B, S, H), dtype=torch.float32, device=dev, generator=g) * 0.5
    grad_out = torch.randn((B, S, H), dtype=torch.float32, device=dev, generator=g) * 0.5
    if use_rope:
        angles = torch.randn((bc, S, D), dtype=torch.float32, device=dev, generator=g)
        cos, sin = torch.cos(angles), torch.sin(angles)
    else:
        cos = sin = None

    specs = _keep_specs(layer, keep_mode)
    store = _KeepStore(specs, dev) if specs else None
    y_ref, gx_ref, grads_ref = _ref_forward_and_remat(layer, x, cos, sin, grad_out)
    with _keep_scope(store, "keep"):
        y_new = glimmer_layer.forward(layer, x, cos, sin)
    assert torch.equal(y_new, y_ref), "forward output mismatch"
    if store is not None:
        assert set(store.data) == set(specs), "a value was not kept"
    with _keep_scope(store, "use"):
        gx_new, grads_new = glimmer_layer.rematerialize(layer, x, cos, sin, grad_out)
    assert torch.equal(gx_new, gx_ref), "grad_x mismatch"
    assert len(grads_new) == 16 == len(grads_ref)
    for i, (gn, gr) in enumerate(zip(grads_new, grads_ref)):
        assert torch.equal(gn, gr), f"LoRA grad[{i}] mismatch"


@pytest.fixture(scope="module")
def glimmer_30b_layer() -> nn.Module:
    return _build_glimmer_layer(H=6656, Hq=32, Hkv=2, head_dim=128, Ni=19968, r=16, seed=42)


@pytest.mark.parametrize("tokens", [50, 64, 384, 1725, 2048])
@pytest.mark.parametrize("use_rope", [True, False])
@pytest.mark.parametrize("scale", [1.0, 2.0])
@pytest.mark.parametrize("keep_mode", ["none", "some_a", "some_b", "all"])
def test_glimmer_explicit_bitwise(
    glimmer_30b_layer: nn.Module,
    tokens: int,
    use_rope: bool,
    scale: float,
    keep_mode: str,
) -> None:
    _assert_layer_bitwise(glimmer_30b_layer, 1, tokens, use_rope, scale, keep_mode)


def test_glimmer_non_pow2_scale(glimmer_30b_layer: nn.Module) -> None:
    _assert_layer_bitwise(glimmer_30b_layer, 1, 384, True, 1.5, "some_a", seed=7)


@pytest.mark.parametrize("bc", [1, 2])
@pytest.mark.parametrize("keep_mode", ["none", "all"])
def test_glimmer_padded_rank_and_batched(bc: int, keep_mode: str) -> None:
    layer = _build_glimmer_layer(H=512, Hq=4, Hkv=2, head_dim=128, Ni=1024, r=8, seed=99)
    _assert_layer_bitwise(layer, 2, 32, True, 2.0, keep_mode, bc=bc, seed=11)

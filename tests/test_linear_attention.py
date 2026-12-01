"""CPU verification for Stage 1 windowed gated linear attention (rule and module levels)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from poros.core import linear_attention as la  # noqa: E402


def _get_reference_fn():
    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            torch_chunk_gated_delta_rule,
        )

        return torch_chunk_gated_delta_rule
    except Exception:
        return la.reference_chunk_gated_delta_rule


REF_FN = _get_reference_fn()


def _make_inputs(
    B: int,
    T: int,
    H: int,
    Dk: int,
    Dv: int,
    *,
    with_init: bool = False,
    use_l2norm: bool = True,
    seed: int = 0,
):
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn((B, T, H, Dk), generator=gen, dtype=torch.float32)
    k = torch.randn((B, T, H, Dk), generator=gen, dtype=torch.float32)
    if not use_l2norm:
        # Keep ||k|| < 1 so I - beta * k k^T stays contractive without internal normalization.
        k = k / (k.norm(dim=-1, keepdim=True) + 0.5)
        q = q / (q.norm(dim=-1, keepdim=True) + 0.5)
    v = torch.randn((B, T, H, Dv), generator=gen, dtype=torch.float32)
    g = -torch.rand((B, T, H), generator=gen, dtype=torch.float32) * 0.1
    beta = torch.rand((B, T, H), generator=gen, dtype=torch.float32)
    init = (
        torch.randn((B, H, Dk, Dv), generator=gen, dtype=torch.float32) * 0.2
        if with_init
        else None
    )
    return q, k, v, g, beta, init


def _run_fwd_bwd(
    fn,
    inputs,
    r_out: torch.Tensor,
    r_state: torch.Tensor | None,
    *,
    output_final_state: bool = True,
    use_l2norm: bool = True,
    requires_mask: tuple[bool, ...] = (True, True, True, True, True, True),
    extra_kwargs: dict | None = None,
):
    extra_kwargs = extra_kwargs or {}
    ts = [
        (t.clone().detach().requires_grad_(req) if t is not None else None)
        for t, req in zip(inputs, requires_mask)
    ]
    out, fin = fn(
        ts[0],
        ts[1],
        ts[2],
        ts[3],
        ts[4],
        initial_state=ts[5],
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_l2norm,
        **extra_kwargs,
    )
    loss = (out * r_out).sum()
    if output_final_state and r_state is not None:
        assert fin is not None
        loss = loss + (fin * r_state).sum()
    loss.backward()
    grads = [t.grad if t is not None else None for t in ts]
    return out.detach(), (fin.detach() if fin is not None else None), grads


def _run_plain_windowed_ref(
    inputs,
    r_out: torch.Tensor,
    r_state: torch.Tensor | None,
    *,
    window_size: int,
    chunk_size: int = 64,
    use_l2norm: bool = True,
):
    ts = [t.clone().detach().requires_grad_(True) if t is not None else None for t in inputs]
    T = ts[0].shape[1]
    state = ts[5]
    outs = []
    for s, e in la._window_bounds(T, window_size, chunk_size):
        o, state = REF_FN(
            ts[0][:, s:e],
            ts[1][:, s:e],
            ts[2][:, s:e],
            ts[3][:, s:e],
            ts[4][:, s:e],
            chunk_size=chunk_size,
            initial_state=state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=use_l2norm,
        )
        outs.append(o)
    out = torch.cat(outs, dim=1)
    loss = (out * r_out).sum()
    if r_state is not None:
        assert state is not None
        loss = loss + (state * r_state).sum()
    loss.backward()
    return (
        out.detach(),
        state.detach() if state is not None else None,
        [t.grad if t is not None else None for t in ts],
    )


class _GatedRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms * self.weight.float() * F.silu(z.float())).to(x.dtype)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms * self.weight.float()).to(x.dtype)


class _ToyGatedLinearAttention(nn.Module):
    """Minimal module mirroring the full sequence path of gated linear attention."""

    def __init__(
        self,
        hidden_size: int = 32,
        num_k_heads: int = 2,
        num_v_heads: int = 4,
        head_k_dim: int = 8,
        head_v_dim: int = 8,
        conv_kernel_size: int = 4,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_v_heads = num_v_heads
        self.num_k_heads = num_k_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.key_dim = head_k_dim * num_k_heads
        self.value_dim = head_v_dim * num_v_heads
        self.conv_kernel_size = conv_kernel_size
        self.activation = "silu"
        self.conv_dim = self.key_dim * 2 + self.value_dim

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=conv_kernel_size,
            groups=self.conv_dim,
            padding=conv_kernel_size - 1,
        )
        self.dt_bias = nn.Parameter(torch.ones(num_v_heads) * 0.5)
        self.A_log = nn.Parameter(torch.linspace(-1.0, 0.5, num_v_heads))
        self.norm = _GatedRMSNorm(head_v_dim)
        self.out_proj = nn.Linear(self.value_dim, hidden_size, bias=False)
        self.in_proj_qkv = nn.Linear(hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(hidden_size, num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(hidden_size, num_v_heads, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache_params=None,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if attention_mask is not None:
            dtype = hidden_states.dtype
            hidden_states = (hidden_states * attention_mask[:, :, None]).to(dtype)

        B, T, _ = hidden_states.shape
        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(B, T, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        pad = self.conv1d.weight.shape[-1] - 1
        mixed_qkv = F.conv1d(
            mixed_qkv.to(self.conv1d.weight.dtype),
            weight=self.conv1d.weight,
            bias=self.conv1d.bias,
            padding=pad,
            groups=self.conv_dim,
        )[:, :, :T]
        mixed_qkv = F.silu(mixed_qkv).to(hidden_states.dtype).transpose(1, 2)

        query, key, value = torch.split(
            mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1
        )
        query = query.reshape(B, T, -1, self.head_k_dim)
        key = key.reshape(B, T, -1, self.head_k_dim)
        value = value.reshape(B, T, -1, self.head_v_dim)

        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        if self.num_v_heads // self.num_k_heads > 1:
            repeat = self.num_v_heads // self.num_k_heads
            query = query.repeat_interleave(repeat, dim=2)
            key = key.repeat_interleave(repeat, dim=2)

        core_attn_out, _ = REF_FN(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
        )
        core_attn_out = self.norm(
            core_attn_out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim)
        )
        return self.out_proj(core_attn_out.reshape(B, T, -1))


class _ToyLinearLM(nn.Module):
    """Multi-layer causal language model with residual gated linear-attention blocks."""

    def __init__(self, vocab_size: int = 64, hidden_size: int = 32, num_layers: int = 3):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.norms = nn.ModuleList([_RMSNorm(hidden_size) for _ in range(num_layers)])
        self.layers = nn.ModuleList(
            [
                _ToyGatedLinearAttention(
                    hidden_size=hidden_size,
                    num_k_heads=2,
                    num_v_heads=4,
                    head_k_dim=8,
                    head_v_dim=8,
                    conv_kernel_size=4,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = _RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        for norm, layer in zip(self.norms, self.layers):
            x = x + layer(norm(x))
        return self.lm_head(self.final_norm(x))


def test_internal_reference_bitwise_matches_external_reference():
    inputs = _make_inputs(2, 137, 4, 16, 16, with_init=True, seed=3)
    gen = torch.Generator().manual_seed(4)
    r_out = torch.randn((2, 137, 4, 16), generator=gen)
    r_state = torch.randn((2, 4, 16, 16), generator=gen)

    out_a, fin_a, grads_a = _run_fwd_bwd(REF_FN, inputs, r_out, r_state)
    out_b, fin_b, grads_b = _run_fwd_bwd(
        la.reference_chunk_gated_delta_rule, inputs, r_out, r_state
    )
    assert torch.equal(out_a, out_b)
    assert fin_a is not None and fin_b is not None and torch.equal(fin_a, fin_b)
    for ga, gb in zip(grads_a, grads_b):
        assert ga is not None and gb is not None and torch.equal(ga, gb)


@pytest.mark.parametrize("B", [1, 3])
@pytest.mark.parametrize(
    "T,W",
    [
        (45, 64),    # shorter than one chunk
        (256, 128),  # multiple of 64 and of W
        (384, 256),  # multiple of 64, not multiple of W
        (320, 256),  # multiple of 64 with 1-chunk remainder (rebalanced to 192 + 128)
        (275, 128),  # neither multiple of 64 nor of W (2 windows: 128 + 147)
        (333, 256),  # neither multiple of 64 nor of W (2 windows: 192 + 141)
    ],
)
@pytest.mark.parametrize("with_init", [False, True])
@pytest.mark.parametrize("use_l2norm", [True, False])
def test_stage1_bitwise_equal_reduced_width(B, T, W, with_init, use_l2norm):
    H, Dk, Dv = 4, 16, 16
    inputs = _make_inputs(
        B, T, H, Dk, Dv, with_init=with_init, use_l2norm=use_l2norm, seed=B * 100 + T
    )
    gen = torch.Generator().manual_seed(1000 + T)
    r_out = torch.randn((B, T, H, Dv), generator=gen)
    r_state = torch.randn((B, H, Dk, Dv), generator=gen)

    ref_out, ref_fin, ref_grads = _run_fwd_bwd(
        REF_FN, inputs, r_out, r_state, use_l2norm=use_l2norm
    )
    win_out, win_fin, win_grads = _run_fwd_bwd(
        la.windowed_chunk_gated_delta_rule,
        inputs,
        r_out,
        r_state,
        use_l2norm=use_l2norm,
        extra_kwargs={"window_size": W},
    )

    assert torch.equal(win_out, ref_out)
    assert win_fin is not None and ref_fin is not None
    assert torch.equal(win_fin, ref_fin)
    for idx, (gw, gr) in enumerate(zip(win_grads, ref_grads)):
        if gr is None:
            assert gw is None, f"grad {idx} should be None"
        else:
            assert gw is not None and torch.equal(gw, gr), f"grad {idx} mismatch"


def test_stage1_gradient_strides_and_downstream_producers_bitwise_equal():
    # Verify both the returned gradient strides and the downstream producer gradients
    # (softplus/exp gates, sigmoid, repeat_interleave, split/conv/linear) match the
    # reference bitwise. A contiguous [B, T, H] gradient causes downstream reduction-order
    # drift in A_log, dt_bias, and in_proj_a even when tensor values are identical.
    B, T, H, D, W = 2, 256, 4, 8, 128
    inputs = _make_inputs(B, T, H, D, D, with_init=True, seed=91)
    gen = torch.Generator().manual_seed(92)
    r_out = torch.randn((B, T, H, D), generator=gen)
    r_state = torch.randn((B, H, D, D), generator=gen)

    def _capture_hooked_grads(fn, **extra):
        seen: list[torch.Tensor] = []
        ts = [t.clone().detach().requires_grad_(True) for t in inputs]
        # Drive g and beta through the same producer ops as the module, hooking arriving grads.
        a = ts[3].clone().detach().requires_grad_(True)
        b = ts[4].clone().detach().requires_grad_(True)
        dt_bias = torch.ones(H, requires_grad=True)
        A_log = torch.linspace(-1.0, 0.5, H).requires_grad_(True)
        g_prod = -A_log.float().exp() * F.softplus(a.float() + dt_bias)
        beta_prod = b.sigmoid()

        hooked: dict[str, torch.Tensor] = {}
        for name, tensor in (
            ("q", ts[0]),
            ("k", ts[1]),
            ("v", ts[2]),
            ("g", g_prod),
            ("beta", beta_prod),
            ("init", ts[5]),
        ):
            tensor.register_hook(lambda gr, k=name: hooked.__setitem__(k, gr))

        out, fin = fn(
            ts[0],
            ts[1],
            ts[2],
            g=g_prod,
            beta=beta_prod,
            initial_state=ts[5],
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            **extra,
        )
        assert fin is not None
        ((out * r_out).sum() + (fin * r_state).sum()).backward()
        seen.extend([a.grad, b.grad, dt_bias.grad, A_log.grad])
        return out.detach(), fin.detach(), hooked, seen

    ref_out, ref_fin, ref_hooked, ref_prod = _capture_hooked_grads(REF_FN)
    win_out, win_fin, win_hooked, win_prod = _capture_hooked_grads(
        la.windowed_chunk_gated_delta_rule, window_size=W
    )

    assert torch.equal(win_out, ref_out)
    assert torch.equal(win_fin, ref_fin)
    for name in ("q", "k", "v", "g", "beta", "init"):
        assert torch.equal(win_hooked[name], ref_hooked[name]), f"{name} grad value mismatch"
        assert win_hooked[name].stride() == ref_hooked[name].stride(), (
            f"{name} grad stride mismatch: {win_hooked[name].stride()} vs "
            f"{ref_hooked[name].stride()}"
        )
    for name, gp_win, gp_ref in zip(("da", "db", "ddt_bias", "dA_log"), win_prod, ref_prod):
        assert gp_win is not None and gp_ref is not None
        assert torch.equal(gp_win, gp_ref), f"downstream producer {name} mismatch"


@pytest.mark.parametrize("level", ["rule", "module"])
def test_stage1_installed_module_bitwise_equal_all_params_and_grad_strides(level):
    torch.manual_seed(95)
    B, T, W = 2, 256, 128
    mod_ref = _ToyGatedLinearAttention(
        hidden_size=32,
        num_k_heads=2,
        num_v_heads=4,
        head_k_dim=8,
        head_v_dim=8,
        conv_kernel_size=4,
    )
    mod_win = _ToyGatedLinearAttention(
        hidden_size=32,
        num_k_heads=2,
        num_v_heads=4,
        head_k_dim=8,
        head_v_dim=8,
        conv_kernel_size=4,
    )
    mod_win.load_state_dict(mod_ref.state_dict())
    rec = la.install(mod_win, "windowed", level=level, window_size=W)
    assert rec["mode"] == "windowed"

    gen = torch.Generator().manual_seed(96)
    h_base = torch.randn((B, T, 32), generator=gen)
    r_out = torch.randn((B, T, 32), generator=gen)

    h_ref = h_base.clone().requires_grad_(True)
    out_ref = mod_ref(h_ref)
    (out_ref * r_out).sum().backward()

    h_win = h_base.clone().requires_grad_(True)
    out_win = mod_win(h_win)
    (out_win * r_out).sum().backward()

    assert torch.equal(out_win, out_ref)
    assert h_win.grad is not None and h_ref.grad is not None
    assert torch.equal(h_win.grad, h_ref.grad)
    assert h_win.grad.stride() == h_ref.grad.stride()

    for (name, p_ref), (_, p_win) in zip(
        mod_ref.named_parameters(), mod_win.named_parameters()
    ):
        assert p_ref.grad is not None and p_win.grad is not None, f"missing grad for {name}"
        assert torch.equal(p_win.grad, p_ref.grad), (
            f"{level} param {name} grad diff: "
            f"{float((p_win.grad - p_ref.grad).abs().max()):.3e}"
        )
        assert p_win.grad.stride() == p_ref.grad.stride(), (
            f"{level} param {name} stride mismatch: {p_win.grad.stride()} vs {p_ref.grad.stride()}"
        )


def test_stage1_module_level_frozen_params_input_grad_bitwise_equal():
    # Exercises the boundary-carried conv1d backward path (zero full-T buffers) used when
    # base module parameters are frozen.
    torch.manual_seed(97)
    B, T, W = 2, 256, 128
    mod_ref = _ToyGatedLinearAttention()
    mod_win = _ToyGatedLinearAttention()
    mod_win.load_state_dict(mod_ref.state_dict())
    for p in mod_ref.parameters():
        p.requires_grad_(False)
    for p in mod_win.parameters():
        p.requires_grad_(False)
    la.install(mod_win, "windowed", level="module", window_size=W)

    gen = torch.Generator().manual_seed(98)
    h_base = torch.randn((B, T, 32), generator=gen)
    r_out = torch.randn((B, T, 32), generator=gen)

    h_ref = h_base.clone().requires_grad_(True)
    out_ref = mod_ref(h_ref)
    (out_ref * r_out).sum().backward()

    h_win = h_base.clone().requires_grad_(True)
    out_win = mod_win(h_win)
    (out_win * r_out).sum().backward()

    assert torch.equal(out_win, out_ref)
    assert h_win.grad is not None and h_ref.grad is not None
    assert torch.equal(h_win.grad, h_ref.grad)
    assert h_win.grad.stride() == h_ref.grad.stride()


@pytest.mark.parametrize("level", ["rule", "module"])
def test_stage1_three_adamw_updates_bitwise_equal_multi_layer_lm(level):
    torch.manual_seed(99)
    B, T, W, vocab = 2, 256, 128, 64
    plain = _ToyLinearLM(vocab_size=vocab, hidden_size=32, num_layers=3)
    patched = _ToyLinearLM(vocab_size=vocab, hidden_size=32, num_layers=3)
    patched.load_state_dict(plain.state_dict())
    rec = la.install(patched, "windowed", level=level, window_size=W)
    assert rec["mode"] == "windowed"

    opt_plain = torch.optim.AdamW(plain.parameters(), lr=1e-3)
    opt_patched = torch.optim.AdamW(patched.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(100)

    for step in range(3):
        ids = torch.randint(0, vocab, (B, T), generator=gen)
        targets = torch.randint(0, vocab, (B, T), generator=gen)

        opt_plain.zero_grad(set_to_none=True)
        loss_plain = F.cross_entropy(plain(ids).reshape(-1, vocab), targets.reshape(-1))
        loss_plain.backward()

        opt_patched.zero_grad(set_to_none=True)
        loss_patched = F.cross_entropy(patched(ids).reshape(-1, vocab), targets.reshape(-1))
        loss_patched.backward()

        assert torch.equal(loss_patched.detach(), loss_plain.detach()), (
            f"step {step} loss mismatch"
        )
        for (name, p_ref), (_, p_got) in zip(
            plain.named_parameters(), patched.named_parameters()
        ):
            assert p_ref.grad is not None and p_got.grad is not None
            assert torch.equal(p_got.grad, p_ref.grad), (
                f"{level} step {step} grad mismatch on {name}: "
                f"{float((p_got.grad - p_ref.grad).abs().max()):.3e}"
            )

        opt_plain.step()
        opt_patched.step()

    for (name, p_ref), (_, p_got) in zip(
        plain.named_parameters(), patched.named_parameters()
    ):
        assert torch.equal(p_got.detach(), p_ref.detach()), (
            f"{level} final param mismatch on {name}: "
            f"{float((p_got - p_ref).abs().max()):.3e}"
        )


@pytest.mark.parametrize("B", [1, 3])
def test_stage1_single_chunk_windows_w64(B):
    # At W=64, single-chunk CPU backward uses a different reduction path for dbeta (1-2 ulp),
    # while matching plain per-window autograd bitwise on every tensor and the full reference
    # bitwise on out, final state, dq, dk, dv, dg and dinit.
    T, H, D, W = 137, 4, 16, 64
    inputs = _make_inputs(B, T, H, D, D, with_init=True, seed=150 + B)
    gen = torch.Generator().manual_seed(160 + B)
    r_out = torch.randn((B, T, H, D), generator=gen)
    r_state = torch.randn((B, H, D, D), generator=gen)

    ref_out, ref_fin, ref_grads = _run_fwd_bwd(REF_FN, inputs, r_out, r_state)
    plain_out, plain_fin, plain_grads = _run_plain_windowed_ref(
        inputs, r_out, r_state, window_size=W
    )
    win_out, win_fin, win_grads = _run_fwd_bwd(
        la.windowed_chunk_gated_delta_rule,
        inputs,
        r_out,
        r_state,
        extra_kwargs={"window_size": W},
    )

    assert torch.equal(win_out, ref_out) and torch.equal(win_out, plain_out)
    assert win_fin is not None and ref_fin is not None and plain_fin is not None
    assert torch.equal(win_fin, ref_fin) and torch.equal(win_fin, plain_fin)
    for idx, (gw, gp, gr) in enumerate(zip(win_grads, plain_grads, ref_grads)):
        assert gw is not None and gp is not None and gr is not None
        assert torch.equal(gw, gp), f"grad {idx} differed from plain per-window reference"
        if idx == 4:
            torch.testing.assert_close(gw, gr, atol=1e-5, rtol=1e-6)
        else:
            assert torch.equal(gw, gr), f"grad {idx} differed from full reference"


def test_stage1_bitwise_equal_rectangular_head_dims():
    B, T, H, Dk, Dv, W = 2, 275, 4, 16, 24, 128
    inputs = _make_inputs(B, T, H, Dk, Dv, with_init=True, seed=21)
    gen = torch.Generator().manual_seed(22)
    r_out = torch.randn((B, T, H, Dv), generator=gen)
    r_state = torch.randn((B, H, Dk, Dv), generator=gen)

    ref_out, ref_fin, ref_grads = _run_fwd_bwd(REF_FN, inputs, r_out, r_state)
    win_out, win_fin, win_grads = _run_fwd_bwd(
        la.windowed_chunk_gated_delta_rule,
        inputs,
        r_out,
        r_state,
        extra_kwargs={"window_size": W},
    )
    assert torch.equal(win_out, ref_out)
    assert win_fin is not None and ref_fin is not None and torch.equal(win_fin, ref_fin)
    for gw, gr in zip(win_grads, ref_grads):
        assert gw is not None and gr is not None and torch.equal(gw, gr)


def test_stage1_bitwise_equal_full_head_width():
    B, T, H, D, W = 1, 256, 48, 128, 128
    inputs = _make_inputs(B, T, H, D, D, with_init=True, seed=7)
    gen = torch.Generator().manual_seed(8)
    r_out = torch.randn((B, T, H, D), generator=gen)
    r_state = torch.randn((B, H, D, D), generator=gen)

    ref_out, ref_fin, ref_grads = _run_fwd_bwd(REF_FN, inputs, r_out, r_state)
    win_out, win_fin, win_grads = _run_fwd_bwd(
        la.windowed_chunk_gated_delta_rule,
        inputs,
        r_out,
        r_state,
        extra_kwargs={"window_size": W},
    )
    assert torch.equal(win_out, ref_out)
    assert win_fin is not None and ref_fin is not None and torch.equal(win_fin, ref_fin)
    for gw, gr in zip(win_grads, ref_grads):
        assert gw is not None and gr is not None and torch.equal(gw, gr)


@pytest.mark.parametrize(
    "requires_mask",
    [
        (True, False, False, False, False, False),
        (False, False, True, True, False, False),
        (False, False, False, False, False, True),
        (True, True, False, True, True, False),
    ],
)
def test_stage1_partial_requires_grad(requires_mask):
    B, T, H, D, W = 2, 275, 4, 16, 128
    inputs = _make_inputs(B, T, H, D, D, with_init=True, seed=31)
    gen = torch.Generator().manual_seed(32)
    r_out = torch.randn((B, T, H, D), generator=gen)
    r_state = torch.randn((B, H, D, D), generator=gen)

    ref_out, ref_fin, ref_grads = _run_fwd_bwd(
        REF_FN, inputs, r_out, r_state, requires_mask=requires_mask
    )
    win_out, win_fin, win_grads = _run_fwd_bwd(
        la.windowed_chunk_gated_delta_rule,
        inputs,
        r_out,
        r_state,
        requires_mask=requires_mask,
        extra_kwargs={"window_size": W},
    )
    assert torch.equal(win_out, ref_out)
    assert win_fin is not None and ref_fin is not None and torch.equal(win_fin, ref_fin)
    for gw, gr in zip(win_grads, ref_grads):
        if gr is None:
            assert gw is None
        else:
            assert gw is not None and torch.equal(gw, gr)


def test_stage1_final_state_only_and_output_only_backward():
    B, T, H, D, W = 2, 275, 4, 16, 128
    inputs = _make_inputs(B, T, H, D, D, with_init=True, seed=41)
    gen = torch.Generator().manual_seed(42)
    r_out = torch.randn((B, T, H, D), generator=gen)
    r_state = torch.randn((B, H, D, D), generator=gen)

    # Final-state-only backward (grad_out is None): query.grad must remain None.
    ts_ref = [t.clone().detach().requires_grad_(True) for t in inputs]
    _, fin_ref = REF_FN(
        *ts_ref[:5],
        initial_state=ts_ref[5],
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    assert fin_ref is not None
    (fin_ref * r_state).sum().backward()

    ts_win = [t.clone().detach().requires_grad_(True) for t in inputs]
    _, fin_win = la.windowed_chunk_gated_delta_rule(
        *ts_win[:5],
        initial_state=ts_win[5],
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        window_size=W,
    )
    assert fin_win is not None
    (fin_win * r_state).sum().backward()

    assert ts_ref[0].grad is None and ts_win[0].grad is None
    for a, b in zip(ts_ref[1:], ts_win[1:]):
        assert a.grad is not None and b.grad is not None and torch.equal(a.grad, b.grad)

    # Output-only backward when output_final_state=True (grad_final_state is None).
    ref_out, _, ref_grads = _run_fwd_bwd(
        REF_FN, inputs, r_out, None, output_final_state=True
    )
    win_out, _, win_grads = _run_fwd_bwd(
        la.windowed_chunk_gated_delta_rule,
        inputs,
        r_out,
        None,
        output_final_state=True,
        extra_kwargs={"window_size": W},
    )
    assert torch.equal(win_out, ref_out)
    for gw, gr in zip(win_grads, ref_grads):
        assert gw is not None and gr is not None and torch.equal(gw, gr)


def test_stage1_no_grad_keeps_nothing_and_grad_saves_far_less_than_reference():
    B, T, H, D, W = 1, 512, 8, 32, 128
    inputs = _make_inputs(B, T, H, D, D, with_init=False, seed=51)

    packed_no_grad: list[torch.Tensor] = []

    def _pack(t: torch.Tensor):
        packed_no_grad.append(t)
        return t

    with torch.no_grad(), torch.autograd.graph.saved_tensors_hooks(_pack, lambda x: x):
        out_ng, fin_ng = la.windowed_chunk_gated_delta_rule(
            *inputs[:5],
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            window_size=W,
        )
    ref_ng, ref_fin = REF_FN(
        *inputs[:5], output_final_state=True, use_qk_l2norm_in_kernel=True
    )
    assert len(packed_no_grad) == 0
    assert out_ng.grad_fn is None and not out_ng.requires_grad
    assert fin_ng is not None and fin_ng.grad_fn is None
    assert torch.equal(out_ng, ref_ng)
    assert ref_fin is not None and torch.equal(fin_ng, ref_fin)

    # Measure unique saved bytes under grad: fails if windowing were bypassed.
    def _saved_bytes(fn, **kwargs) -> tuple[int, int]:
        seen: dict[int, int] = {}

        def pack(t: torch.Tensor):
            seen[t.data_ptr()] = t.numel() * t.element_size()
            return t

        ts = [t.clone().detach().requires_grad_(True) for t in inputs[:5]]
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
            out, _ = fn(*ts, use_qk_l2norm_in_kernel=True, **kwargs)
        input_ptrs = {t.data_ptr() for t in ts}
        extra = sum(sz for ptr, sz in seen.items() if ptr not in input_ptrs)
        return len(seen), extra

    _, ref_extra = _saved_bytes(REF_FN)
    _, win_extra = _saved_bytes(la.windowed_chunk_gated_delta_rule, window_size=W)

    num_windows = T // W
    expected_edge_bytes = (num_windows - 1) * B * H * D * D * 4
    assert win_extra == expected_edge_bytes
    assert win_extra * 8 < ref_extra


@pytest.mark.parametrize("B", [1, 3])
@pytest.mark.parametrize("with_mask", [False, True])
def test_stage1_module_level_matches_full_module_and_carries_conv_context(B, with_mask):
    torch.manual_seed(61)
    T, W = 137, 64
    mod_ref = _ToyGatedLinearAttention(
        hidden_size=32, num_k_heads=2, num_v_heads=4, head_k_dim=8, head_v_dim=8, conv_kernel_size=4
    )
    mod_win = _ToyGatedLinearAttention(
        hidden_size=32, num_k_heads=2, num_v_heads=4, head_k_dim=8, head_v_dim=8, conv_kernel_size=4
    )
    mod_win.load_state_dict(mod_ref.state_dict())

    gen = torch.Generator().manual_seed(62)
    h_base = torch.randn((B, T, 32), generator=gen)
    r_out = torch.randn((B, T, 32), generator=gen)
    mask = None
    if with_mask:
        mask = torch.ones((B, T), dtype=torch.bool)
        mask[:, -11:] = False

    h_ref = h_base.clone().requires_grad_(True)
    out_ref = mod_ref(h_ref, attention_mask=mask)
    (out_ref * r_out).sum().backward()

    h_win = h_base.clone().requires_grad_(True)
    out_win = la.windowed_gated_delta_net_forward(
        mod_win, h_win, attention_mask=mask, window_size=W
    )
    (out_win * r_out).sum().backward()

    torch.testing.assert_close(out_win, out_ref, atol=1e-5, rtol=1e-5)
    # Check tokens immediately across the window edge (fails if conv left context is dropped).
    torch.testing.assert_close(
        out_win[:, W - 2 : W + 4], out_ref[:, W - 2 : W + 4], atol=1e-5, rtol=1e-5
    )
    assert h_win.grad is not None and h_ref.grad is not None
    torch.testing.assert_close(h_win.grad, h_ref.grad, atol=1e-5, rtol=1e-5)

    for (name, p_ref), (_, p_win) in zip(
        mod_ref.named_parameters(), mod_win.named_parameters()
    ):
        assert p_ref.grad is not None and p_win.grad is not None, f"missing grad for {name}"
        torch.testing.assert_close(p_win.grad, p_ref.grad, atol=1e-4, rtol=1e-4)


def test_stage1_module_level_frozen_input_trainable_params():
    # Mirrors layer 0 with frozen embeddings and trainable adapters/projections.
    torch.manual_seed(65)
    B, T, W = 2, 256, 128
    mod_ref = _ToyGatedLinearAttention()
    mod_win = _ToyGatedLinearAttention()
    mod_win.load_state_dict(mod_ref.state_dict())
    h = torch.randn((B, T, 32))
    r_out = torch.randn((B, T, 32))

    (mod_ref(h) * r_out).sum().backward()
    (la.windowed_gated_delta_net_forward(mod_win, h, window_size=W) * r_out).sum().backward()

    for (name, p_ref), (_, p_win) in zip(
        mod_ref.named_parameters(), mod_win.named_parameters()
    ):
        assert p_ref.grad is not None and p_win.grad is not None, f"missing grad for {name}"
        assert torch.equal(p_win.grad, p_ref.grad), f"param {name} grad mismatch"


def test_stage1_module_level_no_grad_and_saved_bytes():
    torch.manual_seed(71)
    B, T, W = 1, 256, 64
    mod = _ToyGatedLinearAttention(
        hidden_size=32, num_k_heads=2, num_v_heads=4, head_k_dim=8, head_v_dim=8, conv_kernel_size=4
    )
    h = torch.randn((B, T, 32))

    packed_ng: list[torch.Tensor] = []
    with torch.no_grad(), torch.autograd.graph.saved_tensors_hooks(
        lambda t: packed_ng.append(t) or t, lambda t: t
    ):
        out_ng = la.windowed_gated_delta_net_forward(mod, h, window_size=W)
    assert len(packed_ng) == 0
    assert out_ng.grad_fn is None

    def _extra_saved(fn) -> int:
        seen: dict[int, int] = {}
        param_ptrs = {p.data_ptr() for p in mod.parameters()}
        h_in = h.clone().requires_grad_(True)
        param_ptrs.add(h_in.data_ptr())

        def pack(t: torch.Tensor):
            if t.data_ptr() not in param_ptrs:
                seen[t.data_ptr()] = t.numel() * t.element_size()
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
            fn(h_in)
        return sum(seen.values())

    full_saved = _extra_saved(lambda x: mod(x))
    win_saved = _extra_saved(
        lambda x: la.windowed_gated_delta_net_forward(mod, x, window_size=W)
    )
    num_edges = T // W - 1
    expected = num_edges * (
        B * mod.num_v_heads * mod.head_k_dim * mod.head_v_dim * 4
        + B * mod.conv_dim * (mod.conv_kernel_size - 1) * 4
    )
    assert win_saved == expected
    assert win_saved * 8 < full_saved


def test_install_uninstall_and_cpu_kernel_fallback():
    torch.manual_seed(81)
    B, T, W = 1, 256, 128
    model = nn.Sequential(_ToyGatedLinearAttention())
    layer = model[0]
    h = torch.randn((B, T, 32))

    with torch.no_grad():
        base_out = model(h)

    assert "forward" not in layer.__dict__

    rec_rule = la.install(model, "windowed", level="rule", window_size=W)
    assert rec_rule["mode"] == "windowed"
    assert "why" in rec_rule and rec_rule["why"]
    assert "forward" in layer.__dict__
    with torch.no_grad():
        assert torch.equal(model(h), base_out)

    rec_mod = la.install(model, "windowed", level="module", window_size=W)
    assert rec_mod["mode"] == "windowed"
    with torch.no_grad():
        assert torch.equal(model(h), base_out)

    # Requesting kernel mode on CPU must fall back cleanly to windowed.
    rec_fb = la.install(model, "kernel", level="rule", window_size=W, device="cpu")
    assert rec_fb["mode"] == "windowed"
    assert "fallback" in rec_fb["why"]

    assert la.uninstall(model) is True
    assert "forward" not in layer.__dict__
    assert la.uninstall(model) is False

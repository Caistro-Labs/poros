"""GPU kernel accuracy, determinism, and parity tests for Qwen4-35B-A3B (CUDA)."""

from __future__ import annotations

import os
import tempfile

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30)).item())


def test_fp8_block128_decoder_kernel_bitwise():
    from poros.moe.kernels import slab_pointers
    from poros.moe.qwen4 import codec, released, released_kernels

    dev = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(7)
    shape = (1024, 2048)
    blobs = []
    for _ in range(4):
        w_bf = (torch.randn(shape, generator=g) * 0.05).to(torch.bfloat16)
        w_fp8, s_inv = codec.quantize_fp8_block128(w_bf)
        blobs.append(
            released.pack("fp8_block128", shape, {"weight": w_fp8, "scale_inv": s_inv}).to(dev)
        )

    ref = released.decode("fp8_block128", shape, torch.stack(blobs), torch.bfloat16)
    out = torch.empty((4, *shape), dtype=torch.bfloat16, device=dev)
    released_kernels.decode_into(out, slab_pointers(blobs), 0, "fp8_block128", shape)
    assert torch.equal(out.view(torch.uint8), ref.view(torch.uint8))


def test_hc_kernels_fwd_bwd_and_dsub_bitwise():
    from poros.moe.qwen4 import hc_kernels
    from poros.moe.qwen4.config import Qwen4MoeTextConfig
    from poros.moe.qwen4.modeling import Qwen4MoeTextGatedResidual

    dev = torch.device("cuda")
    cfg = Qwen4MoeTextConfig(hidden_size=512, hc_count=4, hc_lowrank=64, num_hidden_layers=2)
    mod = Qwen4MoeTextGatedResidual(cfg).to(dev, torch.bfloat16)
    torch.manual_seed(11)
    for p in mod.parameters():
        p.data.normal_(0, 0.03)

    x = (torch.randn(2, 64, 4 * 512, device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    sub = (torch.randn(2, 64, 512, device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    dout = torch.randn(2, 64, 4 * 512, device=dev, dtype=torch.bfloat16) * 0.2

    # Reference PyTorch path
    mod._poros_hc_mode = "torch"
    m_ref, hy_ref, inj_ref = mod(x)
    out_ref = hy_ref + (sub.unsqueeze(-2) * inj_ref.unsqueeze(-1)).flatten(-2)
    g_ref = torch.autograd.grad(
        (m_ref.sum() + (out_ref * dout).sum()),
        [x, sub, *mod.parameters()],
    )

    # Fused Triton path
    mod._poros_hc_mode = "fused"
    m_f, hy_f, inj_f = mod(x)
    out_f = hc_kernels.hc_inject_add(hy_f, sub, inj_f)
    g_f = torch.autograd.grad(
        (m_f.sum() + (out_f * dout).sum()),
        [x, sub, *mod.parameters()],
    )

    assert _rel(m_f, m_ref) < 5e-3
    assert _rel(inj_f, inj_ref) < 5e-3
    assert _rel(out_f, out_ref) < 5e-3
    for a, b in zip(g_f, g_ref, strict=True):
        assert _rel(a, b) < 1.5e-2

    # Verify hc_inject_dsub is BIT-FOR-BIT equal to hc_inject_add's dsub grad
    sub2 = sub.detach().clone().requires_grad_(True)
    out2 = hc_kernels.hc_inject_add(hy_f.detach(), sub2, inj_f.detach())
    (dsub_auto,) = torch.autograd.grad(out2, sub2, grad_outputs=dout)
    dsub_direct = hc_kernels.hc_inject_dsub(dout, inj_f.detach())
    assert torch.equal(dsub_direct, dsub_auto)


def test_gdn_v2_kernels_fwd_bwd_and_determinism():
    from poros.moe.qwen4 import gdn_kernels
    from poros.moe.qwen4.modeling import torch_chunk_gated_delta_rule

    dev = torch.device("cuda")
    torch.manual_seed(17)
    B, T, Hk, Hv, K, V = 1, 256, 4, 8, 128, 128
    q = (torch.randn(B, T, Hk, K, device=dev, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    k = (torch.randn(B, T, Hk, K, device=dev, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    v = (torch.randn(B, T, Hv, V, device=dev, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    g = (-torch.rand(B, T, Hv, device=dev, dtype=torch.float32) * 0.6).requires_grad_(True)
    beta = torch.sigmoid(torch.randn(B, T, Hv, device=dev, dtype=torch.bfloat16)).requires_grad_(
        True
    )
    dout = torch.randn(B, T, Hv, V, device=dev, dtype=torch.bfloat16) * 0.2

    # Reference (repeat k/q to Hv)
    q_rep = q.repeat_interleave(Hv // Hk, dim=2)
    k_rep = k.repeat_interleave(Hv // Hk, dim=2)
    y_ref, _ = torch_chunk_gated_delta_rule(q_rep, k_rep, v, g, beta, use_qk_l2norm_in_kernel=True)
    grads_ref = torch.autograd.grad(y_ref, [q, k, v, g, beta], grad_outputs=dout)

    # Fused GDN v2 BF16-TC
    y1 = gdn_kernels.chunk_gdn_v2(q, k, v, g, beta)
    grads1 = torch.autograd.grad(y1, [q, k, v, g, beta], grad_outputs=dout)

    # Determinism check
    y2 = gdn_kernels.chunk_gdn_v2(q, k, v, g, beta)
    grads2 = torch.autograd.grad(y2, [q, k, v, g, beta], grad_outputs=dout)
    assert torch.equal(y1, y2)
    for a, b in zip(grads1, grads2, strict=True):
        assert torch.equal(a, b)

    assert _rel(y1, y_ref) < 2e-2
    for name, a, b in zip(("dq", "dk", "dv", "dg", "dbeta"), grads1, grads_ref, strict=True):
        assert _rel(a, b) < 3e-2, f"{name} rel err {_rel(a, b)}"


def test_qsa_dual_regime_a_and_b_fwd_bwd():
    from poros.moe.qwen4 import attention_kernels
    from poros.moe.qwen4.modeling import _repeat_kv, build_selection_mask

    dev = torch.device("cuda")
    torch.manual_seed(23)
    B, Hq, Hkv, D = 1, 8, 2, 128
    scaling = D**-0.5

    # Regime A: S=256 <= budget (causal dense exact match)
    S_a = 256
    q = (torch.randn(B, Hq, S_a, D, device=dev, dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    k = (torch.randn(B, Hkv, S_a, D, device=dev, dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    v = (torch.randn(B, Hkv, S_a, D, device=dev, dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    do = torch.randn(B, S_a, Hq, D, device=dev, dtype=torch.bfloat16) * 0.2

    k_rep = _repeat_kv(k, Hq // Hkv)
    v_rep = _repeat_kv(v, Hq // Hkv)
    causal = torch.tril(torch.ones(S_a, S_a, device=dev, dtype=torch.bool))
    w_ref = torch.matmul(q, k_rep.transpose(2, 3)) * scaling
    w_ref = w_ref.masked_fill(~causal, torch.finfo(q.dtype).min)
    y_ref = (
        torch.matmul(torch.softmax(w_ref.float(), dim=-1).to(q.dtype), v_rep)
        .transpose(1, 2)
        .contiguous()
    )
    g_ref = torch.autograd.grad(y_ref, [q, k, v], grad_outputs=do)

    y_a = attention_kernels.attend_regime_a(q, k, v, scaling=scaling)
    g_a = torch.autograd.grad(y_a, [q, k, v], grad_outputs=do)
    assert _rel(y_a, y_ref) < 1e-2
    for a, b in zip(g_a, g_ref, strict=True):
        assert _rel(a, b) < 2e-2

    # Regime B: sparse top-k selection (e.g. S=512, budget=128)
    S_b, budget = 512, 128
    q2 = (torch.randn(B, Hq, S_b, D, device=dev, dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    k2 = (torch.randn(B, Hkv, S_b, D, device=dev, dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    v2 = (torch.randn(B, Hkv, S_b, D, device=dev, dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    do2 = torch.randn(B, S_b, Hq, D, device=dev, dtype=torch.bfloat16) * 0.2

    scores = torch.randn(B, S_b, S_b, device=dev)
    triu = torch.triu(torch.ones(S_b, S_b, device=dev, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(triu, float("-inf"))
    top_scores, top_idx = scores.sort(dim=-1, descending=True, stable=True)
    topk_indices = top_idx[..., :budget].masked_fill(top_scores[..., :budget] == float("-inf"), -1)

    sel_mask = build_selection_mask(topk_indices, S_b).unsqueeze(1)
    k2_rep = _repeat_kv(k2, Hq // Hkv)
    v2_rep = _repeat_kv(v2, Hq // Hkv)
    w2_ref = torch.matmul(q2, k2_rep.transpose(2, 3)) * scaling
    w2_ref = w2_ref.masked_fill(~sel_mask, torch.finfo(q2.dtype).min)
    y2_ref = (
        torch.matmul(torch.softmax(w2_ref.float(), dim=-1).to(q2.dtype), v2_rep)
        .transpose(1, 2)
        .contiguous()
    )
    g2_ref = torch.autograd.grad(y2_ref, [q2, k2, v2], grad_outputs=do2)

    y2_b = attention_kernels.attend_regime_b(q2, k2, v2, topk_indices=topk_indices, scaling=scaling)
    g2_b = torch.autograd.grad(y2_b, [q2, k2, v2], grad_outputs=do2)
    y2_b2 = attention_kernels.attend_regime_b(
        q2, k2, v2, topk_indices=topk_indices, scaling=scaling
    )
    g2_b2 = torch.autograd.grad(y2_b2, [q2, k2, v2], grad_outputs=do2)

    assert torch.equal(y2_b, y2_b2)
    for a, b in zip(g2_b, g2_b2, strict=True):
        assert torch.equal(a, b)
    assert _rel(y2_b, y2_ref) < 1e-2
    for a, b in zip(g2_b, g2_ref, strict=True):
        assert _rel(a, b) < 2e-2


@pytest.mark.parametrize("codec_kind", ["fp8", "nf4"])
def test_qwen4_fused_dq_fwd_bwd_and_segmented_bitwise(codec_kind: str):
    if codec_kind == "fp8" and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("the FP8 GEMM kernel needs sm_89+; Ampere decodes the slabs instead")
    from poros.moe.adapters import ExpertLoraAdapter
    from poros.moe.contracts import ExpertLayout
    from poros.moe.modules import _experts_compute
    from poros.moe.qwen4 import codec as q4_codec
    from poros.moe.qwen4 import fused as q4_fused
    from poros.moe.qwen4 import released as q4_released
    from poros.moe.residency import ExpertBlockManager
    from poros.moe.store import ExpertSlabArena

    dev = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(31)
    h, ni, experts, top_k, rank = 256, 128, 16, 4, 16
    layout = ExpertLayout(
        num_layers=1,
        experts_per_layer=experts,
        top_k=top_k,
        tensor_names=("gate_up_proj", "down_proj"),
    )
    shapes = {"gate_up_proj": (2 * ni, h), "down_proj": (h, ni)}

    if codec_kind == "fp8":
        arena = q4_released.ReleasedSlabArena(layout, shapes, formats=("fp8_block128",))
        for e in range(experts):
            for name, sh in shapes.items():
                w = (torch.randn(sh, generator=g) * 0.04).to(torch.bfloat16)
                wf, sf = q4_codec.quantize_fp8_block128(w)
                arena.write_parts((0, e), name, {"weight": wf, "scale_inv": sf})
        store = arena.build(torch.bfloat16)
    else:
        arena = ExpertSlabArena(layout, shapes)
        for e in range(experts):
            for name, sh in shapes.items():
                w = (torch.randn(sh, generator=g) * 0.04).to(torch.bfloat16)
                arena.write((0, e), name, w)
        store = arena.build(torch.bfloat16)

    residency = ExpertBlockManager(
        store,
        streamed=False,
        capacity_bytes=max(store.slice_nbytes((0, 0)) * experts * 2, 1024 * 1024),
        look_ahead=0,
        device=dev,
    )
    adapter = ExpertLoraAdapter(
        num_experts=experts,
        hidden_size=h,
        intermediate_size=ni,
        rank=rank,
        alpha=32.0,
        dropout=0.0,
        dtype=torch.bfloat16,
        device=dev,
    )
    with torch.no_grad():
        adapter.lora_B_gate_up.copy_(
            torch.randn(adapter.lora_B_gate_up.shape, generator=g).to(dev, torch.bfloat16) * 0.02
        )
        adapter.lora_B_down.copy_(
            torch.randn(adapter.lora_B_down.shape, generator=g).to(dev, torch.bfloat16) * 0.02
        )

    class _Blk:
        layer_idx = 0
        num_experts = experts
        act_fn = staticmethod(torch.nn.functional.silu)
        act_takes_up = False
        swiglu_limit = None
        expert_batch = 0
        expert_grouping = "pow2"
        qwen4_fused = True

    blk = _Blk()
    blk.store = store
    blk.residency = residency
    blk.adapter = adapter

    # 3 segments of different lengths
    segs = [40, 32, 48]
    xs, idx_s, w_s, gy_s = [], [], [], []
    for n in segs:
        xs.append((torch.randn(n, h, generator=g) * 0.3).to(dev, torch.bfloat16))
        logits = torch.randn(n, experts, generator=g).to(dev)
        tw, ti = torch.topk(torch.softmax(logits, dim=-1), top_k, dim=-1)
        w_s.append((tw / tw.sum(-1, keepdim=True)).to(torch.bfloat16))
        idx_s.append(ti)
        gy_s.append((torch.randn(n, h, generator=g) * 0.2).to(dev, torch.bfloat16))

    # 1. Single-segment accuracy vs reference
    xr = xs[0].clone().requires_grad_(True)
    wr = w_s[0].clone().requires_grad_(True)
    yr = _experts_compute(xr, idx_s[0], wr, blk)
    params = list(adapter.parameters())
    gr = torch.autograd.grad(yr, [xr, wr, *params], grad_outputs=gy_s[0], allow_unused=True)

    p0 = q4_fused.build_plan(idx_s[0], w_s[0], experts)
    y0, _ = q4_fused.experts_forward(xs[0], p0, blk)
    dx0, dw0, g0 = q4_fused.experts_backward(xs[0], w_s[0], gy_s[0], p0, blk)
    assert _rel(y0, yr) < 2e-2
    assert _rel(dx0, gr[0]) < 2e-2
    assert _rel(dw0, gr[1]) < 2e-2
    for a, b in zip(g0[0], gr[2:], strict=True):
        if b is not None:
            assert _rel(a, b) < 2e-2

    # 2. Multi-segment call MUST match per-segment calls BIT-FOR-BIT
    per_y, per_dx, per_dw, per_g = [], [], [], []
    for x, ti, tw, gy in zip(xs, idx_s, w_s, gy_s, strict=True):
        p = q4_fused.build_plan(ti, tw, experts)
        y, _ = q4_fused.experts_forward(x, p, blk)
        dx, dw, gs = q4_fused.experts_backward(x, tw, gy, p, blk)
        per_y.append(y)
        per_dx.append(dx)
        per_dw.append(dw)
        per_g.append(gs[0])

    p_all = q4_fused.build_plan(torch.cat(idx_s), torch.cat(w_s), experts, segments=segs)
    y_all, _ = q4_fused.experts_forward(torch.cat(xs), p_all, blk)
    dx_all, dw_all, g_all = q4_fused.experts_backward(
        torch.cat(xs), torch.cat(w_s), torch.cat(gy_s), p_all, blk
    )
    assert torch.equal(y_all, torch.cat(per_y))
    assert torch.equal(dx_all, torch.cat(per_dx))
    assert torch.equal(dw_all, torch.cat(per_dw))
    for seg_got, seg_want in zip(g_all, per_g, strict=True):
        for a, b in zip(seg_got, seg_want, strict=True):
            assert torch.equal(a, b)


@pytest.mark.parametrize("fp8", [False, True])
def test_qwen4_gpu_block_major_batched_equals_sequential_bitwise(fp8: bool):
    """End-to-end PorosTrainer on GPU with ALL Qwen4 fused kernels + block-major batching."""
    from pathlib import Path

    from poros.moe.qwen4 import config as q4_cfg
    from poros.train.trainer import PorosTrainer
    from tests.moe.qwen4_tiny import write_tiny_checkpoint

    q4_cfg.register()
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = os.path.join(tmp, "q4")
        # Aligned dims (H=256, NI=128) so both FP8 and NF4 DQ kernels activate!
        write_tiny_checkpoint(Path(ckpt), quantized_fp8=fp8, fp8_shapes=True)

        class _DS(torch.utils.data.Dataset):
            def __init__(self):
                g = torch.Generator().manual_seed(99)
                self.ids = torch.randint(3, 200, (6, 64), generator=g)

            def __len__(self):
                return len(self.ids)

            def __getitem__(self, i):
                return {"input_ids": self.ids[i], "labels": self.ids[i].clone()}

        def _run(path: str):
            torch.manual_seed(42)
            torch.cuda.manual_seed_all(42)
            tr = PorosTrainer.from_pretrained(
                ckpt,
                output_dir=os.path.join(tmp, f"out_{path}"),
                max_steps=2,
                max_seq_length=64,
                per_device_batch_size=1,
                gradient_accumulation_steps=3,
                lora_rank=8,
                lora_alpha=16.0,
                lora_dropout=0.0,
                learning_rate=1e-4,
                path=path,
                moe_expert_compute="fused",
                moe_expert_format="released" if fp8 else "nf4",
                seed=42,
                logging_steps=1,
                save_steps=999,
                progress=False,
            )
            res = tr.train(_DS())
            losses = [float(res["final_loss"])] if "final_loss" in res else []
            grads = {
                n: p.detach().float().cpu().clone()
                for n, p in tr.model.named_parameters()
                if p.requires_grad
            }
            visits = dict(tr._moe_batch.visits) if getattr(tr, "_moe_batch", None) else {}
            tr.model.model.layers[1].ple.ple_embedding.ple_store.close()
            return losses, grads, visits

        l_seq, p_seq, _ = _run("sequential")
        l_eff, p_eff, visits = _run("efficient")
        assert visits.get("forward", 0) > 0, f"Qwen4 block-major batching did not fire! {visits}"
        assert visits.get("backward", 0) > 0, f"Qwen4 block-major backward did not fire! {visits}"
        assert l_seq == l_eff, f"losses differed: seq={l_seq} vs eff={l_eff}"
        for k in p_seq:
            assert torch.equal(p_seq[k], p_eff[k]), f"param {k} differed!"

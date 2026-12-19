"""Bit-exactness tests for Qwen4 MoE in-GEMM NF4 decoding (CODEC = 2) vs CODEC = 0."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _nf4_offsets(n: int) -> tuple[int, int, int]:
    from poros.moe import quant

    packed_b, nblocks, nabsmax2 = quant._section_sizes(n)
    pa = quant._align4(packed_b)
    a2 = pa + quant._align4(nblocks)
    off = a2 + 4 * nabsmax2
    return pa, a2, off


def _build_nf4_experts(
    num_experts: int,
    h: int,
    ni: int,
    device: torch.device,
    seed: int = 1234,
):
    from poros.moe import kernels as K
    from poros.moe import quant

    gen = torch.Generator(device="cpu").manual_seed(seed)
    slabs: list[torch.Tensor] = []
    gu_start = 0
    d_start: int | None = None

    for e in range(num_experts):
        # Vary row scales so q8, second-level absmax, and offset span wide fp32 ranges
        # (maximizing sensitivity to any FMA contraction or rounding difference).
        gu_scale = torch.empty((2 * ni, 1), dtype=torch.float32).uniform_(0.02, 2.5, generator=gen)
        d_scale = torch.empty((h, 1), dtype=torch.float32).uniform_(0.02, 2.5, generator=gen)
        w_gu = (torch.randn((2 * ni, h), generator=gen) * gu_scale).to(
            device=device, dtype=torch.bfloat16
        )
        w_d = (torch.randn((h, ni), generator=gen) * d_scale).to(
            device=device, dtype=torch.bfloat16
        )
        gu_blob = quant.quantize_tensor(w_gu.cpu()).to(device=device, dtype=torch.uint8)
        d_blob = quant.quantize_tensor(w_d.cpu()).to(device=device, dtype=torch.uint8)
        if d_start is None:
            d_start = len(gu_blob)
        else:
            assert len(gu_blob) == d_start
        slabs.append(torch.cat([gu_blob, d_blob], dim=0).contiguous())

    assert d_start is not None
    slab_ptrs = K.slab_pointers(slabs)

    wgu_bf16 = torch.empty((num_experts, 2 * ni, h), dtype=torch.bfloat16, device=device)
    wd_bf16 = torch.empty((num_experts, h, ni), dtype=torch.bfloat16, device=device)
    K.dequantize_into(wgu_bf16, slab_ptrs, gu_start, (2 * ni, h))
    K.dequantize_into(wd_bf16, slab_ptrs, d_start, (h, ni))

    gu_pa, gu_a2, gu_off = _nf4_offsets(2 * ni * h)
    d_pa, d_a2, d_off = _nf4_offsets(h * ni)
    code8, code4 = K._tables(device)
    return (
        slabs,
        slab_ptrs,
        wgu_bf16,
        wd_bf16,
        gu_start,
        d_start,
        (gu_pa, gu_a2, gu_off),
        (d_pa, d_a2, d_off),
        code8,
        code4,
    )


def _make_routing(
    tokens: int,
    top_k: int,
    active_experts: tuple[int, ...],
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert len(active_experts) >= top_k
    gen = torch.Generator(device="cpu").manual_seed(seed)
    pool = torch.tensor(active_experts, dtype=torch.int64)
    idx_rows = [pool[torch.randperm(len(pool), generator=gen)[:top_k]] for _ in range(tokens)]
    top_k_index = torch.stack(idx_rows, dim=0).to(device=device)
    top_k_weights = torch.softmax(
        torch.randn((tokens, top_k), generator=gen, dtype=torch.float32), dim=-1
    ).to(device=device, dtype=torch.bfloat16)
    return top_k_index, top_k_weights


def _assert_bit_exact(actual: torch.Tensor, expected: torch.Tensor, label: str) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, label
    assert torch.isfinite(actual).all(), f"{label}: non-finite values in codec 2 output"
    assert torch.equal(actual, expected), (
        f"{label}: value mismatch, max abs diff="
        f"{(actual.float() - expected.float()).abs().max().item()}"
    )
    int_dtype = torch.int16 if actual.element_size() == 2 else torch.int32
    assert torch.equal(actual.view(int_dtype), expected.view(int_dtype)), (
        f"{label}: raw bit mismatch (e.g. -0.0 vs +0.0)"
    )


def _run_all_four_kernels(
    *,
    h: int,
    ni: int,
    num_experts: int,
    top_k: int,
    rank: int,
    tokens: int,
    active_experts: tuple[int, ...],
    drop: bool,
    seed: int,
    bn_override: int | None = None,
    wbn_override: int | None = None,
) -> None:
    from poros.moe import fused as MF
    from poros.moe import kernels as K
    from poros.moe.qwen4 import fused as F
    from poros.moe.qwen4 import fused_kernels as FK

    device = torch.device("cuda")
    two_i = 2 * ni
    rp = MF._rank_pad(rank)
    s = 2.0 / rank

    bn, wbn, w_warps = F._dq_tiles(rp, 0)
    assert F._dq_tiles(rp, 2) == (bn, wbn, w_warps)
    if bn_override is not None:
        bn = bn_override
    if wbn_override is not None:
        wbn = wbn_override

    (
        slabs,
        slab_ptrs,
        wgu_bf16,
        wd_bf16,
        gu_start,
        d_start,
        (gu_pa, gu_a2, gu_off),
        (d_pa, d_a2, d_off),
        code8,
        code4,
    ) = _build_nf4_experts(num_experts, h, ni, device, seed=seed)
    _ = slabs  # keep slab allocations alive while slab_ptrs holds device pointers

    top_k_index, top_k_weights = _make_routing(tokens, top_k, active_experts, device, seed + 1)
    plan = F.build_plan(top_k_index, top_k_weights, num_experts)

    gen = torch.Generator(device="cpu").manual_seed(seed + 2)
    x = torch.randn((tokens, h), generator=gen).to(device=device, dtype=torch.bfloat16)
    gy = torch.randn((tokens, h), generator=gen).to(device=device, dtype=torch.bfloat16)

    lora_a_gu = (torch.randn((num_experts, rank, h), generator=gen) * 0.1).to(
        device=device, dtype=torch.bfloat16
    )
    lora_b_gu = (torch.randn((num_experts, two_i, rank), generator=gen) * 0.1).to(
        device=device, dtype=torch.bfloat16
    )
    lora_a_d = (torch.randn((num_experts, rank, ni), generator=gen) * 0.1).to(
        device=device, dtype=torch.bfloat16
    )
    lora_b_d = (torch.randn((num_experts, h, rank), generator=gen) * 0.1).to(
        device=device, dtype=torch.bfloat16
    )

    a1 = torch.zeros((plan.rows, rp), dtype=torch.float32, device=device)
    a2 = torch.zeros((plan.rows, rp), dtype=torch.float32, device=device)
    c1 = torch.zeros((plan.rows, rp), dtype=torch.float32, device=device)
    c2 = torch.zeros((plan.rows, rp), dtype=torch.float32, device=device)
    a1[:, :rank] = torch.randn((plan.rows, rank), generator=gen).to(device=device)
    a2[:, :rank] = torch.randn((plan.rows, rank), generator=gen).to(device=device)
    c1[:, :rank] = torch.randn((plan.rows, rank), generator=gen).to(device=device)
    c2[:, :rank] = torch.randn((plan.rows, rank), generator=gen).to(device=device)

    dummy = x
    if drop:
        keep_h = torch.randint(0, 2, (plan.rows, ni), generator=gen, dtype=torch.uint8).to(device)
        keep_x = torch.randint(0, 2, (plan.rows, h), generator=gen, dtype=torch.uint8).to(device)
        pscale = 1.0 / 0.9
    else:
        keep_h = dummy
        keep_x = dummy
        pscale = 1.0

    # 1. _gate_up_fwd_q4
    hb_0 = torch.full((plan.rows, ni), -777.0, dtype=torch.bfloat16, device=device)
    hb_2 = torch.full((plan.rows, ni), -777.0, dtype=torch.bfloat16, device=device)
    K.launch(
        FK._gate_up_fwd_q4,
        (plan.max_tiles, K.cdiv(ni, bn)),
        x, plan.row_tok, wgu_bf16, a1, lora_b_gu, hb_0, plan.t_r0, plan.t_r1, plan.t_e,
        plan.rows, h, ni, rank, s, 0, 0, 0, 0, dummy, dummy,
        RP=rp, BM=K.GEMM_BM, BN=bn, BK=K.GEMM_BK, CODEC=0, LORA=True,
        enable_fp_fusion=True, num_warps=K.GEMM_WARPS, num_stages=K.GEMM_STAGES,
    )
    K.launch(
        FK._gate_up_fwd_q4,
        (plan.max_tiles, K.cdiv(ni, bn)),
        x, plan.row_tok, slab_ptrs, a1, lora_b_gu, hb_2, plan.t_r0, plan.t_r1, plan.t_e,
        plan.rows, h, ni, rank, s, gu_start, gu_pa, gu_a2, gu_off, code8, code4,
        RP=rp, BM=K.GEMM_BM, BN=bn, BK=K.GEMM_BK, CODEC=2, LORA=True,
        enable_fp_fusion=True, num_warps=K.GEMM_WARPS, num_stages=K.GEMM_STAGES,
    )
    _assert_bit_exact(hb_2, hb_0, "_gate_up_fwd_q4.hb")

    # 2. _down_fwd_q4
    buf_0 = torch.full((plan.rows, h), -777.0, dtype=torch.float32, device=device)
    buf_2 = torch.full((plan.rows, h), -777.0, dtype=torch.float32, device=device)
    K.launch(
        FK._down_fwd_q4,
        (plan.max_tiles, K.cdiv(h, wbn)),
        hb_0, wd_bf16, a2, lora_b_d, plan.w_sorted, plan.dest, buf_0, plan.t_r0, plan.t_r1,
        plan.t_e, plan.rows, h, ni, rank, s, 0, 0, 0, 0, dummy, dummy,
        RP=rp, BM=K.GEMM_BM, BN=wbn, BK=K.GEMM_BK, CODEC=0, LORA=True,
        enable_fp_fusion=True, num_warps=w_warps, num_stages=K.GEMM_STAGES,
    )
    K.launch(
        FK._down_fwd_q4,
        (plan.max_tiles, K.cdiv(h, wbn)),
        hb_0, slab_ptrs, a2, lora_b_d, plan.w_sorted, plan.dest, buf_2, plan.t_r0, plan.t_r1,
        plan.t_e, plan.rows, h, ni, rank, s, d_start, d_pa, d_a2, d_off, code8, code4,
        RP=rp, BM=K.GEMM_BM, BN=wbn, BK=K.GEMM_BK, CODEC=2, LORA=True,
        enable_fp_fusion=True, num_warps=w_warps, num_stages=K.GEMM_STAGES,
    )
    _assert_bit_exact(buf_2, buf_0, "_down_fwd_q4.buf")

    # 3. _mid_bwd_q4
    n_parts = K.cdiv(ni, bn)
    hb_bwd_0 = torch.full((plan.rows, ni), -777.0, dtype=torch.bfloat16, device=device)
    hb_bwd_2 = torch.full((plan.rows, ni), -777.0, dtype=torch.bfloat16, device=device)
    dgu_0 = torch.full((plan.rows, two_i), -777.0, dtype=torch.bfloat16, device=device)
    dgu_2 = torch.full((plan.rows, two_i), -777.0, dtype=torch.bfloat16, device=device)
    dw_part_0 = torch.full((n_parts, plan.rows), -777.0, dtype=torch.float32, device=device)
    dw_part_2 = torch.full((n_parts, plan.rows), -777.0, dtype=torch.float32, device=device)
    K.launch(
        FK._mid_bwd_q4,
        (plan.max_tiles, n_parts),
        x, gy, plan.row_tok, wgu_bf16, wd_bf16, a1, c2, lora_b_gu, lora_a_d, plan.w_sorted,
        hb_bwd_0, dgu_0, dw_part_0, keep_h, pscale, plan.t_r0, plan.t_r1, plan.t_e, plan.rows,
        h, ni, rank, s, 0, 0, 0, 0, 0, 0, 0, 0, dummy, dummy,
        RP=rp, BM=K.GEMM_BM, BN=bn, BK=K.GEMM_BK, CODEC=0, LORA=True, DROP=drop,
        enable_fp_fusion=True, num_warps=K.GEMM_WARPS, num_stages=K.GEMM_STAGES,
    )
    K.launch(
        FK._mid_bwd_q4,
        (plan.max_tiles, n_parts),
        x, gy, plan.row_tok, slab_ptrs, dummy, a1, c2, lora_b_gu, lora_a_d, plan.w_sorted,
        hb_bwd_2, dgu_2, dw_part_2, keep_h, pscale, plan.t_r0, plan.t_r1, plan.t_e, plan.rows,
        h, ni, rank, s, gu_start, d_start, gu_pa, gu_a2, gu_off, d_pa, d_a2, d_off, code8, code4,
        RP=rp, BM=K.GEMM_BM, BN=bn, BK=K.GEMM_BK, CODEC=2, LORA=True, DROP=drop,
        enable_fp_fusion=True, num_warps=K.GEMM_WARPS, num_stages=K.GEMM_STAGES,
    )
    _assert_bit_exact(hb_bwd_2, hb_bwd_0, "_mid_bwd_q4.hb")
    _assert_bit_exact(dgu_2, dgu_0, "_mid_bwd_q4.dgu")
    _assert_bit_exact(dw_part_2, dw_part_0, "_mid_bwd_q4.dw_part")

    # 4. _dx_rows_q4
    dx_0 = torch.full((plan.rows, h), -777.0, dtype=torch.float32, device=device)
    dx_2 = torch.full((plan.rows, h), -777.0, dtype=torch.float32, device=device)
    K.launch(
        FK._dx_rows_q4,
        (plan.max_tiles, K.cdiv(h, wbn)),
        dgu_0, wgu_bf16, c1, lora_a_gu, plan.dest, dx_0, keep_x, pscale, plan.t_r0, plan.t_r1,
        plan.t_e, plan.rows, h, ni, rank, s, 0, 0, 0, 0, dummy, dummy,
        RP=rp, BM=K.GEMM_BM, BN=wbn, BK=K.GEMM_BK, CODEC=0, LORA=True, DROP=drop,
        enable_fp_fusion=True, num_warps=w_warps, num_stages=K.GEMM_STAGES,
    )
    K.launch(
        FK._dx_rows_q4,
        (plan.max_tiles, K.cdiv(h, wbn)),
        dgu_0, slab_ptrs, c1, lora_a_gu, plan.dest, dx_2, keep_x, pscale, plan.t_r0, plan.t_r1,
        plan.t_e, plan.rows, h, ni, rank, s, gu_start, gu_pa, gu_a2, gu_off, code8, code4,
        RP=rp, BM=K.GEMM_BM, BN=wbn, BK=K.GEMM_BK, CODEC=2, LORA=True, DROP=drop,
        enable_fp_fusion=True, num_warps=w_warps, num_stages=K.GEMM_STAGES,
    )
    _assert_bit_exact(dx_2, dx_0, "_dx_rows_q4.buf")


@pytest.mark.parametrize(
    ("tokens", "active_experts", "drop", "seed"),
    [
        # Small row count (< BM), 5 of 8 experts have zero rows
        (5, (0, 3, 6), False, 101),
        # Non-multiple of BM rows, 3 of 8 experts have zero rows
        (37, (0, 1, 2, 5, 7), False, 202),
        # Non-multiple of BM rows, all 8 experts active
        (131, (0, 1, 2, 3, 4, 5, 6, 7), False, 303),
        # Concentrated on 2 experts (multiple full + partial BM tiles, 6 zero-row experts) + dropout
        (64, (1, 4), True, 404),
    ],
)
def test_qwen4_nf4_in_gemm_bit_exact(tokens, active_experts, drop, seed):
    _run_all_four_kernels(
        h=256,
        ni=128,
        num_experts=8,
        top_k=2,
        rank=8,
        tokens=tokens,
        active_experts=active_experts,
        drop=drop,
        seed=seed,
    )


@pytest.mark.parametrize("wbn", [32, 64, 128])
def test_qwen4_nf4_in_gemm_masked_weight_edges(wbn):
    """Exercise masked weight rows/cols (H=192, NI=64: multiples of 64, not 128) and both the
    C <= 64 and C > 64 branches of _load_w_tile_nf4."""
    _run_all_four_kernels(
        h=192,
        ni=64,
        num_experts=8,
        top_k=2,
        rank=8,
        tokens=23,
        active_experts=(0, 2, 5, 7),
        drop=False,
        seed=500 + wbn,
        bn_override=64,
        wbn_override=wbn,
    )


def test_the_run_takes_codec_2_only_where_the_probe_finds_codec_0_bits(monkeypatch):
    """The driver's own check: a small layer's forward and backward through ``experts_forward`` /
    ``experts_backward`` with the experts decoded first and inside the GEMMs give the same bits on
    this card, so a NF4 run takes codec 2; switched off, codec 0."""
    import types

    from poros.moe.qwen4 import fused

    device = torch.device("cuda", torch.cuda.current_device())
    assert fused._nf4_probe(device)
    fused._NF4_IN_GEMM.clear()
    assert fused._nf4_in_gemm()
    monkeypatch.setenv(fused.NF4_ENV, "0")
    assert not fused._nf4_in_gemm()
    from poros.moe.store import MoeExpertStore

    store = MoeExpertStore.__new__(MoeExpertStore)
    store._tensor_offsets = {"gate_up_proj": (0, 10), "down_proj": (10, 20)}
    store._tensor_shapes = {"gate_up_proj": (256, 256), "down_proj": (256, 128)}
    blk = types.SimpleNamespace(store=store, layer_idx=0)
    assert fused._codec_info(blk) == (0, 0, 0)
    monkeypatch.delenv(fused.NF4_ENV)
    assert fused._codec_info(blk) == (2, 0, 10)

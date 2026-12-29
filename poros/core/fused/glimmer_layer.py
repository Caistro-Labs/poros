"""Muse Glimmer's decoder layer as two functions, in fewer kernels than its autograd pieces
(``poros.core.fused.glimmer._glimmer_body``), the same bits.

``forward`` runs a layer without gradients; ``rematerialize`` runs it again with its backward, the
two passes of block-major. Where a kernel reads what the one before it wrote, one kernel does
both: the attention's gate with its LoRA term and the bf16 copy the next GEMM reads, the q, k and
v outputs, a gradient's sum into the LoRA backward after it. At 2,048 tokens a whole [tokens, 6656]
tensor does not stay in the GPU's cache, so each write and read back that goes saves memory
traffic; at a few hundred the launches it saves count. Every element is computed by the same fp32
operations in the same order. The kernels that sum a row (the norms) are the release's own, alone:
joined to anything, Triton deals the row out to the threads otherwise or the assembler rounds a
division otherwise, and the last bit moves."""

from __future__ import annotations

import math
from typing import Any, Callable, List, Optional, Tuple

import torch
import triton
import triton.language as tl
from torch import nn
from torch.autograd.function import once_differentiable

from poros.core.fused import frozen_keep, glimmer, lora
from poros.core.fused import kernels as K
from poros.core.fused.kernels import _lora_sum, _swiglu
from poros.core.fused.launch import launch


@triton.jit
def _lora_out_fwd_qkv(
    base_q, base_k, base_v, a_qkv, b_q, b_k, b_v, out_q, out_k, out_v,
    M, Nq, Nk, Nv, nq, nk, sq, sk, sv,
    R: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, LDA: tl.constexpr = 0,
):
    """Combined ``_lora_out_fwd`` for q, k, v sharing one padded rank ``R``."""
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    om = (pm * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    rr = tl.arange(0, R)
    mm = om < M

    is_v = pn >= nq + nk
    is_k = (pn >= nq) & (pn < nq + nk)
    N_cur = tl.where(is_v, Nv, tl.where(is_k, Nk, Nq))
    pn_loc = tl.where(is_v, pn - nq - nk, tl.where(is_k, pn - nq, pn))
    a_col = tl.where(is_v, 2 * R, tl.where(is_k, R, 0))
    s = tl.where(is_v, sv, tl.where(is_k, sk, sq))

    on = pn_loc * BLOCK_N + tl.arange(0, BLOCK_N)
    mn = on < N_cur
    m2 = mm[:, None] & mn[None, :]
    off = om[:, None] * N_cur.to(tl.int64) + on[None, :]
    at = tl.load(a_qkv + om[:, None] * (3 * R + LDA) + (a_col + rr[None, :]),
                 mask=mm[:, None], other=0.0)
    bt = tl.zeros((R, BLOCK_N), dtype=tl.float32)
    bv = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if is_v:
        bt = tl.load(b_v + on[None, :] * R + rr[:, None], mask=mn[None, :], other=0.0)
        bv = tl.load(base_v + off, mask=m2, other=0.0).to(tl.float32)
    elif is_k:
        bt = tl.load(b_k + on[None, :] * R + rr[:, None], mask=mn[None, :], other=0.0)
        bv = tl.load(base_k + off, mask=m2, other=0.0).to(tl.float32)
    else:
        bt = tl.load(b_q + on[None, :] * R + rr[:, None], mask=mn[None, :], other=0.0)
        bv = tl.load(base_q + off, mask=m2, other=0.0).to(tl.float32)
    y = bv + tl.dot(at, bt, input_precision="ieee") * s
    if is_v:
        tl.store(out_v + off, y, mask=m2)
    elif is_k:
        tl.store(out_k + off, y, mask=m2)
    else:
        tl.store(out_q + off, y, mask=m2)


@triton.jit
def _lora_gate_mul_fwd(
    base, a, b, attn_out, y, yb, M, N, s,
    R: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    WRITE_BF16: tl.constexpr, LDA: tl.constexpr = 0,
):
    """Fused ``attn.gate_proj`` LoRA out + ``attn_out * sigmoid(gate)`` (+ optional bf16 copy)."""
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    om = (pm * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    on = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    rr = tl.arange(0, R)
    mm = om < M
    mn = on < N
    at = tl.load(a + om[:, None] * (R + LDA) + rr[None, :], mask=mm[:, None], other=0.0)
    bt = tl.load(b + on[None, :] * R + rr[:, None], mask=mn[None, :], other=0.0)
    m2 = mm[:, None] & mn[None, :]
    off = om[:, None] * N + on[None, :]
    g = _lora_sum(tl.load(base + off, mask=m2, other=0.0), at, bt, s)
    ov = tl.load(attn_out + off, mask=m2, other=0.0)
    sig = 1.0 / (1.0 + tl.exp(-g))
    yv = ov * sig
    tl.store(y + off, yv, mask=m2)
    if WRITE_BF16:
        tl.store(yb + off, yv.to(yb.dtype.element_ty), mask=m2)


@triton.jit
def _lora_out_bwd_scaled(
    g, a, b, gb, da_part, db_part, M, N, rows_per_split, s_out,
    S, g_sb, g_sh, g_ss,
    R: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    LDA: tl.constexpr = 0, SCALE_OUT: tl.constexpr = False,
    STRIDED_4D: tl.constexpr = False, HEAD_DIM: tl.constexpr = 128,
):
    """``_lora_out_bwd`` with optional exact power-of-two scale and ``[B, H, S, D]`` grad load."""
    pn = tl.program_id(0)
    ps = tl.program_id(1)
    on = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    rr = tl.arange(0, R)
    mn = on < N
    bt = tl.load(b + on[:, None] * R + rr[None, :], mask=mn[:, None], other=0.0)
    db = tl.zeros((BLOCK_N, R), dtype=tl.float32)
    if STRIDED_4D:
        vh = (on // HEAD_DIM).to(tl.int64)
        vd = (on % HEAD_DIM).to(tl.int64)
    start = ps * rows_per_split
    for m0 in range(start, tl.minimum(start + rows_per_split, M), BLOCK_M):
        om = (m0 + tl.arange(0, BLOCK_M)).to(tl.int64)
        mm = om < M
        m2 = mm[:, None] & mn[None, :]
        off = om[:, None] * N + on[None, :]
        if STRIDED_4D:
            vb = om // S
            vs = om % S
            goff = vb[:, None] * g_sb + vh[None, :] * g_sh + vs[:, None] * g_ss + vd[None, :]
            gt = tl.load(g + goff, mask=m2, other=0.0)
        else:
            gt = tl.load(g + off, mask=m2, other=0.0)
        tl.store(gb + off, gt.to(gb.dtype.element_ty), mask=m2)
        da_t = tl.dot(gt, bt, input_precision="ieee")
        if SCALE_OUT:
            da_t = da_t * s_out
        tl.store(da_part + pn.to(tl.int64) * M * R + om[:, None] * R + rr[None, :],
                 da_t, mask=mm[:, None])
        at = tl.load(a + om[:, None] * (R + LDA) + rr[None, :], mask=mm[:, None], other=0.0)
        db += tl.dot(tl.trans(gt), at, input_precision="ieee")
    if SCALE_OUT:
        db = db * s_out
    tl.store(db_part + ps.to(tl.int64) * N * R + on[:, None] * R + rr[None, :],
             db, mask=mn[:, None])


@triton.jit
def _o_add_gate_mul_lora_bwd(
    lora_o, f_o, attn_out, fb_gate, a_gate, b_gate,
    d_attn_out, gb_gate, da_part, db_part,
    M, N, s_gate, s_out, rows_per_split,
    R: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    LDA: tl.constexpr = 0, SCALE_OUT: tl.constexpr = False,
):
    """Fused ``o_proj`` input-grad add + ``GateMul`` backward + ``attn.gate_proj`` LoRA backward."""
    pn = tl.program_id(0)
    ps = tl.program_id(1)
    on = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    rr = tl.arange(0, R)
    mn = on < N
    bt_r = tl.load(b_gate + on[None, :] * R + rr[:, None], mask=mn[None, :], other=0.0)
    bt = tl.trans(bt_r)
    db = tl.zeros((BLOCK_N, R), dtype=tl.float32)
    start = ps * rows_per_split
    for m0 in range(start, tl.minimum(start + rows_per_split, M), BLOCK_M):
        om = (m0 + tl.arange(0, BLOCK_M)).to(tl.int64)
        mm = om < M
        m2 = mm[:, None] & mn[None, :]
        off = om[:, None] * N + on[None, :]
        at = tl.load(a_gate + om[:, None] * (R + LDA) + rr[None, :], mask=mm[:, None], other=0.0)
        gv = _lora_sum(tl.load(fb_gate + off, mask=m2, other=0.0), at, bt_r, s_gate)
        dyv = tl.load(lora_o + off, mask=m2, other=0.0) + tl.load(
            f_o + off, mask=m2, other=0.0).to(tl.float32)
        ov = tl.load(attn_out + off, mask=m2, other=0.0)
        sig = 1.0 / (1.0 + tl.exp(-gv))
        dov = dyv * sig
        dgv = tl.where(m2, dov * ov * (1.0 - sig), 0.0)
        tl.store(d_attn_out + off, dov, mask=m2)
        tl.store(gb_gate + off, dgv.to(gb_gate.dtype.element_ty), mask=m2)
        da_t = tl.dot(dgv, bt, input_precision="ieee")
        if SCALE_OUT:
            da_t = da_t * s_out
        tl.store(da_part + pn.to(tl.int64) * M * R + om[:, None] * R + rr[None, :],
                 da_t, mask=mm[:, None])
        db += tl.dot(tl.trans(dgv), at, input_precision="ieee")
    if SCALE_OUT:
        db = db * s_out
    tl.store(db_part + ps.to(tl.int64) * N * R + on[:, None] * R + rr[None, :],
             db, mask=mn[:, None])


@triton.jit
def _swiglu_bwd_scaled(
    bg, bu, ag, au, wbg, wbu, dzb, dad, wad,
    dgb, dub, dag_part, dau_part, dbg_part, dbu_part, dwad_part,
    M, N, s, sg_out, su_out, rows_per_split,
    R: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    LDA: tl.constexpr = 0, SCALE_G: tl.constexpr = False, SCALE_U: tl.constexpr = False,
):
    """Dropout-free ``_swiglu_bwd`` with optional exact power-of-two gate/up output scales."""
    pn = tl.program_id(0)
    ps = tl.program_id(1)
    on = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    rr = tl.arange(0, R)
    mn = on < N
    wgt = tl.load(wbg + on[None, :] * R + rr[:, None], mask=mn[None, :], other=0.0)
    wut = tl.load(wbu + on[None, :] * R + rr[:, None], mask=mn[None, :], other=0.0)
    wat = tl.load(wad + rr[:, None] * N + on[None, :], mask=mn[None, :], other=0.0)
    dbg = tl.zeros((BLOCK_N, R), dtype=tl.float32)
    dbu = tl.zeros((BLOCK_N, R), dtype=tl.float32)
    dwa = tl.zeros((R, BLOCK_N), dtype=tl.float32)
    start = ps * rows_per_split
    for m0 in range(start, tl.minimum(start + rows_per_split, M), BLOCK_M):
        om = (m0 + tl.arange(0, BLOCK_M)).to(tl.int64)
        mm = om < M
        m2 = mm[:, None] & mn[None, :]
        off = om[:, None] * N + on[None, :]
        agt = tl.load(ag + om[:, None] * (R + LDA) + rr[None, :], mask=mm[:, None], other=0.0)
        aut = tl.load(au + om[:, None] * (R + LDA) + rr[None, :], mask=mm[:, None], other=0.0)
        g = _lora_sum(tl.load(bg + off, mask=m2, other=0.0), agt, wgt, s)
        u = _lora_sum(tl.load(bu + off, mask=m2, other=0.0), aut, wut, s)
        sig, silu, h = _swiglu(g, u)
        dadt = tl.load(dad + om[:, None] * R + rr[None, :], mask=mm[:, None], other=0.0)
        dl = tl.dot(dadt, wat, input_precision="ieee")
        dh = tl.load(dzb + off, mask=m2, other=0.0).to(tl.float32) + dl
        dg = tl.where(m2, dh * u * (sig * (1.0 + g * (1.0 - sig))), 0.0)
        du = tl.where(m2, dh * silu, 0.0)
        tl.store(dgb + off, dg.to(dgb.dtype.element_ty), mask=m2)
        tl.store(dub + off, du.to(dub.dtype.element_ty), mask=m2)
        dag_t = tl.dot(dg, tl.trans(wgt), input_precision="ieee")
        dau_t = tl.dot(du, tl.trans(wut), input_precision="ieee")
        if SCALE_G:
            dag_t = dag_t * sg_out
        if SCALE_U:
            dau_t = dau_t * su_out
        tl.store(dag_part + pn.to(tl.int64) * M * R + om[:, None] * R + rr[None, :],
                 dag_t, mask=mm[:, None])
        tl.store(dau_part + pn.to(tl.int64) * M * R + om[:, None] * R + rr[None, :],
                 dau_t, mask=mm[:, None])
        dbg += tl.dot(tl.trans(dg), agt, input_precision="ieee")
        dbu += tl.dot(tl.trans(du), aut, input_precision="ieee")
        dwa += tl.dot(tl.trans(dadt), tl.where(m2, h, 0.0), input_precision="ieee")
    if SCALE_G:
        dbg = dbg * sg_out
    if SCALE_U:
        dbu = dbu * su_out
    ps64 = ps.to(tl.int64)
    tl.store(dbg_part + ps64 * N * R + on[:, None] * R + rr[None, :], dbg, mask=mn[:, None])
    tl.store(dbu_part + ps64 * N * R + on[:, None] * R + rr[None, :], dbu, mask=mn[:, None])
    tl.store(dwad_part + ps64 * R * N + rr[:, None] * N + on[None, :], dwa, mask=mn[None, :])


def _scale_mode(s: float) -> Tuple[bool, bool]:
    """Return ``(scale_in_kernel, scale_on_host)`` for a LoRA scale ``s``."""
    if s == 1.0:
        return False, False
    if s > 0.0 and math.isfinite(s) and math.frexp(s)[0] == 0.5:
        return True, False
    return False, True


def _sum0(part: torch.Tensor) -> torch.Tensor:
    return part[0] if part.shape[0] == 1 else part.sum(0)


def _lins(layer: nn.Module) -> Tuple[lora.Lin, ...]:
    import poros.core.fused as fused

    attn, mlp = layer.self_attn, layer.mlp
    mods = (attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj, attn.o_proj,
            mlp.gate_proj, mlp.up_proj, mlp.down_proj)
    return tuple(lora.Lin(m, fused._adapter(m)) for m in mods)


def _kept_mm(
    mod: nn.Module, x2: torch.Tensor, make_a: Callable[[], torch.Tensor], M: int,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """``x2 @ A^T`` via ``frozen_keep`` on ``mod``; also returns ``A`` when built."""
    a = frozen_keep.take(mod, M)
    if a is not None:
        return a, None
    A = make_a()
    dst = frozen_keep.dest(mod, M)
    if dst is not None and dst.is_contiguous() and dst.data_ptr() % 16 == 0:
        torch.mm(x2, A.t(), out=dst)
        return dst, A
    a = x2 @ A.t()
    if dst is not None:
        dst.copy_(a)
    return a, A


def _norm(norm: nn.Module, x: torch.Tensor, res: Optional[torch.Tensor] = None
          ) -> Tuple[torch.Tensor, torch.Tensor]:
    """The zero-centred RMSNorm of ``x`` [M, H] (plus ``res``), and its row scales."""
    M, H = x.shape
    y, rstd = torch.empty_like(x), torch.empty(M, dtype=torch.float32, device=x.device)
    block = 1 << (H - 1).bit_length()
    kernel, given = ((K._rmsnorm_fwd, (x,)) if res is None
                     else (glimmer._rmsnorm_residual_fwd, (x, res)))
    launch(kernel, (M,), *given, norm.weight.contiguous(), y, rstd, H, float(norm.eps),
           BLOCK=block, ONE=True, enable_fp_fusion=True, num_warps=glimmer._norm_warps(block))
    return y, rstd


def _norm_bwd(norm: nn.Module, dy: torch.Tensor, x: torch.Tensor, rstd: torch.Tensor
              ) -> torch.Tensor:
    """The gradient of ``_norm``'s input ``x`` from its output's ``dy``."""
    M, H = x.shape
    dx = torch.empty_like(x)
    block = 1 << (H - 1).bit_length()
    launch(K._rmsnorm_bwd, (M,), dy, x, norm.weight.contiguous(), rstd, dx, H,
           BLOCK=block, ONE=True, enable_fp_fusion=True, num_warps=glimmer._norm_warps(block))
    return dx


def _frozen_or_kept(
    lin: lora.Lin, kept: Optional[torch.Tensor], xb: Optional[torch.Tensor], M: int,
) -> torch.Tensor:
    if kept is not None:
        return kept
    return lora._frozen(lin, xb, None, frozen_keep.dest(lin.base, M))


def _qkv_out_fwd(
    fb_q: torch.Tensor, fb_k: torch.Tensor, fb_v: torch.Tensor,
    a_qkv: torch.Tensor, q: lora.Lin, k: lora.Lin, v: lora.Lin,
    Bq: torch.Tensor, Bk: torch.Tensor, Bv: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    M = fb_q.shape[0]
    dev = fb_q.device
    if q.rp == k.rp == v.rp:
        rp = q.rp
        bm, bn, warps = K.tiles(rp).out_fwd
        nq, nk, nv = K.cdiv(q.N, bn), K.cdiv(k.N, bn), K.cdiv(v.N, bn)
        q2 = torch.empty(M, q.N, dtype=torch.float32, device=dev)
        k2 = torch.empty(M, k.N, dtype=torch.float32, device=dev)
        v2 = torch.empty(M, v.N, dtype=torch.float32, device=dev)
        launch(
            _lora_out_fwd_qkv, (K.cdiv(M, bm), nq + nk + nv),
            fb_q, fb_k, fb_v, a_qkv, Bq, Bk, Bv, q2, k2, v2,
            M, q.N, k.N, v.N, nq, nk, q.s, k.s, v.s,
            R=rp, BLOCK_M=bm, BLOCK_N=bn, LDA=lora._lda(a_qkv),
            enable_fp_fusion=True, num_warps=warps,
        )
        return q2, k2, v2
    q2 = lora._out_fwd(K, fb_q, a_qkv[:, :q.rp], Bq, q.s)
    k2 = lora._out_fwd(K, fb_k, a_qkv[:, q.rp:q.rp + k.rp], Bk, k.s)
    v2 = lora._out_fwd(K, fb_v, a_qkv[:, q.rp + k.rp:], Bv, v.s)
    return q2, k2, v2


def _out_bwd_scaled(
    g: torch.Tensor, a: torch.Tensor, Bp: torch.Tensor, s: float, dtype: torch.dtype,
    strided_4d: Optional[Tuple[int, int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    M, rp = a.shape
    N = Bp.shape[0]
    dev = a.device
    t = K.tiles(rp)
    bm, bn, warps, stages = t.out_bwd
    in_kernel, on_host = _scale_mode(s)
    lda = lora._lda(a)
    gb = torch.empty(M, N, dtype=dtype, device=dev)

    if not t.chunk:
        if strided_4d is not None:
            S, head_dim = strided_4d
            g_arg = g if g.stride(-1) == 1 else g.contiguous()
            g_sb, g_sh, g_ss = int(g_arg.stride(0)), int(g_arg.stride(1)), int(g_arg.stride(2))
            strided = True
        else:
            S, head_dim, g_sb, g_sh, g_ss, strided = 1, 128, 0, 0, 0, False
            g_arg = g
        nt, ns, rows = K.splits(M, N, bm, bn)
        da = torch.empty(nt, M, rp, dtype=torch.float32, device=dev)
        db = torch.empty(ns, N, rp, dtype=torch.float32, device=dev)
        launch(
            _lora_out_bwd_scaled, (nt, ns),
            g_arg, a, Bp, gb, da, db, M, N, rows, s,
            S, g_sb, g_sh, g_ss,
            R=rp, BLOCK_M=bm, BLOCK_N=bn, LDA=lda,
            SCALE_OUT=in_kernel, STRIDED_4D=strided, HEAD_DIM=head_dim,
            enable_fp_fusion=True, num_warps=warps, num_stages=stages,
        )
        da_out, db_out = _sum0(da), _sum0(db)
        if on_host:
            da_out.mul_(s)
            db_out.mul_(s)
        return gb, da_out, db_out

    g_arg = g.transpose(1, 2).reshape(M, N).contiguous() if strided_4d is not None else g
    da_rows = torch.empty(M, rp, dtype=torch.float32, device=dev)
    db_sum: Optional[torch.Tensor] = None
    step = K.row_chunk(t, M, K.cdiv(N, bn), rp, bm)
    for m0 in range(0, M, step):
        m1 = min(M, m0 + step)
        mc = m1 - m0
        nt, ns, rows = K.splits(mc, N, bm, bn)
        da = torch.empty(nt, mc, rp, dtype=torch.float32, device=dev)
        db = torch.empty(ns, N, rp, dtype=torch.float32, device=dev)
        launch(
            _lora_out_bwd_scaled, (nt, ns),
            g_arg[m0:m1], a[m0:m1], Bp, gb[m0:m1], da, db, mc, N, rows, s,
            1, 0, 0, 0,
            R=rp, BLOCK_M=bm, BLOCK_N=bn, LDA=lda,
            SCALE_OUT=in_kernel, STRIDED_4D=False, HEAD_DIM=128,
            enable_fp_fusion=True, num_warps=warps, num_stages=stages,
        )
        torch.sum(da, 0, out=da_rows[m0:m1])
        db_chunk = _sum0(db)
        db_sum = db_chunk if db_sum is None else db_sum.add_(db_chunk)
        del da, db, db_chunk
    if on_host:
        da_rows.mul_(s)
        db_sum.mul_(s)
    return gb, da_rows, db_sum


def _o_add_gate_bwd(
    lora_o: torch.Tensor, f_o: torch.Tensor, attn_out: torch.Tensor,
    fb_gate: torch.Tensor, a_gate: torch.Tensor, B_gate: torch.Tensor,
    s: float, dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    M, N = lora_o.shape
    rp = a_gate.shape[1]
    dev = lora_o.device
    t = K.tiles(rp)
    bm, bn, warps, stages = t.out_bwd
    in_kernel, on_host = _scale_mode(s)
    lda = lora._lda(a_gate)
    d_attn_out = lora_o  # disjoint tiles read lora_o before storing d_attn_out
    gb_gate = torch.empty(M, N, dtype=dtype, device=dev)

    if not t.chunk:
        nt, ns, rows = K.splits(M, N, bm, bn)
        da = torch.empty(nt, M, rp, dtype=torch.float32, device=dev)
        db = torch.empty(ns, N, rp, dtype=torch.float32, device=dev)
        launch(
            _o_add_gate_mul_lora_bwd, (nt, ns),
            lora_o, f_o, attn_out, fb_gate, a_gate, B_gate,
            d_attn_out, gb_gate, da, db,
            M, N, s, s, rows,
            R=rp, BLOCK_M=bm, BLOCK_N=bn, LDA=lda, SCALE_OUT=in_kernel,
            enable_fp_fusion=True, num_warps=warps, num_stages=stages,
        )
        da_out, db_out = _sum0(da), _sum0(db)
        if on_host:
            da_out.mul_(s)
            db_out.mul_(s)
        return d_attn_out, gb_gate, da_out, db_out

    da_rows = torch.empty(M, rp, dtype=torch.float32, device=dev)
    db_sum: Optional[torch.Tensor] = None
    step = K.row_chunk(t, M, K.cdiv(N, bn), rp, bm)
    for m0 in range(0, M, step):
        m1 = min(M, m0 + step)
        mc = m1 - m0
        nt, ns, rows = K.splits(mc, N, bm, bn)
        da = torch.empty(nt, mc, rp, dtype=torch.float32, device=dev)
        db = torch.empty(ns, N, rp, dtype=torch.float32, device=dev)
        r = slice(m0, m1)
        launch(
            _o_add_gate_mul_lora_bwd, (nt, ns),
            lora_o[r], f_o[r], attn_out[r], fb_gate[r], a_gate[r], B_gate,
            d_attn_out[r], gb_gate[r], da, db,
            mc, N, s, s, rows,
            R=rp, BLOCK_M=bm, BLOCK_N=bn, LDA=lda, SCALE_OUT=in_kernel,
            enable_fp_fusion=True, num_warps=warps, num_stages=stages,
        )
        torch.sum(da, 0, out=da_rows[r])
        db_chunk = _sum0(db)
        db_sum = db_chunk if db_sum is None else db_sum.add_(db_chunk)
        del da, db, db_chunk
    if on_host:
        da_rows.mul_(s)
        db_sum.mul_(s)
    return d_attn_out, gb_gate, da_rows, db_sum


def _swiglu_bwd_run(
    bg: torch.Tensor, bu: torch.Tensor, ag: torch.Tensor, au: torch.Tensor,
    Bg: torch.Tensor, Bu: torch.Tensor, dzb: torch.Tensor, dad: torch.Tensor, Ad: torch.Tensor,
    sg: float, su: float, dtype: torch.dtype,
) -> Tuple[torch.Tensor, ...]:
    M, N = bg.shape
    rp = ag.shape[1]
    dev = bg.device
    f32 = torch.float32
    lda = lora._lda(ag)
    t = K.tiles(rp)
    bm, bn, warps, stages = t.swiglu_bwd
    in_g, host_g = _scale_mode(sg)
    in_u, host_u = _scale_mode(su)
    dgb = torch.empty(M, N, dtype=dtype, device=dev)
    dub = torch.empty(M, N, dtype=dtype, device=dev)

    def _run(m0: int, m1: int) -> Tuple[torch.Tensor, ...]:
        mc = m1 - m0
        nt, ns, rows = K.splits(mc, N, bm, bn)
        parts = (
            torch.empty(nt, mc, rp, dtype=f32, device=dev),
            torch.empty(nt, mc, rp, dtype=f32, device=dev),
            torch.empty(ns, N, rp, dtype=f32, device=dev),
            torch.empty(ns, N, rp, dtype=f32, device=dev),
            torch.empty(ns, rp, N, dtype=f32, device=dev),
        )
        r = slice(m0, m1)
        launch(
            _swiglu_bwd_scaled, (nt, ns),
            bg[r], bu[r], ag[r], au[r], Bg, Bu, dzb[r], dad[r], Ad,
            dgb[r], dub[r], *parts, mc, N, sg, sg, su, rows,
            R=rp, BLOCK_M=bm, BLOCK_N=bn, LDA=lda, SCALE_G=in_g, SCALE_U=in_u,
            enable_fp_fusion=True, num_warps=warps, num_stages=stages,
        )
        return parts

    if not t.chunk:
        pg, pu, pbg, pbu, pwa = _run(0, M)
        dag, dau = _sum0(pg), _sum0(pu)
        dbg, dbu, dwa = _sum0(pbg), _sum0(pbu), _sum0(pwa)
    else:
        dag = torch.empty(M, rp, dtype=f32, device=dev)
        dau = torch.empty(M, rp, dtype=f32, device=dev)
        dbg = dbu = dwa = None
        step = K.row_chunk(t, M, K.cdiv(N, bn), rp, bm)
        for m0 in range(0, M, step):
            m1 = min(M, m0 + step)
            pg, pu, pbg, pbu, pwa = _run(m0, m1)
            torch.sum(pg, 0, out=dag[m0:m1])
            torch.sum(pu, 0, out=dau[m0:m1])
            sbg, sbu, swa = _sum0(pbg), _sum0(pbu), _sum0(pwa)
            if dbg is None:
                dbg, dbu, dwa = sbg, sbu, swa
            else:
                dbg.add_(sbg)
                dbu.add_(sbu)
                dwa.add_(swa)
            del pg, pu, pbg, pbu, pwa, sbg, sbu, swa
    if host_g:
        dag.mul_(sg)
        dbg.mul_(sg)
    if host_u:
        dau.mul_(su)
        dbu.mul_(su)
    return dgb, dub, dag, dau, dbg, dbu, dwa


def forward(
    layer: nn.Module,
    x: torch.Tensor,
    cos: Optional[torch.Tensor],
    sin: Optional[torch.Tensor],
    seg: Optional[Tuple[int, ...]] = None,
) -> torch.Tensor:
    """The layer without gradients on ``x`` [B, S, H] (``seg``: the attention within each of those
    lengths of S)."""
    B, S, H = x.shape
    M = B * S
    lins = _lins(layer)
    attn = layer.self_attn
    head_dim = attn.head_dim
    Hkv = attn.k_proj.base_layer.out_features // head_dim

    q, k, v, agate, o, mgate, mup, mdown = lins
    dtype = q.base.compute_dtype
    dev = x.device
    Hq = q.N // head_dim
    half = head_dim // 2
    block_half = 1 << (half - 1).bit_length()

    with torch.no_grad():
        x2 = x.reshape(M, H).contiguous()

        fq_kept = frozen_keep.take(q.base, M)
        fk_kept = frozen_keep.take(k.base, M)
        fv_kept = frozen_keep.take(v.base, M)
        fg_kept = frozen_keep.take(agate.base, M)
        need_h0b = any(t is None for t in (fq_kept, fk_kept, fv_kept, fg_kept))

        h0, _ = _norm(layer.input_layernorm, x2)
        h0_bf16 = h0.to(dtype) if need_h0b else None

        a_qkv, _ = _kept_mm(q.mod, h0, lambda: lora._stacked_a([q, k, v]), M)
        a_gate, _ = _kept_mm(agate.mod, h0, lambda: lora._pad_a(agate.A, agate.rp), M)
        del h0

        fb_q = _frozen_or_kept(q, fq_kept, h0_bf16, M)
        fb_k = _frozen_or_kept(k, fk_kept, h0_bf16, M)
        fb_v = _frozen_or_kept(v, fv_kept, h0_bf16, M)
        fb_gate = _frozen_or_kept(agate, fg_kept, h0_bf16, M)
        del h0_bf16, fq_kept, fk_kept, fv_kept, fg_kept

        Bq = lora._pad_b(q.B, q.rp)
        Bk = lora._pad_b(k.B, k.rp)
        Bv = lora._pad_b(v.B, v.rp)
        q2, k2, v2 = _qkv_out_fwd(fb_q, fb_k, fb_v, a_qkv, q, k, v, Bq, Bk, Bv)
        del fb_q, fb_k, fb_v, a_qkv, Bq, Bk, Bv

        has_rope = cos is not None
        cos_c = cos.contiguous() if has_rope else q2
        sin_c = sin.contiguous() if has_rope else q2
        bc = int(cos_c.shape[0]) if has_rope else 1
        q_rot = torch.empty((B, Hq, S, head_dim), dtype=torch.float32, device=dev)
        k_rot = torch.empty((B, Hkv, S, head_dim), dtype=torch.float32, device=dev)
        rstd_qk = torch.empty(M * (Hq + Hkv), dtype=torch.float32, device=dev)
        launch(
            glimmer._qk_norm_rope_fwd, (M * (Hq + Hkv),),
            q2, k2, cos_c, sin_c, q_rot, k_rot, rstd_qk,
            S, bc, Hq, Hkv, float(attn.qk_scale_factor), float(attn.qk_norm.eps),
            HALF=half, BLOCK_HALF=block_half, HAS_ROPE=has_rope,
            enable_fp_fusion=True, num_warps=glimmer._qk_warps(block_half),
        )
        del q2, k2, rstd_qk, cos_c, sin_c

        v_rot = v2.reshape(B, S, Hkv, head_dim).transpose(1, 2)
        attn_out = glimmer._attention(attn, q_rot, k_rot, v_rot, seg).contiguous()
        del q_rot, k_rot, v_rot, v2

        fo_kept = frozen_keep.take(o.base, M)
        need_gb = fo_kept is None
        gated = torch.empty(M, agate.N, dtype=torch.float32, device=dev)
        gated_bf16 = torch.empty(M, agate.N, dtype=dtype, device=dev) if need_gb else None
        bm_g, bn_g, warps_g = K.tiles(agate.rp).out_fwd
        Bg_attn = lora._pad_b(agate.B, agate.rp)
        launch(
            _lora_gate_mul_fwd, (K.cdiv(M, bm_g), K.cdiv(agate.N, bn_g)),
            fb_gate, a_gate, Bg_attn, attn_out.view(M, agate.N),
            gated, gated_bf16 if need_gb else gated, M, agate.N, agate.s,
            R=agate.rp, BLOCK_M=bm_g, BLOCK_N=bn_g, WRITE_BF16=need_gb, LDA=lora._lda(a_gate),
            enable_fp_fusion=True, num_warps=warps_g,
        )
        del fb_gate, a_gate, Bg_attn, attn_out

        a_o, _ = _kept_mm(o.mod, gated, lambda: lora._pad_a(o.A, o.rp), M)
        del gated
        fb_o = _frozen_or_kept(o, fo_kept, gated_bf16, M)
        del gated_bf16, fo_kept
        Bo = lora._pad_b(o.B, o.rp)
        o_out = lora._out_fwd(K, fb_o, a_o, Bo, o.s)
        del fb_o, a_o, Bo

        fmg_kept = frozen_keep.take(mgate.base, M)
        fmu_kept = frozen_keep.take(mup.base, M)
        need_h2b = fmg_kept is None or fmu_kept is None
        h1, _ = _norm(layer.post_attention_layernorm, o_out, x2)
        h2, _ = _norm(layer.pre_feedforward_layernorm, h1)
        h2_bf16 = h2.to(dtype) if need_h2b else None
        del o_out

        a_gu, _ = _kept_mm(mgate.mod, h2, lambda: lora._stacked_a([mgate, mup]), M)
        del h2
        bg = _frozen_or_kept(mgate, fmg_kept, h2_bf16, M)
        bu = _frozen_or_kept(mup, fmu_kept, h2_bf16, M)
        del h2_bf16, fmg_kept, fmu_kept

        rp_m = mgate.rp
        fmd_kept = frozen_keep.take(mdown.base, M)
        ad = None if fmd_kept is None else frozen_keep.take(mdown.mod, M)
        if ad is None:
            hb = torch.empty(M, mgate.N, dtype=dtype, device=dev)
            Bg_m, Bu_m = lora._pad_b(mgate.B, rp_m), lora._pad_b(mup.B, rp_m)
            Ad = lora._pad_a(mdown.A, rp_m)
            ad = lora.swiglu_fwd(K, bg, bu, a_gu[:, :rp_m], a_gu[:, rp_m:],
                                 Bg_m, Bu_m, Ad, mgate.s, hb, Ad)
            del bg, bu, a_gu, Bg_m, Bu_m, Ad
            if fmd_kept is None:
                frozen_keep.put(mdown.mod, ad)
            fb_down = _frozen_or_kept(mdown, fmd_kept, hb, M)
            del hb, fmd_kept
        else:
            del bg, bu, a_gu
            fb_down = fmd_kept
            del fmd_kept

        Bd = lora._pad_b(mdown.B, rp_m)
        mlp_out = lora._out_fwd(K, fb_down, ad, Bd, mdown.s)
        del fb_down, ad, Bd

        y, rstd = _norm(layer.post_feedforward_layernorm, mlp_out, h1)
        frozen_keep.put(layer.post_feedforward_layernorm, rstd.view(-1, 1))
        return y.view(B, S, H)


def rematerialize(
    layer: nn.Module,
    x: torch.Tensor,
    cos: Optional[torch.Tensor],
    sin: Optional[torch.Tensor],
    grad_out: torch.Tensor,
    seg: Optional[Tuple[int, ...]] = None,
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """The layer again and its backward, on ``x`` [B, S, H] (``seg`` as in ``forward``) and the
    gradient of its output: the input's gradient and the 16 LoRA weights' (q, k, v, the attention
    gate, o, the MLP's gate, up and down; A then B each)."""
    B, S, H = x.shape
    M = B * S
    lins = _lins(layer)

    q, k, v, agate, o, mgate, mup, mdown = lins
    attn = layer.self_attn
    head_dim = attn.head_dim
    Hq = q.N // head_dim
    Hkv = k.N // head_dim
    dtype = q.base.compute_dtype
    dev = x.device
    half = head_dim // 2
    block_half = 1 << (half - 1).bit_length()

    with torch.no_grad():
        x2 = x.reshape(M, H).contiguous()
        grad_out2 = grad_out.reshape(M, H).contiguous()

        # --- Forward half ---
        fq_kept = frozen_keep.take(q.base, M)
        fk_kept = frozen_keep.take(k.base, M)
        fv_kept = frozen_keep.take(v.base, M)
        fg_kept = frozen_keep.take(agate.base, M)
        need_h0b = any(t is None for t in (fq_kept, fk_kept, fv_kept, fg_kept))

        h0, rstd_in = _norm(layer.input_layernorm, x2)
        h0_bf16 = h0.to(dtype) if need_h0b else None

        a_qkv, A_qkv = _kept_mm(q.mod, h0, lambda: lora._stacked_a([q, k, v]), M)
        a_gate, A_gate = _kept_mm(agate.mod, h0, lambda: lora._pad_a(agate.A, agate.rp), M)

        fb_q = _frozen_or_kept(q, fq_kept, h0_bf16, M)
        fb_k = _frozen_or_kept(k, fk_kept, h0_bf16, M)
        fb_v = _frozen_or_kept(v, fv_kept, h0_bf16, M)
        fb_gate = _frozen_or_kept(agate, fg_kept, h0_bf16, M)
        del h0_bf16, fq_kept, fk_kept, fv_kept, fg_kept

        Bq = lora._pad_b(q.B, q.rp)
        Bk = lora._pad_b(k.B, k.rp)
        Bv = lora._pad_b(v.B, v.rp)
        q2, k2, v2 = _qkv_out_fwd(fb_q, fb_k, fb_v, a_qkv, q, k, v, Bq, Bk, Bv)
        del fb_q, fb_k, fb_v

        has_rope = cos is not None
        cos_c = cos.contiguous() if has_rope else None
        sin_c = sin.contiguous() if has_rope else None
        bc = int(cos_c.shape[0]) if has_rope else 1
        q_rot = torch.empty((B, Hq, S, head_dim), dtype=torch.float32, device=dev)
        k_rot = torch.empty((B, Hkv, S, head_dim), dtype=torch.float32, device=dev)
        rstd_qk = torch.empty(M * (Hq + Hkv), dtype=torch.float32, device=dev)
        launch(
            glimmer._qk_norm_rope_fwd, (M * (Hq + Hkv),),
            q2, k2, cos_c if has_rope else q2, sin_c if has_rope else q2,
            q_rot, k_rot, rstd_qk,
            S, bc, Hq, Hkv, float(attn.qk_scale_factor), float(attn.qk_norm.eps),
            HALF=half, BLOCK_HALF=block_half, HAS_ROPE=has_rope,
            enable_fp_fusion=True, num_warps=glimmer._qk_warps(block_half),
        )

        # Single-node autograd island for attn32 so rematerialize handles every attn32 mode.
        q_leaf = q_rot.detach().requires_grad_(True)
        k_leaf = k_rot.detach().requires_grad_(True)
        v_leaf = v2.reshape(B, S, Hkv, head_dim).transpose(1, 2).detach().requires_grad_(True)
        del q_rot, k_rot, v2
        with torch.enable_grad():
            attn_out_g = glimmer._attention(attn, q_leaf, k_leaf, v_leaf, seg)
        attn_out = attn_out_g.detach().contiguous()

        fo_kept = frozen_keep.take(o.base, M)
        need_gb = fo_kept is None
        gated = torch.empty(M, agate.N, dtype=torch.float32, device=dev)
        gated_bf16 = torch.empty(M, agate.N, dtype=dtype, device=dev) if need_gb else None
        bm_g, bn_g, warps_g = K.tiles(agate.rp).out_fwd
        B_gate = lora._pad_b(agate.B, agate.rp)
        launch(
            _lora_gate_mul_fwd, (K.cdiv(M, bm_g), K.cdiv(agate.N, bn_g)),
            fb_gate, a_gate, B_gate, attn_out.view(M, agate.N),
            gated, gated_bf16 if need_gb else gated, M, agate.N, agate.s,
            R=agate.rp, BLOCK_M=bm_g, BLOCK_N=bn_g, WRITE_BF16=need_gb, LDA=lora._lda(a_gate),
            enable_fp_fusion=True, num_warps=warps_g,
        )

        a_o, A_o = _kept_mm(o.mod, gated, lambda: lora._pad_a(o.A, o.rp), M)
        fb_o = _frozen_or_kept(o, fo_kept, gated_bf16, M)
        del gated_bf16, fo_kept
        Bo = lora._pad_b(o.B, o.rp)
        o_out = lora._out_fwd(K, fb_o, a_o, Bo, o.s)
        del fb_o

        fmg_kept = frozen_keep.take(mgate.base, M)
        fmu_kept = frozen_keep.take(mup.base, M)
        need_h2b = fmg_kept is None or fmu_kept is None
        h1, rstd_pa = _norm(layer.post_attention_layernorm, o_out, x2)
        h2, rstd_pre = _norm(layer.pre_feedforward_layernorm, h1)
        h2_bf16 = h2.to(dtype) if need_h2b else None

        a_gu, A_gu = _kept_mm(mgate.mod, h2, lambda: lora._stacked_a([mgate, mup]), M)
        bg = _frozen_or_kept(mgate, fmg_kept, h2_bf16, M)
        bu = _frozen_or_kept(mup, fmu_kept, h2_bf16, M)
        del h2_bf16, fmg_kept, fmu_kept

        rp_m = mgate.rp
        Bg_m = lora._pad_b(mgate.B, rp_m)
        Bu_m = lora._pad_b(mup.B, rp_m)
        Ad = lora._pad_a(mdown.A, rp_m)
        fmd_kept = frozen_keep.take(mdown.base, M)
        ad = None if fmd_kept is None else frozen_keep.take(mdown.mod, M)
        if ad is None:
            hb = torch.empty(M, mgate.N, dtype=dtype, device=dev)
            ad = lora.swiglu_fwd(K, bg, bu, a_gu[:, :rp_m], a_gu[:, rp_m:],
                                 Bg_m, Bu_m, Ad, mgate.s, hb, Ad)
            if fmd_kept is None:
                frozen_keep.put(mdown.mod, ad)
            fb_down = _frozen_or_kept(mdown, fmd_kept, hb, M)
            del hb, fmd_kept
        else:
            fb_down = fmd_kept
            del fmd_kept

        Bd = lora._pad_b(mdown.B, rp_m)
        mlp_out = lora._out_fwd(K, fb_down, ad, Bd, mdown.s)
        del fb_down

        # --- Backward half ---
        pf = layer.post_feedforward_layernorm
        rstd_pf = frozen_keep.take(pf, M)
        if rstd_pf is None:
            rstd_pf = _norm(pf, mlp_out, h1)[1]
        d_mlp_out = _norm_bwd(pf, grad_out2, mlp_out, rstd_pf.reshape(-1).contiguous())
        del mlp_out, rstd_pf

        gbd, dad, dbd = _out_bwd_scaled(d_mlp_out, ad, Bd, mdown.s, dtype)
        del d_mlp_out, ad, Bd
        dB_md = dbd[:, :mdown.r].contiguous()
        del dbd
        dzb = lora._frozen_grad(mdown, gbd)
        del gbd

        dgb, dub, dag, dau, dBg, dBu, dAd = _swiglu_bwd_run(
            bg, bu, a_gu[:, :rp_m], a_gu[:, rp_m:], Bg_m, Bu_m, dzb, dad, Ad,
            mgate.s, mup.s, dtype,
        )
        del bg, bu, a_gu, Bg_m, Bu_m, dzb, dad, Ad
        dB_mg = dBg[:, :mgate.r].contiguous()
        dB_mu = dBu[:, :mup.r].contiguous()
        dA_md = lora._grad_rows(dAd, 0, mdown.r, rp_m)
        del dBg, dBu, dAd

        fg = lora._frozen_grad(mgate, dgb)
        del dgb
        fu = lora._frozen_grad(mup, dub)
        del dub
        if mgate.r < rp_m:
            dag = lora._pad_cols(dag[:, :mgate.r], rp_m)
        if mup.r < rp_m:
            dau = lora._pad_cols(dau[:, :mup.r], rp_m)
        da_gu = torch.cat([dag, dau], 1)
        del dag, dau
        dA_gu = da_gu.t() @ h2
        del h2
        dA_mg = lora._grad_rows(dA_gu, 0, mgate.r, rp_m)
        dA_mu = lora._grad_rows(dA_gu, rp_m, mup.r, rp_m)
        del dA_gu
        if A_gu is None:
            A_gu = lora._stacked_a([mgate, mup])
        dgu = lora._grad_in(K, [fg, fu], da_gu, A_gu)
        del da_gu, A_gu, fg, fu

        d_res0 = _norm_bwd(layer.pre_feedforward_layernorm, dgu, h1, rstd_pre).add_(grad_out2)
        del dgu, h1, rstd_pre, grad_out2
        d_o_out = _norm_bwd(layer.post_attention_layernorm, d_res0, o_out, rstd_pa)
        del o_out, rstd_pa

        gbo, da_o, db_o = _out_bwd_scaled(d_o_out, a_o, Bo, o.s, dtype)
        del d_o_out, a_o, Bo
        dB_o = db_o[:, :o.r].contiguous()
        del db_o
        f_o = lora._frozen_grad(o, gbo)
        del gbo
        dA_o_all = da_o.t() @ gated
        del gated
        dA_o = lora._grad_rows(dA_o_all, 0, o.r, o.rp)
        del dA_o_all
        if A_o is None:
            A_o = lora._pad_a(o.A, o.rp)
        lora_o = da_o @ A_o
        del da_o, A_o

        d_attn_out, gb_gate, da_gate, db_gate = _o_add_gate_bwd(
            lora_o, f_o, attn_out.view(M, agate.N), fb_gate, a_gate, B_gate, agate.s, dtype,
        )
        del lora_o, f_o, attn_out, fb_gate, a_gate, B_gate
        dB_gate = db_gate[:, :agate.r].contiguous()
        del db_gate

        dq, dk, dv = torch.autograd.grad(
            attn_out_g, (q_leaf, k_leaf, v_leaf), d_attn_out.view(B, S, Hq, head_dim),
        )
        del attn_out_g, q_leaf, k_leaf, v_leaf, d_attn_out

        if dq.stride(-1) != 1:
            dq = dq.contiguous()
        if dk.stride(-1) != 1:
            dk = dk.contiguous()
        dq_in = torch.empty_like(q2)
        dk_in = torch.empty_like(k2)
        launch(
            glimmer._qk_norm_rope_bwd, (M * (Hq + Hkv),),
            dq, dk, q2, k2,
            cos_c if has_rope else q2, sin_c if has_rope else q2,
            rstd_qk, dq_in, dk_in,
            dq.stride(0), dq.stride(1), dq.stride(2),
            dk.stride(0), dk.stride(1), dk.stride(2),
            S, bc, Hq, Hkv, float(attn.qk_scale_factor),
            HALF=half, BLOCK_HALF=block_half, HAS_ROPE=has_rope,
            enable_fp_fusion=True, num_warps=glimmer._qk_warps(block_half),
        )
        del dq, dk, q2, k2, rstd_qk, cos_c, sin_c

        gb_q, da_q, db_q = _out_bwd_scaled(dq_in, a_qkv[:, :q.rp], Bq, q.s, dtype)
        del dq_in, Bq
        dB_q = db_q[:, :q.r].contiguous()
        del db_q
        f_q = lora._frozen_grad(q, gb_q)
        del gb_q

        gb_k, da_k, db_k = _out_bwd_scaled(
            dk_in, a_qkv[:, q.rp:q.rp + k.rp], Bk, k.s, dtype,
        )
        del dk_in, Bk
        dB_k = db_k[:, :k.r].contiguous()
        del db_k
        f_k = lora._frozen_grad(k, gb_k)
        del gb_k

        gb_v, da_v, db_v = _out_bwd_scaled(
            dv, a_qkv[:, q.rp + k.rp:], Bv, v.s, dtype, strided_4d=(S, head_dim),
        )
        del dv, Bv, a_qkv
        dB_v = db_v[:, :v.r].contiguous()
        del db_v
        f_v = lora._frozen_grad(v, gb_v)
        del gb_v

        f_gate = lora._frozen_grad(agate, gb_gate)
        del gb_gate

        da_qkv = torch.cat([da_q, da_k, da_v], 1)
        del da_q, da_k, da_v
        dA_qkv = da_qkv.t() @ h0
        dA_q = lora._grad_rows(dA_qkv, 0, q.r, q.rp)
        dA_k = lora._grad_rows(dA_qkv, q.rp, k.r, k.rp)
        dA_v = lora._grad_rows(dA_qkv, q.rp + k.rp, v.r, v.rp)
        del dA_qkv
        dA_gate_all = da_gate.t() @ h0
        del h0
        dA_gate = lora._grad_rows(dA_gate_all, 0, agate.r, agate.rp)
        del dA_gate_all

        if A_qkv is None:
            A_qkv = lora._stacked_a([q, k, v])
        dqkv = lora._grad_in(K, [f_q, f_k, f_v], da_qkv, A_qkv)
        del da_qkv, A_qkv, f_q, f_k, f_v
        if A_gate is None:
            A_gate = lora._pad_a(agate.A, agate.rp)
        dgate = lora._grad_in(K, [f_gate], da_gate, A_gate)
        del da_gate, A_gate, f_gate

        grad_x = _norm_bwd(layer.input_layernorm, dqkv.add_(dgate), x2, rstd_in).add_(d_res0)
        del dqkv, dgate, rstd_in, d_res0

        grads = [
            dA_q, dB_q, dA_k, dB_k, dA_v, dB_v,
            dA_gate, dB_gate, dA_o, dB_o,
            dA_mg, dB_mg, dA_mu, dB_mu, dA_md, dB_md,
        ]
        return grad_x.view(B, S, H), grads


class _Rematerialized(torch.autograd.Function):
    """A layer's rematerialization whose output only roots the gradient (``fused.output_unused``):
    zeros now, and ``rematerialize`` once the gradient comes, with what the forward pass kept."""

    @staticmethod
    def forward(ctx: Any, layer: nn.Module, scope: Any, x: torch.Tensor,
                cos: Optional[torch.Tensor], sin: Optional[torch.Tensor], seg: Any,
                *params: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        ctx.layer, ctx.scope, ctx.seg, ctx.route = layer, scope, seg, lora._LIKE_A_GRAPH
        ctx.save_for_backward(x, cos, sin)
        return x.new_zeros(()).expand(x.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad: torch.Tensor):  # type: ignore[override]
        x, cos, sin = ctx.saved_tensors
        with frozen_keep.reopened(ctx.scope), lora.like_a_graph(ctx.route):
            grad_x, grads = rematerialize(ctx.layer, x, cos, sin, grad, ctx.seg)
        return (None, None, grad_x, None, None, None, *grads)


def rematerialized(layer: nn.Module, x: torch.Tensor, cos: Optional[torch.Tensor],
                   sin: Optional[torch.Tensor], seg: Optional[Tuple[int, ...]] = None
                   ) -> torch.Tensor:
    """``_Rematerialized`` for ``x`` and the layer's 16 LoRA weights."""
    params = [p for lin in _lins(layer) for p in (lin.A, lin.B)]
    return _Rematerialized.apply(layer, frozen_keep.current(), x, cos, sin, seg, *params)

"""Frozen bf16 GEMMs whose rows do not depend on the row count: one cuBLASLt algorithm per shape.

torch's cuBLAS picks a kernel by the GEMM's shape, so a token's frozen output changes in its last
bits with how many tokens share the call. Here each shape (K, N, forward or input grad) holds one
algorithm at every row count: the first of cuBLASLt's heuristic results (asked at M = 1,792, with no
workspace, so no split-K) whose rows come out bit-identical at every row count of a check on fixed
random data (a private generator: the run's random draws are untouched). The pick never depends on
timing, so every run of a machine takes the same one. A model's micro-batches can then run its
frozen GEMMs as one call (``poros.train.block_major._pack``) with the same bits as one at a time.

Used for Muse Glimmer's linears only (``poros.core.fused.install``): where the library or any of
their shapes has no such algorithm, none of them uses it (``ready`` is False) and nothing packs.
"""

from __future__ import annotations

import ctypes as C
import logging
from typing import Dict, Iterable, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

#: the row counts a picked algorithm must keep a row's bits at (the most: a packed call's)
CHECK_ROWS = (1, 2, 3, 7, 16, 63, 64, 65, 100, 128, 129, 256, 408, 512, 701, 1024, 1633, 1792,
              4096, 8192)
#: (first row, rows): a call starting at another row than 0 (a packed micro-batch's)
_CHECK_SHIFTED = ((1, 64), (64, 448), (137, 701), (408, 1024))
_HEURISTIC_ROWS = 1792
_CANDIDATES = 32
_BF16, _F32, _COMPUTE_32F = 14, 0, 68  # cudaDataType / cublasComputeType_t
_TRANSA, _MAX_WORKSPACE = 3, 1  # matmul descriptor / preference attributes


class _Result(C.Structure):  # cublasLtMatmulHeuristicResult_t
    _fields_ = [("algo", C.c_uint64 * 8), ("ws", C.c_size_t), ("state", C.c_int),
                ("waves", C.c_float), ("reserved", C.c_int * 4)]


class _St:
    lib: Optional[C.CDLL] = None
    handle = C.c_void_p()
    pref = C.c_void_p()
    desc: Dict[bool, C.c_void_p] = {}
    layouts: Dict[Tuple[int, int], C.c_void_p] = {}
    algos: Dict[Tuple[int, int, bool], _Result] = {}
    failed: Optional[str] = None


_ONE, _ZERO = C.c_float(1.0), C.c_float(0.0)


def _check(status: int, what: str) -> None:
    if status:
        raise RuntimeError(f"cuBLASLt {what}: status {status}")


def _library() -> C.CDLL:
    """The libcublasLt torch itself loaded (never a second copy of another version)."""
    if _St.lib is None:
        a = torch.ones(8, 8, device="cuda", dtype=torch.bfloat16)
        torch.matmul(a, a)  # torch's cuBLAS loads cuBLASLt
        with open("/proc/self/maps") as maps:
            path = next((ln.split()[-1] for ln in maps if "libcublasLt.so" in ln), None)
        if path is None:
            raise RuntimeError("torch has not loaded libcublasLt")
        lib = C.CDLL(path)
        _check(lib.cublasLtCreate(C.byref(_St.handle)), "create")
        _check(lib.cublasLtMatmulPreferenceCreate(C.byref(_St.pref)), "preference")
        zero = C.c_size_t(0)
        _check(lib.cublasLtMatmulPreferenceSetAttribute(
            _St.pref, C.c_int(_MAX_WORKSPACE), C.byref(zero), C.c_size_t(8)), "workspace 0")
        for back in (False, True):
            d = C.c_void_p()
            _check(lib.cublasLtMatmulDescCreate(C.byref(d), C.c_int(_COMPUTE_32F),
                                                C.c_int(_F32)), "descriptor")
            trans = C.c_int(0 if back else 1)
            _check(lib.cublasLtMatmulDescSetAttribute(d, C.c_int(_TRANSA), C.byref(trans),
                                                      C.c_size_t(4)), "transpose")
            _St.desc[back] = d
        _St.lib = lib
    return _St.lib


def _layout(rows: int, cols: int) -> C.c_void_p:
    """A column-major bf16 [rows, cols] layout (leading dimension ``rows``), kept."""
    p = _St.layouts.get((rows, cols))
    if p is None:
        p = C.c_void_p()
        _check(_library().cublasLtMatrixLayoutCreate(
            C.byref(p), C.c_int(_BF16), C.c_uint64(rows), C.c_uint64(cols), C.c_int64(rows)),
            "layout")
        _St.layouts[(rows, cols)] = p
    return p


def _layouts(K: int, N: int, M: int, back: bool) -> Tuple[C.c_void_p, ...]:
    # row-major [M, K] x is column-major [K, M]; the weight [N, K] (forward, transposed) or [K, N]
    # (the input grad g @ W with W [K, N]); the row-major [M, N] output is column-major [N, M]
    return (_layout(N, K) if back else _layout(K, N)), _layout(K, M), _layout(N, M)


def _run(algo: _Result, x: torch.Tensor, w: torch.Tensor, N: int, back: bool) -> torch.Tensor:
    M, K = x.shape
    out = torch.empty(M, N, dtype=torch.bfloat16, device=x.device)
    a, b, c = _layouts(K, N, M, back)
    _check(_library().cublasLtMatmul(
        _St.handle, _St.desc[back], C.byref(_ONE), C.c_void_p(w.data_ptr()), a,
        C.c_void_p(x.data_ptr()), b, C.byref(_ZERO), C.c_void_p(out.data_ptr()), c,
        C.c_void_p(out.data_ptr()), c, C.byref(algo.algo), C.c_void_p(0), C.c_size_t(0),
        C.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)), f"matmul {M}x{K}x{N}")
    return out


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bit for bit (a -0 is not a +0)."""
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def _pick(K: int, N: int, back: bool, gen: torch.Generator) -> Optional[_Result]:
    """The first heuristic algorithm whose rows keep their bits at every ``CHECK_ROWS``."""
    lib = _library()
    found = (_Result * _CANDIDATES)()
    n = C.c_int(0)
    a, b, c = _layouts(K, N, _HEURISTIC_ROWS, back)
    _check(lib.cublasLtMatmulAlgoGetHeuristic(
        _St.handle, _St.desc[back], a, b, c, c, _St.pref, C.c_int(_CANDIDATES), found,
        C.byref(n)), "heuristic")
    top = max(CHECK_ROWS)
    x = torch.randn(top, K, device="cuda", generator=gen).to(torch.bfloat16)
    w = (torch.randn(K, N, device="cuda", generator=gen) * 0.02).to(torch.bfloat16)
    if not back:
        w = w.t().contiguous()  # [N, K]
    for algo in found[:n.value]:
        if algo.state != 0 or algo.ws:
            continue
        try:
            full = _run(algo, x, w, N, back)
            if (all(_same(_run(algo, x[:m], w, N, back), full[:m]) for m in CHECK_ROWS)
                    and all(_same(_run(algo, x[a:a + m], w, N, back), full[a:a + m])
                            and _same(_run(algo, x[a:a + m].clone(), w, N, back), full[a:a + m])
                            for a, m in _CHECK_SHIFTED)):
                return algo
        except RuntimeError:
            continue
    return None


def ready(shapes: Iterable[Tuple[int, int]]) -> bool:
    """Whether every linear shape (in_features, out_features) has a row-invariant algorithm, its
    forward and its input grad (picked here once a process). False, logged, where not."""
    if _St.failed is not None:
        return False
    try:
        gen = torch.Generator(device="cuda")
        gen.manual_seed(0)
        for K, N in sorted(set(shapes)):
            for key in ((K, N, False), (N, K, True)):
                if key not in _St.algos:
                    algo = _pick(*key, gen)
                    if algo is None:
                        raise RuntimeError(f"no row-invariant algorithm for {key}")
                    _St.algos[key] = algo
        torch.cuda.synchronize()
        return True
    except (RuntimeError, OSError, AttributeError) as exc:
        _St.failed = str(exc)
        logger.info("fixed GEMMs off (micro-batches run one at a time): %s", exc)
        return False


def linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``x @ w^T``: x [M, K], w [N, K], bf16, contiguous."""
    N, K = w.shape
    return _run(_St.algos[(K, N, False)], x.contiguous(), w, N, False)


def grad(g: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``g @ w``: g [M, N], w [N, K], bf16, contiguous (a linear's input grad)."""
    N, K = w.shape
    return _run(_St.algos[(N, K, True)], g.contiguous(), w, K, True)

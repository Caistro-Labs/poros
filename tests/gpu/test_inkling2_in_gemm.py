"""Inkling 2 Mini's released experts decoded inside the fused expert GEMMs (codec 3 NVFP4, codec 4
MXFP8) against the decoded path (codec 0): the forward's output and h, the input grad, the
routing-weight grad and the four adapter grads, bit for bit, at the model's own sizes and at the
probe's; and the run takes the in-GEMM codec only where the probe passes and the switch allows."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("Triton kernels run on CUDA", allow_module_level=True)
pytest.importorskip("triton")

from poros.moe.inkling2 import fused  # noqa: E402
from poros.moe.inkling2.config import Inkling2LoopTextConfig  # noqa: E402
from poros.moe.inkling2.modeling import SoftcappedSwiGLU  # noqa: E402

DEV = torch.device("cuda", torch.cuda.current_device())


def _act():
    return SoftcappedSwiGLU(Inkling2LoopTextConfig())


def _bits_equal(ref, got):
    assert len(ref) == len(got)
    for n, (a, b) in enumerate(zip(ref, got)):
        assert a.dtype == b.dtype and a.shape == b.shape, n
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), f"output {n} differs"


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_the_model_sizes_give_the_decoded_bits(fmt):
    """H 2304, I 1152 (the release's), 16 experts, top-8, 300 tokens, rank 16."""
    cfg = Inkling2LoopTextConfig()
    ref, got = fused.in_gemm_outputs(DEV, fmt, 16, 0.0, _act(), h=int(cfg.hidden_size),
                                     ni=int(cfg.moe_intermediate_size), experts=16, top_k=8,
                                     tokens=300, seed=7)
    _bits_equal(ref, got)
    assert torch.isfinite(ref[0].float()).all() and ref[0].float().abs().sum() > 0


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("tokens", [1, 37, 100])
def test_the_probe_sizes_give_the_decoded_bits(fmt, tokens):
    ref, got = fused.in_gemm_outputs(DEV, fmt, 16, 0.0, _act(), tokens=tokens, seed=tokens)
    _bits_equal(ref, got)


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_dropout_gives_the_decoded_bits(fmt):
    ref, got = fused.in_gemm_outputs(DEV, fmt, 16, 0.1, _act(), seed=11)
    _bits_equal(ref, got)


def test_the_run_takes_the_in_gemm_codec_only_where_the_probe_passes(monkeypatch):
    import types

    blk = types.SimpleNamespace(adapter=types.SimpleNamespace(rank=16, dropout=None),
                                act_fn=_act(), expert_compute="fused",
                                store=types.SimpleNamespace(decoder=lambda d: {"path": "kernel"}))
    fused._IN_GEMM.clear()
    assert fused._in_gemm_on(blk, DEV, "nvfp4")
    assert fused._in_gemm_on(blk, DEV, "mxfp8")
    monkeypatch.setenv(fused.IN_GEMM_ENV, "0")
    assert not fused._in_gemm_on(blk, DEV, "nvfp4")

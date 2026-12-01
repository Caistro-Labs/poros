"""The released-format Triton decoders against the torch decoder they replace (CUDA).

``poros.moe.inkling2.released_kernels.decode_into`` must give ``released.decode``'s bits (the
torch decoder, ``codec.decode_nvfp4`` / ``decode_mxfp8``) on the same card: every code and scale
byte of both formats, random bytes at Inkling 2 Mini's per-layer shape, sizes that end inside a
kernel block, and the store's own resident decode. Bits are compared as integers, so NaN
payloads and signed zeros count.
"""

from __future__ import annotations

import re

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("Triton kernels run on CUDA", allow_module_level=True)
pytest.importorskip("triton")

from poros.moe.contracts import ExpertLayout  # noqa: E402
from poros.moe.inkling2 import released, released_kernels  # noqa: E402
from poros.moe.inkling2.config import Inkling2LoopTextConfig  # noqa: E402
from poros.moe.kernels import slab_pointers  # noqa: E402

DEV = torch.device("cuda")
DTYPES = [torch.bfloat16, torch.float16, torch.float32]


def _kernel(fmt, shape, slabs, start, dtype, block=released_kernels.BLOCK):
    out = torch.empty((slabs.shape[0], *shape), dtype=dtype, device=DEV)
    return released_kernels.decode_into(out, slab_pointers(slabs), start, fmt, shape,
                                        block=block)


@pytest.mark.parametrize("dtype", DTYPES)
def test_every_code_and_scale_byte_decodes_to_the_torch_bits(dtype):
    """The probe's cases, exhaustively: NVFP4's 16 codes x 256 scale bytes x 14 factors x both
    nibbles, MXFP8's 256 value bytes x 256 scale bytes, and the random tails."""
    counted = {"nvfp4": 0, "mxfp8": 0}
    for fmt, shape, experts in released.probe_cases():
        slabs = released.probe_slabs(fmt, shape, experts, DEV)
        want = released.decode(fmt, shape, slabs[:, released.PROBE_OFFSET:], dtype)
        got = _kernel(fmt, shape, slabs, released.PROBE_OFFSET, dtype)
        assert released.first_difference(fmt, shape, slabs, got, want) is None
        counted[fmt] += got.numel()
    assert counted["nvfp4"] >= 16 * 256 * 14 * 2 and counted["mxfp8"] >= 256 * 256
    assert released.probe_differences(DEV, dtype) is None


def _random_slabs(fmt, shapes, experts, seed):
    """``[experts, slab bytes]`` device slabs holding ``shapes``' tensors in order (the store's
    layout): random code, value and scale bytes; NVFP4 factors of the release's size (amax /
    (6 * 448) for an amax near one), some of them subnormal-producing."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    size = sum(released.tensor_nbytes(fmt, s) for s in shapes)
    slabs = torch.randint(0, 256, (experts, size), generator=g, dtype=torch.uint8, device=DEV)
    if fmt == "nvfp4":
        start = 0
        for shape in shapes:
            f = torch.rand(experts, generator=g, device=DEV) * 1e-3 + 1e-5
            f[::17] = 2.0**-135  # outputs below the smallest normal
            slabs[:, start:start + 4] = f.view(torch.uint8).view(experts, 4)
            start += released.tensor_nbytes(fmt, shape)
    return slabs


@pytest.mark.parametrize("fmt", released.FORMATS)
def test_a_real_layer_of_random_bytes_decodes_to_the_torch_bits(fmt):
    """128 experts of Inkling 2 Mini's gate_up_proj [2 * 1152, 2304] and down_proj [2304,
    1152] in one slab each, as the store lays them out: the kernel decodes all 128 at once, the
    torch decoder 16 at a time (its scratch), bit for bit."""
    cfg = Inkling2LoopTextConfig()
    hidden, mid, n = cfg.hidden_size, cfg.moe_intermediate_size, cfg.n_routed_experts
    assert (hidden, mid, n) == (2304, 1152, 128)
    shapes = [(2 * mid, hidden), (hidden, mid)]
    slabs = _random_slabs(fmt, shapes, n, seed=7)
    start = 0
    for shape in shapes:
        got = _kernel(fmt, shape, slabs, start, torch.bfloat16)
        end = start + released.tensor_nbytes(fmt, shape)
        for i in range(0, n, 16):
            want = released.decode(fmt, shape, slabs[i:i + 16, start:end], torch.bfloat16)
            assert torch.equal(released.bits(got[i:i + 16]), released.bits(want)), (shape, i)
            del want
        del got
        start = end


ODD = {
    "nvfp4": [(1, 16), (1, 48), (3, 80), (17, 1040), (33, 4112)],
    "mxfp8": [(1, 32), (1, 96), (3, 160), (17, 1056), (33, 4128)],
}


@pytest.mark.parametrize("fmt", released.FORMATS)
@pytest.mark.parametrize("block", [128, released_kernels.BLOCK])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_sizes_that_end_inside_a_block_decode_to_the_torch_bits(fmt, block, dtype):
    """Tensors smaller than a kernel block and ones whose last block is partial, behind an odd
    byte offset in their slab, for 1, 3 and 5 experts."""
    for shape in ODD[fmt]:
        for experts in (1, 3, 5):
            raw = _random_slabs(fmt, [shape], experts, seed=sum(shape) + experts)
            slabs = torch.cat([torch.full((experts, 5), 0x5A, dtype=torch.uint8, device=DEV),
                               raw], dim=1)
            # the torch decoder views the factor's bytes as fp32, which needs rows of whole
            # words: it reads an aligned copy (the store's real slabs are whole words)
            size = slabs.shape[1] - 5
            aligned = torch.zeros((experts, -(-size // 4) * 4), dtype=torch.uint8, device=DEV)
            aligned[:, :size] = slabs[:, 5:]
            want = released.decode(fmt, shape, aligned[:, :size], dtype)
            got = _kernel(fmt, shape, slabs, 5, dtype, block=block)
            assert released.first_difference(fmt, shape, slabs, got, want, offset=5) is None


def _store(formats, shapes, experts=4):
    from poros.moe.inkling2.released import ReleasedSlabArena

    layout = ExpertLayout(num_layers=len(formats), experts_per_layer=experts, top_k=2,
                          tensor_names=("gate_up_proj", "down_proj"))
    arena = ReleasedSlabArena(layout, shapes, formats)
    g = torch.Generator().manual_seed(3)
    for layer, fmt in enumerate(formats):
        for e in range(experts):
            for name in layout.tensor_names:
                rows, cols = shapes[name]
                if fmt == "nvfp4":
                    parts = {
                        "factor": torch.tensor(1e-3 * (e + 1), dtype=torch.float32),
                        "scale": torch.randint(0, 256, (rows, cols // 16), generator=g,
                                               dtype=torch.uint8).view(torch.float8_e4m3fn),
                        "codes": torch.randint(0, 256, (rows, cols // 2), generator=g,
                                               dtype=torch.uint8),
                    }
                else:
                    parts = {
                        "values": torch.randint(0, 256, (rows, cols), generator=g,
                                                dtype=torch.uint8).view(torch.float8_e4m3fn),
                        "scale": torch.randint(100, 140, (rows, cols // 32), generator=g,
                                               dtype=torch.uint8),
                    }
                arena.write_parts((layer, e), name, parts)
    return arena.build(torch.bfloat16)


def test_the_store_decodes_resident_slabs_with_the_kernel_as_its_batched_dequantize(
        monkeypatch):
    """Separate device slabs, out of order, as the residency holds them: dequantize_resident
    (the kernel) equals dequantize_experts on the stacked slabs (the torch decoder), each layer
    in its own format; with the kernel turned off it declines and the caller stacks."""
    store = _store(["nvfp4", "mxfp8"], {"gate_up_proj": (96, 64), "down_proj": (64, 96)})
    assert store.decoder(DEV)["path"] == "kernel"
    for layer in (0, 1):
        keys = [(layer, 3), (layer, 0), (layer, 2)]
        slabs = []
        for k in keys:
            dst = torch.empty(store.slice_nbytes(k), dtype=torch.uint8)
            store.load_slice(k, dst)
            slabs.append(dst.to(DEV))
        for name in ("gate_up_proj", "down_proj"):
            want = store.dequantize_experts(keys, name, torch.stack(slabs))
            got = store.dequantize_resident(keys, name, slabs)
            assert got is not None and torch.equal(released.bits(got), released.bits(want))
        monkeypatch.setenv(released.DECODER_ENV, "torch")
        assert store.dequantize_resident(keys, "down_proj", slabs) is None
        assert store.decoder(DEV)["path"] == "torch"
        monkeypatch.delenv(released.DECODER_ENV)


def _reachable_starts(fmt):
    """Byte offsets a run decodes a tensor at: each tensor's offset in the release's slab (0 for
    gate_up_proj), the tiny model's, and others, aligned and not (1 and 16 among them, the
    values Triton specializes an integer on)."""
    cfg = Inkling2LoopTextConfig()
    names = ("gate_up_proj", "down_proj")
    starts = {0, 1, 2, 3, 4, 5, 8, 16, 17, 32, 64, 4096, 4100}
    for hidden, mid in ((cfg.hidden_size, cfg.moe_intermediate_size), (64, 32)):
        shapes = {"gate_up_proj": (2 * mid, hidden), "down_proj": (hidden, mid)}
        offsets, _ = released._layout([fmt], names, shapes)
        starts |= {offsets[0][n][0] for n in names}
    return sorted(starts)


@pytest.mark.parametrize("dtype", DTYPES)
def test_every_binary_a_run_launches_is_one_the_probe_ran(dtype):
    """The compiled binaries (by the hash Triton's launch returns) a run reaches -- both formats,
    every tensor offset of the release's and the tiny model's slabs and others, 1 to 128 experts,
    the real and small shapes -- are all among those the probe ran and checked on this card. With
    ``start`` and ``n`` specialized (Triton's default) an offset of 0 or 1 would compile a binary
    of its own that no probe at offset 3 ran."""
    probed = {}
    assert released.probe_differences(DEV, dtype, seen=probed) is None
    reached = {}
    cfg = Inkling2LoopTextConfig()
    real = [(2 * cfg.moe_intermediate_size, cfg.hidden_size),
            (cfg.hidden_size, cfg.moe_intermediate_size)]
    for fmt in released.FORMATS:
        small = [(64, 64), (64, 32 if fmt == "nvfp4" else 64), (3, 96)]
        for shape in real + small:
            nbytes = released.tensor_nbytes(fmt, shape)
            for start in _reachable_starts(fmt):
                for experts in (1, 3):
                    slabs = torch.zeros((experts, start + nbytes), dtype=torch.uint8, device=DEV)
                    _kernel_seen(fmt, shape, slabs, start, dtype, reached)
            if shape in real:  # a whole layer's 128 experts at once
                slabs = torch.zeros((128, nbytes), dtype=torch.uint8, device=DEV)
                _kernel_seen(fmt, shape, slabs, 0, dtype, reached)
                del slabs
    assert reached and set(reached) <= set(probed), (len(reached), len(probed))


def _kernel_seen(fmt, shape, slabs, start, dtype, seen):
    out = torch.empty((slabs.shape[0], *shape), dtype=dtype, device=DEV)
    released_kernels.decode_into(out, slab_pointers(slabs), start, fmt, shape, seen=seen)


_FLOAT_OP = re.compile(r"\b((?:fma|mad|mul|add|sub|div|rcp|sqrt|ex2|cvt)\.[a-z0-9.]+)")


@pytest.mark.parametrize("dtype", DTYPES)
def test_the_compiled_code_rounds_each_operation_and_keeps_subnormals(dtype):
    """Every binary the probe runs, read from its PTX (``asm["ptx"]`` of the compiled kernel
    Triton's launch returns): fp32 multiplies rounded to nearest (``mul.rn.f32``), no fused or
    approximate float operation, no flush-to-zero anywhere, and the cast to a 16-bit output
    rounded to nearest (``cvt.rn``)."""
    seen = {}
    assert released.probe_differences(DEV, dtype, seen=seen) is None
    assert len(seen) == 2  # one binary per format at this dtype
    for compiled in seen.values():
        ptx = compiled.asm["ptx"]
        ops = [op for op in _FLOAT_OP.findall(ptx) if re.search(r"\.(b?f16|f32)", op)]
        assert "mul.rn.f32" in ops, sorted(set(ops))
        bad = [op for op in ops if op.startswith(("fma", "mad")) or ".approx" in op
               or ".full" in op or (op.startswith("mul") and op != "mul.rn.f32")]
        assert not bad, sorted(set(bad))
        assert ".ftz" not in ptx
        # a conversion from fp32 to a 16-bit float: cvt[.rnd].<16-bit dst>.f32
        down = [op for op in ops if op.startswith("cvt.") and op.endswith(".f32")
                and op.split(".")[-2] in ("bf16", "f16", "bf16x2", "f16x2")]
        if dtype == torch.float32:
            assert not down, down
        else:
            assert down and all(op.startswith("cvt.rn.") for op in down), down

"""The soft-capped chunked head's two kernels (poros.core.fused.softcap16) against the torch ops
they replace, bit for bit: each elementary function over every fp32 value, then whole chunks."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():  # pragma: no cover - CPU-only hosts
    pytest.skip("needs a CUDA GPU", allow_module_level=True)
triton = pytest.importorskip("triton")

import triton.language as tl  # noqa: E402

from poros.core.fused import head, softcap16  # noqa: E402

DEV, CAP = torch.device("cuda"), 20.0


@triton.jit
def _each(x, out, c, inv, OP: tl.constexpr, BLOCK: tl.constexpr):
    at = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(x + at)
    if OP == 0:
        y = v * inv
    elif OP == 1:
        y = softcap16._tanh(v)
    elif OP == 2:
        y = v * c
    elif OP == 3:
        y = softcap16.libdevice.exp(v)
    elif OP == 4:
        y = -(v * v) + 1.0
    elif OP == 5:
        y = softcap16._bf16(v).to(tl.float32)
    else:
        y = softcap16._bf16(v - softcap16._bf16(v).to(tl.float32)).to(tl.float32)
    tl.store(out + at, y)


OPS = {"div": lambda x: x.clone().div_(CAP), "tanh": torch.tanh, "mul": lambda x: x * CAP,
       "exp": torch.exp, "1-x2": lambda x: x.clone().mul_(x).neg_().add_(1.0),
       "head": lambda x: x.to(torch.bfloat16).float(),
       "tail": lambda x: (x - x.to(torch.bfloat16).float()).to(torch.bfloat16).float()}


@pytest.mark.parametrize("name", list(OPS))
def test_every_fp32_value_rounds_as_torch_rounds_it(name):
    """All 2**32 bit patterns (``exp``: those a capped head's gradient takes, [-87, 0])."""
    n, op = 1 << 26, list(OPS).index(name)
    base, out = torch.arange(n, dtype=torch.int64, device=DEV), torch.empty(n, device=DEV)
    inv = float(torch.ones(()) / torch.tensor(CAP))
    for k in range(64):
        x = (base + (k << 26)).to(torch.int32).view(torch.float32)
        softcap16.launch(_each, (n // 1024,), x, out, CAP, inv, OP=op, BLOCK=1024,
                         enable_fp_fusion=False)
        want = OPS[name](x)
        differ = (out.view(torch.int32) != want.view(torch.int32)) & ~(out.isnan() & want.isnan())
        if name == "exp":
            differ &= (x <= 0) & (x >= -87)
        assert not bool(differ.any()), x[differ][:4]


@pytest.mark.parametrize("rows", [1, 77, 512, 700])
def test_a_chunk_is_the_torch_ops_bit_for_bit(rows, monkeypatch):
    torch.manual_seed(rows)
    V, H = 20_011, 256
    W = (torch.randn(V, H, device=DEV) * 0.1).to(torch.bfloat16)
    h = torch.randn(rows, H, device=DEV) * torch.logspace(-3, 3, rows, device=DEV)[:, None]
    if rows > 8:
        h[1], h[2], h[3] = 0.0, h[3] * 1e-38, h[4] * 1e30
    target = torch.randint(0, V, (rows,), device=DEV)
    target[::5] = -100

    def run():
        x = h.clone().requires_grad_(True)
        lp = head.HeadTokenLogprobs.apply(x, W, target, CAP, True, True)
        return lp.detach(), torch.autograd.grad(lp, x, torch.ones_like(lp))[0]

    got = run()
    monkeypatch.setattr(head.HeadTokenLogprobs, "_cap16", staticmethod(lambda *a: None))
    for a, b in zip(got, run()):
        assert torch.equal(a.view(torch.int32), b.view(torch.int32))

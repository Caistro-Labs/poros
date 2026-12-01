"""``poros.core.fused.attention.long_attention_forward`` (CUDA): the memory-efficient SDPA kernel a
dense model's attention takes at long rows, under Poros's deterministic mode, fp32, grouped KV
heads (Qwen3.8-27B's full attention: 24 query heads over 4 KV heads, head_dim 256), at 512 and
4,096 tokens, three batches: causal (1 row, no mask), right-padded (2 rows) and left-padded (3
rows, the first queries of rows 1 and 2 attend no key).

* ``..._repeats_bit_for_bit``: forward and backward twice give the same bits (``torch.equal``);
  outputs and grads finite; a left-padded batch's padded queries give zero. This is the kernel
  alone: at 4,096 tokens its guard asks 5.8 GiB for 3 rows (2.5 for 1), so it runs on an 8 GB
  card.
* ``..._is_the_math_backends``: the same against SDPA's math backend, to rounding (1e-4
  relative), on the real positions. The reference runs a row at a time (each row's scores,
  softmax and their grads: about 6 GiB at 4,096 tokens), so its need does not grow with the batch.

Each case first checks the memory it allocates itself (``_room``) and skips, saying what it needs
and what is free, where the card cannot hold that: a limit of the card, not of the kernel. On a 24
GB card every case runs. Every case runs under ``torch.use_deterministic_algorithms(True)`` (not
warn-only) and fails on any warning about determinism."""

from __future__ import annotations

import types
import warnings

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("the efficient SDPA kernel runs on CUDA", allow_module_level=True)
pytest.importorskip("transformers")

from poros.core.determinism import enforce_determinism  # noqa: E402
from poros.core.fused.attention import long_attention_forward  # noqa: E402

HEADS, KV, DIM = 24, 4, 256
GiB = 2**30
BATCHES = {"causal": 1, "right_padded": 2, "left_padded": 3}


def _qkv(batch, length, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def t(heads):
        return torch.randn(batch, heads, length, DIM, generator=g, device="cuda")

    return t(HEADS), t(KV), t(KV)


def _masks(kind, batch, length):
    """transformers' SDPA mask (True attends) and the real positions [B, S]: None for causal;
    right padding: row 1's keys past three quarters; left padding: row b's first b * T / 8."""
    if kind == "causal":
        return None, torch.ones(batch, length, dtype=torch.bool, device="cuda")
    q = torch.arange(length, device="cuda")
    causal = q[None, :] <= q[:, None]
    keep = torch.ones(batch, length, dtype=torch.bool, device="cuda")
    for b in range(batch):
        if kind == "right_padded" and b == 1:
            keep[b, 3 * length // 4:] = False
        if kind == "left_padded":
            keep[b, : b * length // 8] = False
    return (causal[None] & keep[:, None, :])[:, None], keep


def _deterministic():
    """Poros's deterministic mode, checked as torch reports it: deterministic algorithms on and
    raising (not warn-only), so a backward with no deterministic implementation would raise here
    rather than run."""
    enforce_determinism()
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.is_deterministic_algorithms_warn_only_enabled()


def _no_determinism_warning(caught):
    said = [str(w.message) for w in caught if "determinis" in str(w.message).lower()]
    assert not said, said


def _io_bytes(batch, length):
    """q, k, v, the kernel's repeated k and v, the output, their grads and the upstream
    gradient, two runs kept: about 16 query-sized fp32 tensors."""
    return 16 * batch * HEADS * length * DIM * 4


def _room(what, need):
    """Skip, saying why, where the card has less free than ``need`` bytes for this case."""
    torch.cuda.empty_cache()
    free = torch.cuda.mem_get_info()[0]
    if free < need:
        pytest.skip(f"{what} needs about {need / GiB:.1f} GiB and this card has "
                    f"{free / GiB:.1f} GiB free: a limit of the card, not of the kernel")


def _kernel_need(batch, length):
    # its own inputs and outputs, the mask as transformers builds it (bool) and as SDPA takes it
    # (fp32, opened copy), and 1 GiB for the allocator and the kernel's workspace
    return _io_bytes(batch, length) + 6 * batch * length * length + GiB


def _math_need(length):
    # one row at a time: scores, softmax and their grads, [24, T, T] fp32 each
    return 4 * HEADS * length * length * 4 + _io_bytes(1, length) + GiB


def _ours(mask):
    module = types.SimpleNamespace(is_causal=True, num_key_value_groups=HEADS // KV)

    def fn(q, k, v):
        return long_attention_forward(module, q, k, v, mask, scaling=DIM ** -0.5)[0]

    return fn


def _upstream(shape, keep, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(shape, generator=g, device="cuda") * keep[:, :, None, None]


def _run(fn, batch, length, keep, seed):
    """Output and the grads of q, k and v, the upstream gradient on the real positions alone."""
    q, k, v = (t.requires_grad_() for t in _qkv(batch, length, seed))
    out = fn(q, k, v)
    out.backward(_upstream(out.shape, keep, seed + 1))
    torch.cuda.synchronize()
    return [out.detach(), q.grad, k.grad, v.grad]


def _math_by_rows(mask, batch, length, keep, seed):
    """The math backend's output and grads, a row at a time on the same inputs and upstream
    gradient as ``_run``."""
    q, k, v = _qkv(batch, length, seed)
    up = _upstream((batch, length, HEADS, DIM), keep, seed + 1)
    outs, grads = [], [[], [], []]
    for b in range(batch):
        qb, kb, vb = (t[b:b + 1].clone().requires_grad_() for t in (q, k, v))
        kr = kb.repeat_interleave(HEADS // KV, dim=1)
        vr = vb.repeat_interleave(HEADS // KV, dim=1)
        if mask is None:
            o = torch.nn.functional.scaled_dot_product_attention(qb, kr, vr, is_causal=True,
                                                                 scale=DIM ** -0.5)
        else:
            o = torch.nn.functional.scaled_dot_product_attention(
                qb, kr, vr, attn_mask=mask[b:b + 1], scale=DIM ** -0.5)
        o = o.transpose(1, 2)
        o.backward(up[b:b + 1])
        outs.append(o.detach())
        for i, t in enumerate((qb, kb, vb)):
            grads[i].append(t.grad)
        del o, kr, vr
        torch.cuda.synchronize()
    return [torch.cat(outs)] + [torch.cat(g) for g in grads]


@pytest.mark.parametrize("length", [512, 4096])
@pytest.mark.parametrize("kind", list(BATCHES))
def test_long_attention_repeats_bit_for_bit(kind, length):
    _deterministic()
    batch = BATCHES[kind]
    _room(f"the kernel's own {kind} case at {length} tokens", _kernel_need(batch, length))
    mask, keep = _masks(kind, batch, length)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        first = _run(_ours(mask), batch, length, keep, 3)
        second = _run(_ours(mask), batch, length, keep, 3)
    _no_determinism_warning(caught)
    for a, b in zip(first, second, strict=True):
        assert torch.isfinite(a).all()
        assert torch.equal(a, b)
    if kind == "left_padded":  # a padded query ahead of every real token has no key: zero
        assert bool((first[0][~keep] == 0).all())


@pytest.mark.parametrize("length", [512, 4096])
@pytest.mark.parametrize("kind", list(BATCHES))
def test_long_attention_is_the_math_backends(kind, length):
    """To rounding on the real positions; the math backend's safe softmax gives a query with no
    key a zero row, as the kernel's path does (poros.core.fused.attention.prepare_mask)."""
    _deterministic()
    batch = BATCHES[kind]
    _room(f"the math backend's reference ({kind}, {length} tokens, a row at a time)",
          _math_need(length) + _io_bytes(batch, length))
    mask, keep = _masks(kind, batch, length)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ours = _run(_ours(mask), batch, length, keep, 5)
    _no_determinism_warning(caught)
    want = _math_by_rows(mask, batch, length, keep, 5)
    out, want_out = ours[0][keep], want[0][keep]
    assert torch.isfinite(want_out).all()
    assert ((out - want_out).norm() / want_out.norm()).item() < 1e-4
    for a, b in zip(ours[1:], want[1:], strict=True):
        assert a.shape == b.shape and torch.isfinite(b).all()
        assert ((a - b).norm() / b.norm()).item() < 1e-4

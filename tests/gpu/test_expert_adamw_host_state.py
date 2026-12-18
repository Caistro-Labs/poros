"""ExpertAdamW with its bf16 parameters' m, v and remainder in host RAM (``state_to_host``): the
same stored bits as on the device, step after step, moved part way through a run; a saved state
is what the steps stored and loads back into host RAM; fp32 parameters keep theirs on the device."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA only", allow_module_level=True)
pytest.importorskip("triton")

from poros.train import expert_adamw as ea  # noqa: E402

pytestmark = pytest.mark.gpu


def _model(seed: int):
    g = torch.Generator().manual_seed(seed)
    shapes = {"a.lora_A": (64, 2304), "a.lora_B": (4608, 16), "b.lora_A": (3, 1031)}
    named = [(n, torch.nn.Parameter((torch.randn(s, generator=g) * 0.02)
                                    .to("cuda", torch.bfloat16)))
             for n, s in shapes.items()]
    named.append(("attn.lora_A", torch.nn.Parameter(torch.randn(8, 32, generator=g).cuda())))
    return named


def _grads(named, step: int):
    g = torch.Generator().manual_seed(100 + step)
    for _, p in named:
        p.grad = (torch.randn(p.shape, generator=g) * 0.1).to("cuda", p.dtype)


def _run(move_at, steps=6):
    named = _model(1)
    opt = ea.ExpertAdamW(named, lr=2e-4, weight_decay=0.01, seed=5)
    for t in range(steps):
        if t == move_at:
            freed = opt.state_to_host()
            assert freed > 0 or t == 0
        _grads(named, t)
        opt.step()
        opt.zero_grad(set_to_none=True)
    opt._settle()
    return named, opt


@pytest.mark.parametrize("move_at", [0, 1, 4])
def test_host_state_stores_the_device_state_bits(move_at):
    ref, ref_opt = _run(None)
    got, opt = _run(move_at)
    for (n, a), (_, b) in zip(ref, got):
        assert torch.equal(a.view(torch.uint8) if a.dtype == torch.bfloat16 else a,
                           b.view(torch.uint8) if b.dtype == torch.bfloat16 else b), n
        for k in ("exp_avg", "exp_avg_sq", "remainder"):
            if k in ref_opt.state[a]:
                x, y = ref_opt.state[a][k], opt.state[b][k]
                if b.dtype == torch.bfloat16:
                    assert y.device.type == "cpu", (n, k)
                    # still page-locked after the steps, in a storage of its own (not copied
                    # into pageable memory by the step)
                    assert y.is_pinned() and y.storage_offset() == 0, (n, k)
                    assert y.untyped_storage().nbytes() == y.numel() * y.element_size(), (n, k)
                else:
                    assert y.device.type == "cuda", (n, k)
                assert torch.equal(x.cpu().view(torch.uint8), y.cpu().view(torch.uint8)), (n, k)


def test_a_saved_host_state_loads_back_to_host_and_continues_the_same_bits():
    named, opt = _run(1, steps=3)
    saved = opt.state_dict()
    named2 = [(n, torch.nn.Parameter(p.detach().clone())) for n, p in named]
    opt2 = ea.ExpertAdamW(named2, lr=2e-4, weight_decay=0.01, seed=5)
    opt2.host_state = True
    opt2.load_state_dict(saved)
    assert all(opt2.state[p]["exp_avg"].device.type == "cpu"
               for _, p in named2 if p.dtype == torch.bfloat16)
    for t in (3, 4):
        _grads(named, t)
        _grads(named2, t)
        opt.step()
        opt2.step()
    opt._settle()
    opt2._settle()
    for (n, a), (_, b) in zip(named, named2):
        assert torch.equal(a.detach().float(), b.detach().float()), n

"""Inkling 2 Mini's fused expert compute (``poros.moe.inkling2.fused``) on CUDA: the contract the
other families' fused compute keeps (tests/gpu/test_moe_fused.py), for the softcapped experts.

* against the reference compute (``_experts_compute``): the same math up to bf16 rounding --
  output, input grad, routing-weight grad and every adapter grad within ``REFERENCE_TOL`` -- at a
  toy width and at the release's (hidden 2304, intermediate 1152, 128 experts, top-8);
* at LoRA dropout: the adapters' dropout with the masks the call drew, against fp64 math;
* deterministic: two calls, the same bits; the backward's h is the forward's, bit for bit;
* streamed experts give the resident ones' bits, in both expert formats (released and NF4);
* a call waits on nothing from the GPU (no host sync), where the reference compute does;
* every binary a run launches is one the card's check ran;
* training: the tiny looped checkpoint trains streamed as resident and repeats bit for bit with
  the fused compute, near the reference compute's losses; an asserted run records the check and
  its visit witness compares every visit and every backward's h, and stops on a flipped bit.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("the fused expert compute runs on CUDA", allow_module_level=True)
pytest.importorskip("triton")

from tests.moe import require_tested_transformers  # noqa: E402

require_tested_transformers()

from poros.moe.inkling2 import fused as F  # noqa: E402
from poros.moe.inkling2.config import Inkling2LoopTextConfig  # noqa: E402
from poros.moe.inkling2.modeling import SoftcappedSwiGLU  # noqa: E402
from poros.moe.modules import ManagedMoeBlock, _ManagedExpertFunction, _rng_state  # noqa: E402
from tests.moe import inkling2_tiny as tiny  # noqa: E402

DEV = torch.device("cuda", torch.cuda.current_device())
# (hidden, intermediate, top_k, experts, tokens)
SHAPES = {"toy": (256, 128, 4, 16, 384), "release": (2304, 1152, 8, 128, 512)}


def _layer(shape: str, dropout: float = 0.0, seed: int = 0, tokens: int | None = None):
    h, i, top_k, experts, t = SHAPES[shape]
    key = (str(DEV), h, i, top_k, 16, 2.0, dropout > 0, 4.0, 25.0)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    store, adapter, x, idx, w, gy = F._case(key, dropout, gen, experts=experts,
                                            tokens=tokens or t)
    block = F._CheckBlock(store, adapter, SoftcappedSwiGLU(Inkling2LoopTextConfig()))
    return block, x, idx, w, gy


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_fused_matches_reference(shape):
    block, x, idx, w, gy = _layer(shape)
    want = F._autograd(_ManagedExpertFunction, block, x, idx, w, gy)
    got = F._autograd(F.InklingFusedFunction, block, x, idx, w, gy)
    for name, a, b in zip(F._NAMES, got, want, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype, name
        assert F._rel(a, b) < F.REFERENCE_TOL, (name, F._rel(a, b))
        assert F._row_max(a, b) < F.ROW_TOL, (name, F._row_max(a, b))


def test_fused_dropout_is_the_adapters_dropout_with_its_masks(monkeypatch):
    """At lora_dropout 0.25: with the masks the call drew, fp64 math gives its output and every
    grad; its backward draws its forward's masks again; about p of each mask drops; the same math
    without the masks is far off (the masks act where they should)."""
    p = 0.25
    block, x, idx, w, gy = _layer("toy", dropout=p, seed=3)
    drawn, real = [], F.Masks

    def probe(*args, **kw):
        masks = real(*args, **kw)
        drawn.append(masks)
        return masks

    monkeypatch.setattr(F, "Masks", probe)
    got = F._autograd(F.InklingFusedFunction, block, x, idx, w, gy)
    assert len(drawn) == 2  # the forward's, the backward's
    fwd, bwd = drawn
    assert torch.equal(fwd.x, bwd.x) and torch.equal(fwd.h, bwd.h)
    for keep in (fwd.x, fwd.h):
        assert abs(1.0 - keep.float().mean().item() - p) < 0.01
    plan = F.build_plan(idx, w, block.num_experts)
    want = F._fp64(block, x, idx, w, gy, fwd, plan, p)
    for name, a, b in zip(F._NAMES, got, want, strict=True):
        assert F._rel(a, b) < F.FP64_TOL, (name, F._rel(a, b))
        assert F._row_max(a, b) < F.ROW_TOL, (name, F._row_max(a, b))
    ones = real.__new__(real)
    ones.x, ones.h = torch.ones_like(fwd.x), torch.ones_like(fwd.h)
    unmasked = F._fp64(block, x, idx, w, gy, ones, plan, 0.0)
    for name, a, b in list(zip(F._NAMES, got, unmasked, strict=True))[3:]:
        assert F._rel(a, b) > 0.1, (name, F._rel(a, b))


@pytest.mark.parametrize("dropout", [0.0, 0.1])
def test_fused_is_deterministic_and_its_backward_h_is_the_forward_s(dropout):
    block, x, idx, w, gy = _layer("release", dropout=dropout)
    torch.manual_seed(5)  # the same masks: the call draws them from the live random state
    first = F._autograd(F.InklingFusedFunction, block, x, idx, w, gy)
    torch.manual_seed(5)
    second = F._autograd(F.InklingFusedFunction, block, x, idx, w, gy)
    for a, b in zip(first, second, strict=True):
        assert torch.equal(a, b)
    plan = F.build_plan(idx, w, block.num_experts)
    state = _rng_state(DEV)
    _, _, h_fwd = F.experts_forward(x, plan, block)
    *_, h_bwd = F.experts_backward(x, w, gy, plan, block, [state] if dropout else None)
    assert torch.equal(h_fwd.view(torch.int16), h_bwd.view(torch.int16))


def test_the_plan_is_the_routing():
    """Each sorted row's token, place and weight; each expert's rows; every row in exactly one
    tile of its expert; the slots past the last tile empty."""
    block, x, idx, w, gy = _layer("release")
    plan = F.build_plan(idx, w, block.num_experts)
    flat = idx.reshape(-1)
    order = flat.argsort(stable=True)
    assert torch.equal(plan.dest.long(), order)
    assert torch.equal(plan.row_tok.long(), order // idx.shape[1])
    assert torch.equal(plan.w_sorted, w.reshape(-1)[order].float())
    counts = torch.bincount(flat, minlength=block.num_experts)
    assert torch.equal((plan.g_r1 - plan.g_r0).long(), counts)
    assert torch.equal(plan.g_r0.long(), counts.cumsum(0) - counts)
    r0, r1, e = plan.t_r0.long().cpu(), plan.t_r1.long().cpu(), plan.t_e.long().cpu()
    used = r1 > r0
    n = int(used.sum())
    assert bool(used[:n].all()) and not bool(used[n:].any())
    assert n == int(((counts + 63) // 64).sum())
    covered = torch.zeros(plan.rows, dtype=torch.long)
    expert_of = flat[order].cpu()
    for a, b, ex in zip(r0[:n].tolist(), r1[:n].tolist(), e[:n].tolist()):
        assert 0 < b - a <= 64 and bool((expert_of[a:b] == ex).all())
        covered[a:b] += 1
    assert bool((covered == 1).all())


def _tiny_blocks(streamed: bool, fmt: str = "released", tmp_path=None):
    """The tiny looped checkpoint loaded and prepared on CUDA, experts streamed or resident, in
    its released formats or re-rounded to NF4."""
    from poros.moe.load import load_moe_streamed
    from poros.moe.prepare import MoeConfig, prepare_moe, streaming_config

    path = tmp_path / f"tiny_{fmt}"
    if not path.exists():
        path.mkdir()
        tiny.write_released(path)
    model = load_moe_streamed(str(path), torch.bfloat16,
                              **({"expert_format": "nf4"} if fmt == "nf4" else {}))
    store = model._poros_moe_store
    config = (streaming_config(model.config, store=store, device="cuda", expert_compute="fused")
              if streamed else MoeConfig(streamed=False, look_ahead=0, device="cuda",
                                         expert_compute="fused"))
    prepare_moe(model, config)
    tiny.randomize_lora_b(model)
    return model, [m for m in model.modules() if isinstance(m, ManagedMoeBlock)]


def _call(block, x, gy):
    with torch.no_grad():
        _, w, idx = block.gate(x)
    return F._autograd(F.InklingFusedFunction, block, x, idx, w, gy)


@pytest.mark.parametrize("fmt", ["released", "nf4"])
def test_streamed_experts_compute_as_resident(fmt, tmp_path):
    runs = []
    for streamed in (False, True):
        _, blocks = _tiny_blocks(streamed, fmt, tmp_path)
        g = torch.Generator(device="cpu").manual_seed(0)
        out = []
        for block in blocks:
            x = (torch.randn(40, block.hidden_size, generator=g) * 0.5).to(torch.bfloat16).cuda()
            gy = (torch.randn(x.shape, generator=g) * 1e-2).to(torch.bfloat16).cuda()
            out.append(_call(block, x, gy))
        runs.append(out)
    for layer_a, layer_b in zip(*runs, strict=True):
        for a, b in zip(layer_a, layer_b, strict=True):
            assert torch.equal(a, b)


def test_a_call_waits_on_nothing_from_the_gpu(tmp_path):
    """Under torch's sync debug mode set to raise, a fused forward and backward run through;
    the reference compute (a bincount read back to size its groups) raises."""
    _, blocks = _tiny_blocks(False, "released", tmp_path)
    block = blocks[0]
    x = torch.randn(64, block.hidden_size, device="cuda").to(torch.bfloat16)
    gy = torch.randn_like(x) * 1e-2
    with torch.no_grad():
        _, w, idx = block.gate(x)
    F._autograd(F.InklingFusedFunction, block, x, idx, w, gy)  # warm: compiled, decoders checked
    torch.cuda.synchronize()
    xi = x.clone().requires_grad_(True)
    torch.cuda.set_sync_debug_mode("error")
    try:
        out = F.InklingFusedFunction.apply(xi, idx, w, block)
        out.backward(gy)
        with pytest.raises(RuntimeError, match="synchroniz"):
            _ManagedExpertFunction.apply(x.clone().requires_grad_(True), idx, w, block)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert xi.grad is not None


def test_every_binary_a_run_launches_is_one_the_check_ran(monkeypatch):
    """The check at the release's sizes (rank 16, with and without dropout), then calls of 1, 7,
    512 and 1,500 tokens, dropout off and on: each compiled binary the calls launch is one the
    check launched."""
    from types import SimpleNamespace

    monkeypatch.setattr(F, "_VERDICTS", {})
    seen_check: dict = {}
    for dropout in (0.0, 0.1):
        block, *_ = _layer("release", dropout=dropout)
        block.gate = SimpleNamespace(weight=torch.empty(1, device=DEV), top_k=8)
        with F.collect_binaries() as seen:
            assert F.check(block)["path"] == "fused"
        seen_check.update(seen)
    for dropout in (0.0, 0.1):
        for tokens in (1, 7, 512, 1500):
            block, x, idx, w, gy = _layer("release", dropout=dropout, tokens=tokens, seed=tokens)
            with F.collect_binaries() as seen:
                F._autograd(F.InklingFusedFunction, block, x, idx, w, gy)
            assert seen and set(seen) <= set(seen_check), (dropout, tokens,
                                                           set(seen.values()))
    # an evaluation of a run that drops: the adapter in eval mode, no grad, after a check with
    # dropout alone
    monkeypatch.setattr(F, "_VERDICTS", {})
    block, x, idx, w, gy = _layer("release", dropout=0.1)
    block.gate = SimpleNamespace(weight=torch.empty(1, device=DEV), top_k=8)
    with F.collect_binaries() as seen_drop:
        assert F.check(block)["path"] == "fused"
    block.adapter.eval()
    with F.collect_binaries() as seen, torch.no_grad():
        F.InklingFusedFunction.apply(x, idx, w, block)
    assert seen and set(seen) <= set(seen_drop), set(seen.values())


# -- training ---------------------------------------------------------------------------------


def _train(path, streamed, compute, fmt="released", steps=3, reuse=False, hits=None):
    """``tests/moe/test_inkling2_decoder.py``'s training, with ``compute``: losses, adapters and
    optimizer state after ``steps`` updates (keyed dropout 0.05, ExpertAdamW). ``reuse``: the
    visits' expert-output reuse on (the trainer turns it on where the run has room); ``hits``: a
    list that gets the reuse's hits and the visits a forward runs."""
    from types import SimpleNamespace

    from poros.moe.load import load_moe_streamed
    from poros.moe.prepare import MoeConfig, prepare_moe, streaming_config
    from poros.train.expert_adamw import build_optimizer

    model = load_moe_streamed(str(path), torch.bfloat16,
                              **({"expert_format": "nf4"} if fmt == "nf4" else {}))
    store = model._poros_moe_store
    knobs = dict(lora_dropout=0.05, device="cuda", expert_compute=compute)
    config = (streaming_config(model.config, store=store, **knobs) if streamed
              else MoeConfig(streamed=False, look_ahead=0, **knobs))
    report = prepare_moe(model, config)
    assert report.expert_compute == compute, report.expert_compute_reason
    tiny.randomize_lora_b(model)
    blocks = [m for m in model.modules() if isinstance(m, ManagedMoeBlock)]
    if reuse:
        for block in blocks:
            block.reuse_remat_output = block.remat_keyed
    model.train()
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    opt = build_optimizer(named, SimpleNamespace(
        learning_rate=1e-2, adam_beta1=0.9, adam_beta2=0.999, adam_epsilon=1e-8,
        weight_decay=0.01, seed=1234))
    ids = tiny.ids().cuda()
    torch.manual_seed(2)
    losses = []
    for _ in range(steps):
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(loss.detach().cpu())
    state = [t.detach().cpu() for _, p in named for t in opt.state[p].values()
             if isinstance(t, torch.Tensor)]
    if hits is not None:
        hits += [sum(b.remat_hits for b in blocks),
                 len(model.get_decoder().poros_visit_runner.schedule)]
    return losses, [p.detach().cpu() for _, p in named], state


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(-1).view(torch.uint8)


def _same(a, b) -> bool:
    return all(len(x) == len(y) > 0 and all(
        u.dtype == v.dtype and torch.equal(_bytes(u), _bytes(v))
        for u, v in zip(x, y, strict=True)) for x, y in zip(a, b, strict=True))


@pytest.mark.parametrize("fmt", ["released", "nf4"])
def test_the_fused_compute_trains_streamed_as_resident_and_near_the_reference(fmt, tmp_path):
    path = tmp_path / "tiny"
    path.mkdir()
    tiny.write_released(path)
    fused = {streamed: _train(path, streamed, "fused", fmt) for streamed in (True, False)}
    assert _same(fused[True], fused[False])
    assert _same(_train(path, True, "fused", fmt), fused[True])  # a repeat
    reference = _train(path, True, "reference", fmt)
    # the first loss comes from the same adapters: the computes' difference alone (bf16
    # rounding); the later ones also carry where each compute's updates took the adapters
    # (learning rate 1e-2, three updates)
    (first, *later), (want, *want_later) = fused[True][0], reference[0]
    assert abs(first.item() - want.item()) <= 1e-2 * abs(want.item()), (first, want)
    for a, b in zip(later, want_later, strict=True):
        assert abs(a.item() - b.item()) <= 5e-2 * abs(b.item()), (a.item(), b.item())
    assert not _same(fused[True], reference)  # another compute: other bits


@pytest.mark.parametrize("streamed", [True, False])
def test_reusing_the_forward_s_fused_experts_changes_no_bit(streamed, tmp_path):
    """With the visits' expert-output reuse on, each visit's recompute takes its forward's fused
    output instead of computing it (one hit a visit) and the run ends on the same losses,
    adapters and optimizer state, bit for bit, as with it off."""
    path = tmp_path / "tiny"
    path.mkdir()
    tiny.write_released(path)
    hits: list = []
    reused = _train(path, streamed, "fused", reuse=True, hits=hits)
    assert hits[0] == 3 * hits[1] > 0
    assert _same(reused, _train(path, streamed, "fused"))


def _asserted_trainer(base, out, monkeypatch, **overrides):
    from poros.train.trainer import PorosTrainer

    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", "inkling2_loop,inkling2_loop_text")
    knobs = dict(output_dir=str(out), max_steps=2, save_steps=0, progress=False,
                 gradient_accumulation_steps=2)
    return PorosTrainer.from_pretrained(str(base), **{**knobs, **overrides})


def _loader(n, seq=16):
    rows = [{"input_ids": x, "labels": x.clone()} for x in tiny.ids(n, seq)]
    return torch.utils.data.DataLoader(rows, batch_size=1)


@pytest.fixture
def base(tmp_path, monkeypatch):
    monkeypatch.delenv("POROS_USER_ASSERTED_ARCHS", raising=False)
    monkeypatch.delenv("POROS_INKLING_EXPERTS", raising=False)
    monkeypatch.setattr(F, "_VERDICTS", {})
    folder = tmp_path / "base"
    folder.mkdir()
    tiny.write_released(folder)
    return folder


@pytest.mark.usefixtures("inkling_carried")  # the visit witness: a carried family's
def test_an_asserted_run_trains_fused_and_its_witness_compares_every_backward(
        base, tmp_path, monkeypatch):
    trainer = _asserted_trainer(base, tmp_path / "a", monkeypatch)
    ran = trainer.config.ran_compute
    assert ran["moe_expert_compute"] == "fused" and ran["fused_compute"] is False
    assert ran["softcap_loss"] is True  # the chunked soft-capped loss beside the fused experts
    assert ran["fused_expert_check"]["path"] == "fused"
    runner = trainer.model.get_decoder().poros_visit_runner
    trainer.train(_loader(4))
    visits = len(runner.schedule)
    assert trainer._witness.remats_per_forward == visits
    assert trainer._witness.compared == 2 * 2 * (visits + visits)
    assert trainer._witness.mismatches == 0
    losses = list(trainer.history.losses)
    again = _asserted_trainer(base, tmp_path / "b", monkeypatch)
    again.train(_loader(4))
    assert list(again.history.losses) == losses


@pytest.mark.usefixtures("inkling_carried")  # the visit witness: a carried family's
@pytest.mark.parametrize("flipped", ["gate_up_proj", "down_proj", "down_proj_swap"])
def test_a_flipped_weight_in_the_fused_backward_stops_the_asserted_run(
        base, tmp_path, monkeypatch, flipped):
    """One bit of each decoded expert's first gate weight (or first down weight, or two
    experts' down slabs exchanged) of layer 3, in the fused backward of visit (3, 1) only: the
    visit's outputs agree, and the witness's compare of the backward's h (or the down weights'
    digest) with its recompute's stops the run, naming the visit."""
    from poros.core.errors import PorosStepCheckError

    trainer = _asserted_trainer(base, tmp_path / "a", monkeypatch, max_steps=3)
    real_backward, real_weights, state = F.experts_backward, F._weights, {"in": False, "n": 0}

    def backward(*args, **kw):
        visit = kw.get("visit")
        state["n"] += visit is not None and tuple(visit) == (3, 1)
        state["in"] = visit is not None and tuple(visit) == (3, 1) and state["n"] == 3
        try:
            return real_backward(*args, **kw)
        finally:
            state["in"] = False

    def weights(block, name):
        out = real_weights(block, name)
        if state["in"] and block.layer_idx == 3 and flipped == "down_proj_swap" \
                and name == "down_proj":
            out = out.clone()  # two experts' down slabs exchanged: every bit kept, misplaced
            out[[0, 1]] = out[[1, 0]].clone()
        elif state["in"] and block.layer_idx == 3 and name == flipped:
            out = out.clone()  # every expert's first weight: whichever the rows reach
            out.view(torch.int16)[:, 0, 0] ^= 0x0040
        return out

    monkeypatch.setattr(F, "experts_backward", backward)
    monkeypatch.setattr(F, "_weights", weights)
    with pytest.raises(PorosStepCheckError) as err:
        trainer.train(_loader(3))
    said = err.value.witness
    assert said["first_visit"] == {"layer": 3, "pass": 1} and said["step"] == 2
    assert said["first_check"] == "expert rematerialization"

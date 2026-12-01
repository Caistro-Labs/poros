"""A looped decoder (Inkling 2 Mini's tiny model) through the Mac path on the CPU, held to the
family's own resident visits bit for bit.

The Mac path runs it as visits on its own layer manager: each layer, in each pass, is one visit
boundary whose bytes the manager points at, prefetched in the visits' order, and the per-step
witness compares each visit's forward with its own recompute, keyed by (layer, pass). The
reference is tests/metal/looped_tiny.py's. Equal means ``torch.equal`` on the loss and on every
adapter gradient. It says nothing about Metal, real shapes, memory or speed.

The family is not validated: every run here is on its user's assertion (``asserted``), as a real
Mac's run of it is (``--unvalidated``). Its attention adapters are the CUDA route's, and so is its
checkpoint (adapter_weights.pt): the last tests hold the two routes' updates to each other.
"""

from __future__ import annotations

import os
import sys

import pytest

# torch's CPU BLAS on x86 (MKL) picks its GEMM kernels by where an operand happens to sit in
# memory, so the same fp32 matmul on the same values can round differently in two places of one
# process, and these tests hold two paths of a looped decoder's fp32 block attention residuals to
# each other bit for bit. They run in a process of their own with MKL's reproducible mode set
# before torch loads (tests/metal/test_looped_strict.py), never in a session whose BLAS is as a
# user's run has it. On a Mac the CPU double is a trainer like any other: poros.metal.require
# checks this Mac's stack, row and disk before anything here runs, so these are the CPU's tests.
STRICT = os.environ.get("MKL_CBWR", "").upper().endswith("STRICT")
pytestmark = [
    # the registry's own Inkling entry, read as on a Mac (tests/conftest.py)
    pytest.mark.usefixtures("registry_on_a_mac"),
    pytest.mark.skipif(sys.platform == "darwin",
                       reason="a Mac's own gate (poros.metal.require) comes first there"),
    pytest.mark.skipif(not STRICT, reason="runs in its own process with MKL_CBWR=AUTO,STRICT "
                                          "(tests/metal/test_looped_strict.py)"),
]

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("accelerate")

from torch import nn  # noqa: E402

from poros.core.arch_registry import asserted  # noqa: E402
from poros.core.config import PorosConfig  # noqa: E402
from tests.metal import looped_tiny as lt  # noqa: E402
from tests.metal import nf4_tiny  # noqa: E402

arms = nf4_tiny.arms
# The schedule of the tiny loop: 0, 1, then 2 and 3 three times, then 4, 5.
VISITS = [0, 1, 2, 3, 2, 3, 2, 3, 4, 5]


@pytest.fixture(autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    return lt.write_checkpoint(tmp_path_factory.mktemp("looped") / "source")


def _trainer(source, out, *, store="ram", steps=2, dropout=0.0, **over):
    config = PorosConfig(
        model_name_or_path=str(source), store=store, max_seq_length=lt.SEQ,
        store_path=str(out / "store"), gradient_accumulation_steps=over.pop("accum", 1),
        max_steps=steps, lora_dropout=dropout, learning_rate=1e-2, warmup_steps=0,
        save_steps=0, eval_steps=0, output_dir=str(out / "run"), progress=False, lora_rank=4,
        lora_alpha=8, **over,
    )
    with asserted(lt.KIND):
        trainer = arms.CpuDouble.from_pretrained(str(source), config=config, check_fit=False)
    torch.set_num_threads(1)  # a trainer picks its own
    return trainer


def _lora(trainer) -> dict[str, nn.Parameter]:
    return {n: p for n, p in trainer.model.named_parameters() if p.requires_grad}


def _randomize(lora) -> None:
    """lora_B starts at zero, and then no gradient of lora_A could be seen. Drawn in fp32 and
    rounded to each adapter's dtype: torch's CPU generator draws bf16 itself differently by
    release (2.10 and 2.14 give other numbers), and the same adapters on every torch keep the
    merged export's comparison on one model (on 2.10's bf16 draw the adapter moved the loss by
    0.0002, below the merge's bf16 rounding)."""
    gen = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for param in lora.values():
            param.copy_(0.03 * torch.randn(param.shape, generator=gen, dtype=torch.float32))


def _microstep(trainer, reference, pairs, batch):
    """One microstep of each from the trainer's adapter as it is now: (same loss, same grads)."""
    lora = _lora(trainer)
    with torch.no_grad():
        for name, param in lora.items():
            pairs[name].copy_(param)
            pairs[name].grad = None
            param.grad = None
    loss = trainer._forward_blockwise_adapter_model(batch)
    loss.backward()
    trainer._release_retained_forward_blocks()
    inputs = {k: v for k, v in batch.items() if k != "labels"}
    want = trainer._compute_loss(reference(**inputs).logits, batch["labels"])
    want.backward()
    return (torch.equal(loss, want),
            all(torch.equal(p.grad, pairs[n].grad) for n, p in lora.items()),
            sum(bool(p.grad.abs().sum() > 0) for p in lora.values()))


def _compare(source, trainer, batch):
    lora = _lora(trainer)
    _randomize(lora)
    scaling = trainer.config.lora_alpha / trainer.config.lora_rank
    reference, pairs = lt.reference(source, lora, scaling)
    return _microstep(trainer, reference, pairs, batch)


@pytest.mark.parametrize("padded", [None, "right", "left"], ids=["full", "right", "left"])
def test_a_microstep_is_bit_equal_to_the_family_s_resident_visits(source, tmp_path, padded):
    same_loss, same_grads, nonzero = _compare(source, _trainer(source, tmp_path), lt.batch(padded))
    assert same_loss
    assert same_grads
    # every layer's four expert factors and its attention's four LoRA pairs (q, k, v, o): no
    # gradient is vacuously equal
    assert nonzero == 6 * (4 + 8)


def test_every_update_s_gradient_is_the_reference_s(source, tmp_path):
    """Three updates: each one's gradient, from the adapter the updates before it left, is the
    reference's from the same adapter."""
    trainer = _trainer(source, tmp_path, steps=3)
    lora = _lora(trainer)
    _randomize(lora)
    reference, pairs = lt.reference(source, lora, trainer.config.lora_alpha
                                    / trainer.config.lora_rank)
    start = {n: p.detach().clone() for n, p in lora.items()}
    for step in range(3):
        same_loss, same_grads, _ = _microstep(trainer, reference, pairs, lt.batch(rows=1))
        assert same_loss and same_grads, step
        trainer._adapter_optimizer_step()
    assert any(not torch.equal(p, start[n]) for n, p in lora.items())


def _finals(trainer) -> dict:
    return {n: p.detach().clone() for n, p in _lora(trainer).items()}


def _train(source, out, **kwargs):
    trainer = _trainer(source, out, steps=2, accum=2, **kwargs)
    trainer.train(arms.token_stream(lt.VOCAB, lt.SEQ, 4), steps=2)
    return trainer


@pytest.mark.parametrize("dropout", [0.0, 0.1], ids=["no-dropout", "dropout"])
def test_streamed_from_the_file_equals_resident_and_a_repeat_is_bit_identical(
        source, tmp_path, dropout):
    """Two updates of two microsteps: every slab in RAM, every slab read from the file into one
    slot, and the RAM run again, end at the same adapter, and the witness checked every visit."""
    ram = _train(source, tmp_path / "ram", dropout=dropout)
    ssd = _train(source, tmp_path / "ssd", store="ssd", dropout=dropout)
    again = _train(source, tmp_path / "again", dropout=dropout)
    want = _finals(ram)
    for other in (ssd, again):
        got = _finals(other)
        assert all(torch.equal(got[n], want[n]) for n in want)
    for trainer in (ram, ssd, again):
        assert trainer._witness.checked == 2 * 2 * len(VISITS)
        assert trainer._witness.mismatches == 0


def test_the_witness_checks_each_visit_against_its_own_forward(source, tmp_path):
    """A loop layer's recompute in one pass compared with another pass's forward would differ:
    a visit's key is its (layer, pass)."""
    trainer = _trainer(source, tmp_path)
    loss = trainer._forward_blockwise_adapter_model(lt.batch(rows=1))
    held = sorted(trainer._witness._forward)
    assert held == sorted({(layer, p) for layer, p in trainer._visit_runner.schedule})
    loss.backward()
    assert trainer._witness._forward == {}
    assert len(trainer._witness._flags) == len(VISITS)
    trainer._witness.check(0, float(loss))
    assert trainer._witness.mismatches == 0


def test_a_visit_whose_recompute_differs_stops_the_run(source, tmp_path):
    """A second pass's forward of a loop layer made to differ from its recompute: the witness
    stops the step and names that layer."""
    from poros.core.errors import PorosStepCheckError

    trainer = _trainer(source, tmp_path)
    layer = trainer.block_manager.transformer_layers[3][1]
    real = layer.forward

    def once_off(hidden, *args, **kwargs):
        out = real(hidden, *args, **kwargs)
        if not torch.is_grad_enabled() and layer.poros_visit_pass == 1:
            out = out + 1
        return out

    layer.forward = once_off
    loss = trainer._forward_blockwise_adapter_model(lt.batch(rows=1))
    loss.backward()
    with pytest.raises(PorosStepCheckError):
        trainer._witness.check(0, float(loss))
    assert trainer._witness.mismatches == 1


def test_the_bytes_are_read_ahead_in_the_visits_order(source, tmp_path):
    """From the file, one slot: after the first read, every layer a visit asks for is the one read
    ahead for it, forward and back, across the passes' turns, and none is read ahead for nothing
    (the source's own counters); after an evaluation, the schedule is found again at once."""
    trainer = _trainer(source, tmp_path, store="ssd")
    layers = trainer.block_manager.source

    def microstep():
        loss = trainer._forward_blockwise_adapter_model(lt.batch(rows=1))
        loss.backward()

    for _ in range(2):
        microstep()
    stats = dict(layers.stats)
    # 10 visits forward and 10 back, less the turn's layer still in the slot, and the second
    # microstep's first layer is the one the first ended on
    assert stats["reads"] == 2 * (2 * len(VISITS) - 1) - 1
    assert stats["sync_reads"] == 1 and stats["prefetch_dropped"] == 0
    trainer.model.eval()
    with torch.no_grad():
        trainer._forward_eval_logits(lt.batch(rows=1))
    trainer.model.train()
    before = dict(layers.stats)
    microstep()
    after = layers.stats
    assert after["sync_reads"] - before["sync_reads"] == 1
    assert after["prefetch_dropped"] == before["prefetch_dropped"]


def test_an_evaluation_is_the_family_s_own_forward(source, tmp_path):
    trainer = _trainer(source, tmp_path)
    lora = _lora(trainer)
    _randomize(lora)
    reference, _ = lt.reference(source, lora, 2.0)
    batch = lt.batch("right")
    trainer.model.eval()
    reference.eval()
    with torch.no_grad():
        got = trainer._forward_eval_blockwise(batch)
        want = trainer._compute_loss(reference(input_ids=batch["input_ids"],
                                               attention_mask=batch["attention_mask"]).logits,
                                     batch["labels"])
    assert torch.equal(got, want)
    assert trainer._witness._forward == {}


# -- The released checkpoint ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def released(tmp_path_factory):
    return lt.write_released_pair(tmp_path_factory.mktemp("released"))


def test_the_released_checkpoint_trains_bit_equal_to_its_resident_visits(released, tmp_path):
    """The released checkpoint through the Mac path, on its user's assertion of the wrapper's
    family, against the reference on the decoded model."""
    source, decoded = released
    config = PorosConfig(
        model_name_or_path=str(source), store="ram", max_seq_length=lt.SEQ,
        store_path=str(tmp_path / "store"), gradient_accumulation_steps=1, max_steps=1,
        lora_dropout=0.0, learning_rate=1e-2, warmup_steps=0, save_steps=0, eval_steps=0,
        output_dir=str(tmp_path / "run"), progress=False, lora_rank=4, lora_alpha=8,
    )
    with asserted("inkling2_loop"):
        trainer = arms.CpuDouble.from_pretrained(str(source), config=config, check_fit=False)
    torch.set_num_threads(1)
    same_loss, same_grads, nonzero = _compare(decoded, trainer, lt.batch("right"))
    assert same_loss and same_grads and nonzero == 6 * (4 + 8)


def test_the_gate_arms_record_every_visit_as_a_layer(source, tmp_path):
    """The gate arms' recorder (scripts/metal/arms.py) on a looped decoder: each microstep writes
    one layer record per visit, in the schedule's order, every surface taken (the cotangent and
    the parameter gradient from the visit's backward), and the same records twice over in a
    repeat. Its one-graph arm is refused: it could not compare bit for bit."""

    class Writer:
        def __init__(self):
            self.layers, self.steps = [], 0

        def layer(self, microstep, layer, **surfaces):
            self.layers.append((microstep, layer, {k: v["b2"] for k, v in surfaces.items()}))

        def microstep(self, microstep, **surfaces):
            self.steps += 1

    def record(out):
        trainer = _trainer(source, out, steps=1, accum=2)
        writer = Writer()
        forward = trainer._forward_blockwise_adapter_model
        arms.Recorder(trainer, writer, forward, len(trainer._visit_runner.schedule))
        trainer.train(arms.token_stream(lt.VOCAB, lt.SEQ, 2), steps=1)
        return trainer, writer

    trainer, writer = record(tmp_path / "a")
    assert writer.steps == 2
    assert [(m, v) for m, v, _ in writer.layers] == [(m, v) for m in range(2)
                                                     for v in range(len(VISITS))]
    from poros.metal.capture import capture

    for _, _, surfaces in writer.layers:
        assert sorted(surfaces) == ["cotangent", "input", "lora_grad", "output", "rng"]
        assert surfaces["lora_grad"] != capture({})["b2"]  # the visit's adapter, not nothing
    _, again = record(tmp_path / "b")
    assert again.layers == writer.layers
    with pytest.raises(ValueError, match="one-graph"):
        arms._one_graph(trainer, lt.batch(rows=1))


# -- A save and a resume -------------------------------------------------------------------------


@pytest.mark.parametrize("store", ["ram", "ssd"])
def test_a_stopped_run_resumes_to_the_bytes_of_one_that_never_stopped(source, tmp_path, store):
    """Four updates of two microsteps with dropout, stopped after two and resumed from its
    checkpoint, end at the adapter and the optimizer state of the run that never stopped. The
    checkpoint is the CUDA route's: adapter_weights.pt, every trainable tensor by its name."""
    from poros.core.errors import PorosCancelledError

    def trainer(out):
        made = _trainer(source, out, store=store, steps=4, accum=2, dropout=0.1)
        made.config.save_steps = 2
        return made

    whole = trainer(tmp_path / "whole")
    whole.train(arms.token_stream(lt.VOCAB, lt.SEQ, 8), steps=4)
    first = trainer(tmp_path / "split")
    with pytest.raises(PorosCancelledError) as stopped:
        first.train(arms.token_stream(lt.VOCAB, lt.SEQ, 8), steps=4,
                    should_stop=lambda: first.global_step == 2)
    saved = torch.load(f"{stopped.value.checkpoint}/adapter_weights.pt", weights_only=True)
    assert sorted(saved) == sorted(_lora(first)) and len(saved) == 6 * (4 + 8)
    again = trainer(tmp_path / "split")
    again.train(arms.token_stream(lt.VOCAB, lt.SEQ, 8), steps=4,
                resume_from=stopped.value.checkpoint)
    assert again.global_step == whole.global_step
    assert again.history.losses == whole.history.losses[len(whole.history.losses)
                                                         - len(again.history.losses):]
    mine, theirs = _lora(again), _lora(whole)
    for name, param in theirs.items():
        assert torch.equal(param, mine[name]), name
        a, b = whole.optimizer.state[param], again.optimizer.state[mine[name]]
        assert a.keys() == b.keys() and ("remainder" in a) == (param.dtype == torch.bfloat16)
        for key in a:
            assert torch.equal(a[key], b[key]), (name, key)
    assert again._witness.mismatches == 0 and again._witness.checked > 0


# -- The same update as the CUDA route's, on the CPU ----------------------------------------------


@pytest.fixture
def validated(monkeypatch):
    """Inkling 2 Mini as validated on every machine, for the test only: the CUDA route then
    trains it with no on-card check, as test_inkling2_trainer.py does, whatever platform the
    registry reads (this module reads it as a Mac's: registry_on_a_mac)."""
    import dataclasses

    import poros.core.arch_registry as registry

    for name in ("inkling2_loop", "inkling2_loop_text"):
        spec = dataclasses.replace(registry._BUILTIN_ARCHITECTURES[name], status="validated",
                                   mac=True)
        monkeypatch.setitem(registry._BUILTIN_ARCHITECTURES, name, spec)
        monkeypatch.setitem(registry._ARCHITECTURES, name, spec)


def _max_rel(got: torch.Tensor, want: torch.Tensor) -> float:
    """The largest difference relative to the largest value (0 where both are all zeros)."""
    got, want = got.detach().double(), want.detach().double()
    return float((got - want).abs().max() / want.abs().max().clamp_min(1e-30))


def _l2_rel(got: list, want: list) -> float:
    """Relative L2 over every tensor of the two lists, flattened together."""
    g = torch.cat([t.detach().double().flatten() for t in got])
    w = torch.cat([t.detach().double().flatten() for t in want])
    return float((g - w).norm() / w.norm().clamp_min(1e-30))


def _two_routes(released, tmp_path, monkeypatch) -> list[dict]:
    """The released checkpoint on the Mac path's CPU double and on the CUDA route on the CPU
    (poros.moe, experts held as NF4, the reference expert compute), three updates from the same
    initial bytes, each update started on both from the Mac's adapters and optimizer state (so a
    step's difference is measured, not three steps' compounded). Per update: whether the head's
    logits are bit-equal; how far apart the two heads' gradients with respect to those fp32
    logits are (``_max_rel``) and the losses (relative); and, relative L2 over all of them, the
    adapter gradients and, after the step, the adapters and the optimizer state."""
    from poros.core.fused import head as fused_head
    from poros.train.trainer import PorosTrainer

    source, _ = released
    common = dict(model_name_or_path=str(source), max_seq_length=lt.SEQ,
                  gradient_accumulation_steps=1, max_steps=3, lora_dropout=0.0,
                  learning_rate=1e-2, warmup_steps=0, save_steps=0, eval_steps=0,
                  progress=False, lora_rank=4, lora_alpha=8)
    mac = arms.CpuDouble.from_pretrained(str(source), config=PorosConfig(
        **common, store="ram", store_path=str(tmp_path / "store"),
        output_dir=str(tmp_path / "mac")), check_fit=False)
    cuda = PorosTrainer.from_pretrained(str(source), config=PorosConfig(
        **common, output_dir=str(tmp_path / "cuda"), moe_expert_format="nf4"), check_fit=False)
    torch.set_num_threads(1)
    assert mac.block_manager is not None and cuda.block_manager is None
    mine, theirs = _lora(mac), _lora(cuda)
    assert {n: p.shape for n, p in mine.items()} == {n: p.shape for n, p in theirs.items()}
    assert len(mine) == 6 * (4 + 8)
    assert all(torch.equal(p, theirs[n]) for n, p in mine.items())

    seen: dict = {}

    def mac_logits(module, args, out):  # the Mac head's fp32 logits (the .float() it takes next
        out = out.float()                # is then a no-op) and their gradient
        seen["mac_logits"] = out.detach().clone()
        out.register_hook(lambda g: seen.__setitem__("mac_grad", g.detach().clone()))
        return out

    real_ce = fused_head.softcap_ce_

    def cuda_ce(lc, tgt, valid, softcap):  # the CUDA route's: in place, logits in, gradient out
        seen["cuda_logits"], seen["valid"] = lc.detach().clone(), valid.clone()
        total = real_ce(lc, tgt, valid, softcap)
        seen["cuda_grad"] = lc.detach().clone()
        return total

    hook = mac._get_lm_head().register_forward_hook(mac_logits)
    monkeypatch.setattr(fused_head, "softcap_ce_", cuda_ce)
    out = []
    try:
        for update in range(3):
            for param in (*mine.values(), *theirs.values()):
                param.grad = None
            seen.clear()
            batch = lt.batch("right")
            loss = mac._forward_blockwise_adapter_model(batch)
            loss.backward()
            mac._release_retained_forward_blocks()
            want = cuda._forward_blockwise_adapter_model(batch)
            want.backward()
            n = seen["valid"].sum()  # the mean's divisor: the Mac's gradient carries 1/n
            got = seen["mac_grad"].reshape(seen["cuda_grad"].shape) * n
            row = dict(
                logits_equal=torch.equal(seen["mac_logits"].reshape(seen["cuda_logits"].shape),
                                         seen["cuda_logits"]),
                logit_grad=_max_rel(got, seen["cuda_grad"]),
                loss=abs(loss.item() - want.item()) / abs(want.item()),
                grads=_l2_rel([p.grad for p in mine.values()], [theirs[k].grad for k in mine]))
            mac._adapter_optimizer_step()
            cuda._adapter_optimizer_step()
            row["adapters"] = _l2_rel(list(mine.values()), [theirs[k] for k in mine])
            sa, sb = [], []
            for name, param in mine.items():  # every entry: the moments, the remainder, the step
                a, b = mac.optimizer.state[param], cuda.optimizer.state[theirs[name]]
                assert a.keys() == b.keys(), (update, name)
                assert ("remainder" in a) == (param.dtype == torch.bfloat16), (update, name)
                for key in a:
                    if key != "step" and torch.is_tensor(a[key]) and a[key].is_floating_point():
                        sa.append(a[key])
                        sb.append(b[key])
                    else:
                        assert (torch.equal(a[key], b[key]) if torch.is_tensor(a[key])
                                else a[key] == b[key]), (update, name, key)
            row["state"] = _l2_rel(sa, sb)
            out.append(row)
            with torch.no_grad():  # the next update starts both routes from the Mac's state
                for name, param in mine.items():
                    theirs[name].copy_(param)
                    a, b = mac.optimizer.state[param], cuda.optimizer.state[theirs[name]]
                    for key in a:
                        if torch.is_tensor(a[key]):
                            b[key].copy_(a[key])
                        else:
                            b[key] = a[key]
    finally:
        hook.remove()
    return out


#: The two routes' heads are two implementations of the soft-capped cross-entropy: the Mac's
#: whole logits through F.cross_entropy and autograd (exp of log_softmax; * 30, tanh_backward,
#: / 30), the CUDA route's softcap_ce_ (exp(z - logsumexp(z)); * (1 - tanh^2)). Their fp32
#: gradients with respect to the same logits differ by rounding in about a quarter of the
#: elements (1,063 of 3,840 at update 0 on an x86 with AVX-512). Both cast that gradient to bf16
#: before the head's backward GEMM, and the routes agreed bit for bit only where that rounding
#: absorbed the difference: with ATen's scalar kernels (ATEN_CPU_CAPABILITY=default) one element
#: sits on a bf16 rounding midpoint, rounds the other way, and the step differs from there. So
#: the routes are held to each other within 3 times the worst measured over ATen's dispatch
#: (default, avx2, avx512) x oneDNN's (SSE41, AVX2, the CPU's own), on torch 2.10.0 and 2.14.1,
#: three updates each:
#:   logit gradient 1.20e-7, loss 1.32e-7 (every setting);
#:   adapter gradients 5.03e-3, adapters after the step 7.65e-3, optimizer state 5.84e-3
#:   (ATen default only; 0 on every other setting).
#: The logits are bit-equal on every setting. The public claim is narrower (docs/training.md:
#: a Mac's results differ from a CUDA run's); each route against its own repeat, and streamed
#: against resident, stay bit for bit in the tests above.
CROSS_ROUTE = {"logit_grad": 3.6e-7, "loss": 4.0e-7, "grads": 1.6e-2, "adapters": 2.3e-2,
               "state": 1.8e-2}


def test_the_mac_path_trains_the_cuda_route_s_update_to_rounding(released, tmp_path, validated,
                                                                  monkeypatch):
    """The released checkpoint on the Mac path's CPU double and on the CUDA route on the CPU: the
    same 72 adapter tensors by name and shape, the same initial bytes, bit-equal head logits,
    and, update by update, the two heads' logit gradients, the loss, the adapter gradients, the
    adapters and the optimizer state within CROSS_ROUTE (the optimizer's keys, the remainder of a
    bf16 adapter and the step count equal)."""
    for update, row in enumerate(_two_routes(released, tmp_path, monkeypatch)):
        assert row["logits_equal"], update
        for key, bound in CROSS_ROUTE.items():
            assert row[key] < bound, (update, key, row)


# -- Keeping the loop layers on the device -------------------------------------------------------


def _disk_reads(stats: dict) -> int:
    return stats["prefetch_hits"] + stats["sync_reads"]


@pytest.mark.parametrize("keep, disk, kept_hits", [
    # none kept: as test_the_bytes_are_read_ahead_in_the_visits_order counts them
    ("0", 2 * (2 * len(VISITS) - 1) - 1, 0),
    # layer 2 kept (read once): layer 3, between its visits, stays in the slot, so a microstep
    # reads 0, 1, 3, 4, 5 forward and 4, 3, 1, 0 back, and the second starts where it ended
    ("1", 1 + 9 + 8, 2 * 6),
    # both loop layers kept: 0, 1, 4, 5 forward, 4, 1, 0 back
    ("2", 2 + 7 + 6, 2 * 12),
])
def test_kept_loop_layers_are_read_once_and_the_rest_ahead(source, tmp_path, monkeypatch, keep,
                                                           disk, kept_hits):
    """From the file, the loop layers kept on the device (KEEP_LAYERS_ENV, the most visited
    first) are read once for the run; every other layer a visit asks for is still the one read
    ahead for it, past the kept ones, and nothing is read ahead for nothing."""
    from poros.metal import KEEP_LAYERS_ENV

    monkeypatch.setenv(KEEP_LAYERS_ENV, keep)
    trainer = _trainer(source, tmp_path, store="ssd")
    layers = trainer.block_manager.source
    assert sorted(layers.kept) == [2, 3][: int(keep)]
    assert trainer.compute.ran["mac_kept_layers"] == [2, 3][: int(keep)]
    for _ in range(2):
        loss = trainer._forward_blockwise_adapter_model(lt.batch(rows=1))
        loss.backward()
    stats = layers.stats
    assert (_disk_reads(stats), stats["cache_hits"]) == (disk, kept_hits)
    assert stats["sync_reads"] == 1 + int(keep) and stats["prefetch_dropped"] == 0
    assert stats["reads"] == disk + kept_hits and stats["cache"] == (keep != "0")


@pytest.mark.parametrize("keep", ["1", "2"])
def test_keeping_loop_layers_changes_no_byte(source, tmp_path, monkeypatch, keep):
    """Two updates of two microsteps with dropout, from the file with loop layers kept, end at
    the adapter of the run that holds every slab in RAM."""
    from poros.metal import KEEP_LAYERS_ENV

    ram = _train(source, tmp_path / "ram", dropout=0.1)
    monkeypatch.setenv(KEEP_LAYERS_ENV, keep)
    kept = _train(source, tmp_path / "kept", store="ssd", dropout=0.1)
    assert len(kept.block_manager.source.kept) == int(keep)
    want, got = _finals(ram), _finals(kept)
    assert all(torch.equal(got[n], want[n]) for n in want)
    assert kept._witness.checked == 2 * 2 * len(VISITS) and kept._witness.mismatches == 0


def test_no_layer_is_kept_off_a_mac_s_gpu_or_from_ram(source, tmp_path, monkeypatch):
    """Without the developer's say, the CPU keeps none (the arithmetic is a Mac's); RAM holds
    every slab already, so it keeps none even when told."""
    from poros.metal import KEEP_LAYERS_ENV

    ssd = _trainer(source, tmp_path / "ssd", store="ssd")
    assert ssd.block_manager.source.kept == {} and "mac_kept_layers" not in ssd.compute.ran
    monkeypatch.setenv(KEEP_LAYERS_ENV, "2")
    ram = _trainer(source, tmp_path / "ram", store="ram")
    assert not hasattr(ram.block_manager.source, "kept")
    assert "mac_kept_layers" not in ram.compute.ran


def test_a_device_with_no_room_for_the_kept_layers_streams_them_and_says_why(
        source, tmp_path, monkeypatch):
    """The second kept slab's allocation fails as MPS's allocator fails: the one kept already is
    freed, none is kept, the source and the run's record say why, and the run trains from the
    file to the RAM run's adapter bit for bit."""
    from poros.metal import KEEP_LAYERS_ENV
    from poros.metal import source as source_mod

    ram = _train(source, tmp_path / "ram", dropout=0.1)
    real, calls = torch.empty, []

    def empty(*args, **kwargs):
        if kwargs.get("dtype") is torch.uint8 and kwargs.get("device") is not None:
            calls.append(args)
            if len(calls) == 2:
                raise RuntimeError("MPS backend out of memory (MPS allocated: 9 GB, max allowed: "
                                   "12 GB). Tried to allocate 1 MB on private pool.")
        return real(*args, **kwargs)

    monkeypatch.setenv(KEEP_LAYERS_ENV, "2")
    monkeypatch.setattr(source_mod.torch, "empty", empty)
    trainer = _trainer(source, tmp_path / "fell", store="ssd", steps=2, accum=2, dropout=0.1)
    monkeypatch.setattr(source_mod.torch, "empty", real)
    layers = trainer.block_manager.source
    assert len(calls) == 2 and layers.kept == {}
    assert layers.fallback_reason and layers.stats["fallback_reason"] == layers.fallback_reason
    ran = trainer.compute.ran
    assert ran["mac_kept_layers"] == []
    assert ran["mac_kept_layers_fallback"] == layers.fallback_reason
    trainer.train(arms.token_stream(lt.VOCAB, lt.SEQ, 4), steps=2)
    want, got = _finals(ram), _finals(trainer)
    assert all(torch.equal(got[n], want[n]) for n in want)


def test_another_error_while_keeping_is_raised(source, tmp_path, monkeypatch):
    from poros.metal import KEEP_LAYERS_ENV
    from poros.metal import source as source_mod

    real = torch.empty

    def empty(*args, **kwargs):
        if kwargs.get("dtype") is torch.uint8 and kwargs.get("device") is not None:
            raise RuntimeError("a disk read failed")
        return real(*args, **kwargs)

    trainer = _trainer(source, tmp_path, store="ssd")
    monkeypatch.setenv(KEEP_LAYERS_ENV, "1")
    monkeypatch.setattr(source_mod.torch, "empty", empty)
    with pytest.raises(RuntimeError, match="a disk read failed"):
        trainer._keep_loop_layers_on_metal([layer for layer, _ in
                                            trainer._visit_runner.schedule])


@pytest.mark.parametrize("said, planned, asked", [
    (None, 1, 1),  # the plan's count, at the run's length and rank
    ("2", 1, 1),  # the developer's knob cannot raise it on a Mac
    ("0", 1, 0),  # it can lower it
])
def test_on_a_mac_s_gpu_the_plan_caps_the_kept_layers(source, tmp_path, monkeypatch, said,
                                                       planned, asked):
    from types import SimpleNamespace

    from poros.metal import KEEP_LAYERS_ENV, table

    trainer = _trainer(source, tmp_path, store="ssd")
    seen, told = {}, []
    monkeypatch.setattr(table, "layers_to_keep", lambda model, seq, cls, rank, *shape: seen.update(
        seq=seq, rank=rank, shape=shape) or planned)
    monkeypatch.setattr(trainer.block_manager, "keep", lambda layers: told.append(layers) or [])
    monkeypatch.setattr(trainer, "device", SimpleNamespace(type="mps"))
    if said is None:
        monkeypatch.delenv(KEEP_LAYERS_ENV, raising=False)
    else:
        monkeypatch.setenv(KEEP_LAYERS_ENV, said)
    trainer._keep_loop_layers_on_metal([layer for layer, _ in trainer._visit_runner.schedule])
    shape = (trainer.config.per_device_batch_size, trainer.config.gradient_accumulation_steps)
    assert seen == {"seq": lt.SEQ, "rank": 4, "shape": shape} and told == [[2, 3][:asked]]


def test_a_mac_run_records_its_nf4_experts_and_a_start_from_it_holds_them_so(
        source, tmp_path):
    """Its checkpoint says moe_expert_format nf4 (the pack's NF4, re-rounded from the release):
    a Mac accepts the record when it reopens the run, and a run elsewhere that starts from the
    adapter takes nf4 or is refused another format (poros.preflight.resume)."""
    from poros import metal
    from poros.core.errors import PorosConfigError
    from poros.preflight import resume

    config = PorosConfig(
        model_name_or_path=str(source), store="ram", max_seq_length=lt.SEQ,
        store_path=str(tmp_path / "store"), gradient_accumulation_steps=1, max_steps=1,
        lora_dropout=0.0, learning_rate=1e-2, warmup_steps=0, save_steps=1, eval_steps=0,
        output_dir=str(tmp_path / "run"), progress=False, lora_rank=4, lora_alpha=8)
    with asserted(lt.KIND):
        trainer = arms.CpuDouble.from_pretrained(str(source), config=config, check_fit=False)
    torch.set_num_threads(1)
    trainer.train(arms.token_stream(lt.VOCAB, lt.SEQ, 1), steps=1)
    assert trainer.config.moe_expert_format == "nf4"
    from pathlib import Path

    ckpt = Path(trainer._save_checkpoint())
    saved = __import__("json").loads((ckpt / "poros_config.json").read_text())
    assert saved["moe_expert_format"] == "nf4"
    metal.validate(PorosConfig(model_name_or_path=str(source),
                               moe_expert_format=saved["moe_expert_format"]))
    with pytest.raises(PorosConfigError, match="moe_expert_format"):
        metal.validate(PorosConfig(model_name_or_path=str(source),
                                   moe_expert_format="released"))
    other = PorosConfig(model_name_or_path=str(source), init_adapter=str(ckpt),
                        moe_expert_format="released")
    clash = resume.start_clash(str(ckpt), other)
    assert clash is not None and "nf4" in str(clash)
    adopting = PorosConfig(model_name_or_path=str(source), init_adapter=str(ckpt))
    resume.start_from(adopting, adopt=("lora_rank",))
    assert adopting.moe_expert_format == "nf4"


def test_a_merged_export_of_a_mac_run_is_the_family_s_merge(released, tmp_path, monkeypatch):
    """A Mac run's checkpoint (experts' and attention's adapters, adapter_weights.pt) merges
    through the family's own exporter with the run's recorded nf4, not the generic expert-only
    merge, which refuses the attention's tensors."""
    import json

    from safetensors import safe_open

    from poros import metal
    from poros.metal.export import merged

    source, _ = released
    config = PorosConfig(
        model_name_or_path=str(source), store="ram", max_seq_length=lt.SEQ,
        store_path=str(tmp_path / "store"), gradient_accumulation_steps=1, max_steps=1,
        lora_dropout=0.0, learning_rate=1e-2, warmup_steps=0, save_steps=1, eval_steps=0,
        output_dir=str(tmp_path / "run"), progress=False, lora_rank=4, lora_alpha=8)
    with asserted("inkling2_loop"):
        trainer = arms.CpuDouble.from_pretrained(str(source), config=config, check_fit=False)
    torch.set_num_threads(1)
    lora = _lora(trainer)
    _randomize(lora)
    trainer.train(arms.token_stream(lt.VOCAB, lt.SEQ, 1), steps=1)
    from pathlib import Path

    ckpt = Path(trainer._save_checkpoint())
    monkeypatch.setattr(metal, "settle", lambda config: None)
    merged(trainer.config, ckpt, tmp_path / "merged")
    index = json.loads((tmp_path / "merged" / "model.safetensors.index.json").read_text())
    names = index["weight_map"]
    assert not json.loads((tmp_path / "merged" / "config.json").read_text()).get(
        "quantization_config")

    def read(folder, name):
        with safe_open(str(folder / names[name]), "pt") as f:
            return f.get_tensor(name)

    attention = "model.llm.layers.0.attn.wq_du.weight"  # the q projection, released name
    base = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(str(source / base[attention]), "pt") as f:
        before = f.get_tensor(attention)
    assert not torch.equal(read(tmp_path / "merged", attention).float(), before.float())


def test_the_mac_s_gather_is_torch_s_own_bit_for_bit(source, tmp_path):
    """poros.metal.looped.gather: the forward on the device, the VJP torch's own scatter-add on
    the CPU (MPS has no deterministic one): the same bits as ``Tensor.gather``'s, with repeated
    indices and signed zeros among the gradients; and the Mac path gives every relative-position
    bias and router of the looped decoder that gather (the comparisons above run through it)."""
    from poros.metal import looped
    from poros.moe.inkling2.modeling import RelativePositionBias, TopKRouter

    gen = torch.Generator().manual_seed(11)
    for shape, dim, index_shape in (((2, 3, 5, 7), -1, (2, 3, 5, 9)), ((6, 12), 1, (6, 4))):
        x = torch.randn(shape, generator=gen, dtype=torch.float32)
        index = torch.randint(0, shape[dim], index_shape, generator=gen)  # repeats, as the clamp
        g = torch.randn(index_shape, generator=gen)
        g[..., 0] = -0.0
        a, b = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
        ya, yb = looped.gather(a, dim, index), b.gather(dim, index)
        ya.backward(g)
        yb.backward(g)
        assert torch.equal(ya, yb)
        assert torch.equal(a.grad.view(torch.int32), b.grad.view(torch.int32))
    trainer = _trainer(source, tmp_path)
    took = [m for m in trainer.model.modules() if isinstance(m, (RelativePositionBias, TopKRouter))]
    assert took and all(m.forward.__func__ in (looped._relative_position_bias, looped._router)
                        for m in took)


@pytest.mark.parametrize("batch, heads, q, k, extent", [(1, 24, 9, 9, 4), (2, 3, 7, 11, 5)])
def test_the_bias_index_crosses_once_per_table_and_scatters_the_same_bits(batch, heads, q, k,
                                                                         extent):
    """The relative-position bias's index is one clamped distance table expanded over the batch
    and heads (stride 0): it is copied to the CPU at the table's size and expanded there, and the
    gradient is the stock gather's bit for bit, repeated indices (the clamp's) and all."""
    from poros.metal import looped

    gen = torch.Generator().manual_seed(13)
    distance = (torch.arange(q)[:, None] - torch.arange(k)[None, :])
    index = distance.clamp(0, extent - 1).expand(batch, heads, -1, -1)
    moved = looped.to_cpu_index(index)
    assert torch.equal(moved, index) and moved.shape == index.shape
    assert moved.untyped_storage().nbytes() == q * k * 8  # the table, not heads x it
    x = torch.randn(batch, heads, q, extent, generator=gen)
    g = torch.randn(batch, heads, q, k, generator=gen)
    a, b = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    looped.gather(a, -1, index).masked_fill((distance < 0) | (distance >= extent), 0.0).backward(g)
    b.gather(-1, index).masked_fill((distance < 0) | (distance >= extent), 0.0).backward(g)
    assert torch.equal(a.grad.view(torch.int32), b.grad.view(torch.int32))


def test_the_gather_s_cpu_scatter_stays_on_the_cpu_whatever_the_default_device():
    """With torch's default device set elsewhere (meta here; mps on a Mac that sets it), the
    backward's accumulator is still made on the CPU, beside its index and gradient."""
    from poros.metal import looped

    gen = torch.Generator().manual_seed(17)
    x = torch.randn(6, 12, generator=gen)
    index = torch.randint(0, 12, (6, 4), generator=gen)
    g = torch.randn(6, 4, generator=gen)
    want = x.clone().requires_grad_(True)
    want.gather(1, index).backward(g)
    got = x.clone().requires_grad_(True)
    torch.set_default_device("meta")
    try:
        looped.gather(got, 1, index).backward(g)
    finally:
        torch.set_default_device(None)
    assert got.grad.device.type == "cpu" and torch.equal(got.grad, want.grad)


def test_a_merged_export_of_a_mac_run_on_the_decoder_s_own_save(source, tmp_path, monkeypatch):
    """A base saved by the decoder itself (save_pretrained: its own names, which only a Mac
    trains): its experts and attention merged in those names against the NF4 the run saw, every
    other tensor the base's; the merged model, plain, scores the rows as the trained adapter
    does, to bf16's rounding, and far closer than the base."""
    import json
    from pathlib import Path

    from safetensors import safe_open

    from poros import metal
    from poros.metal.export import merged
    from poros.moe.inkling2.modeling import Inkling2LoopForCausalLM

    config = PorosConfig(
        model_name_or_path=str(source), store="ram", max_seq_length=lt.SEQ,
        store_path=str(tmp_path / "store"), gradient_accumulation_steps=1, max_steps=1,
        lora_dropout=0.0, learning_rate=1e-2, warmup_steps=0, save_steps=1, eval_steps=0,
        output_dir=str(tmp_path / "run"), progress=False, lora_rank=4, lora_alpha=8)
    with asserted(lt.KIND):
        trainer = arms.CpuDouble.from_pretrained(str(source), config=config, check_fit=False)
    torch.set_num_threads(1)
    _randomize(_lora(trainer))
    ckpt = Path(trainer._save_checkpoint())
    monkeypatch.setattr(metal, "settle", lambda config: None)
    merged(trainer.config, ckpt, tmp_path / "merged")
    out = tmp_path / "merged"
    names = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    base = Inkling2LoopForCausalLM.from_pretrained(source, dtype=torch.bfloat16).state_dict()

    def read(name):
        with safe_open(str(out / names[name]), "pt") as f:
            return f.get_tensor(name)

    moved = {n for n in names if not torch.equal(read(n), base[n])}
    assert any(n.endswith("self_attn.q_proj.linear.weight") for n in moved)
    assert any(n.endswith("mlp.experts.gate_up_proj") for n in moved)
    assert all(n.endswith(("_proj.linear.weight", "experts.gate_up_proj", "experts.down_proj"))
               for n in moved)
    batch = lt.batch("right")
    trainer.model.eval()
    with torch.no_grad():
        trained = trainer._forward_eval_blockwise(batch)

    def score(folder):
        model = Inkling2LoopForCausalLM.from_pretrained(folder, dtype=torch.bfloat16).eval()
        with torch.no_grad():
            logits = model(input_ids=batch["input_ids"],
                           attention_mask=batch["attention_mask"]).logits
        return trainer._compute_loss(logits, batch["labels"])

    after, before = score(out), score(source)
    assert abs(after - trained) < 0.1 * abs(before - trained), (after, before, trained)


def _native_checkpoint(source, tmp_path):
    from pathlib import Path

    config = PorosConfig(
        model_name_or_path=str(source), store="ram", max_seq_length=lt.SEQ,
        store_path=str(tmp_path / "store"), gradient_accumulation_steps=1, max_steps=1,
        lora_dropout=0.0, learning_rate=1e-2, warmup_steps=0, save_steps=1, eval_steps=0,
        output_dir=str(tmp_path / "run"), progress=False, lora_rank=4, lora_alpha=8)
    with asserted(lt.KIND):
        trainer = arms.CpuDouble.from_pretrained(str(source), config=config, check_fit=False)
    torch.set_num_threads(1)
    _randomize(_lora(trainer))
    return trainer, Path(trainer._save_checkpoint())


def test_a_native_merge_takes_only_an_nf4_run_and_its_whole_adapter(source, tmp_path,
                                                                    monkeypatch):
    """On the decoder's own save every Mac run held its experts as NF4: a record of released is
    refused rather than merged against the bf16 experts; and every attention linear the run
    attaches must bring both factors, or the merge is refused rather than written unadapted."""
    from poros import metal
    from poros.core.errors import PorosConfigError
    from poros.metal.export import NATIVE_NOT_NF4, merged

    trainer, ckpt = _native_checkpoint(source, tmp_path)
    monkeypatch.setattr(metal, "settle", lambda config: None)
    released = trainer.config.model_copy(update={"moe_expert_format": "released"})
    with pytest.raises(PorosConfigError, match=NATIVE_NOT_NF4.split("{")[0][:40]):
        merged(released, ckpt, tmp_path / "released")
    assert not (tmp_path / "released").exists()
    state = torch.load(ckpt / "adapter_weights.pt", weights_only=True)
    gone = "model.layers.3.self_attn.v_proj.linear"
    torch.save({n: t for n, t in state.items() if not n.startswith(gone + ".")},
               ckpt / "adapter_weights.pt")
    with pytest.raises(ValueError, match=f"missing.*{gone}"):
        merged(trainer.config, ckpt, tmp_path / "partial")


def test_the_visit_bound_reads_the_snapshot_the_run_resolves(source, tmp_path, monkeypatch):
    """A base whose cached config makes a short loop but whose resolved snapshot (a newer
    revision, stood in for here) makes 4,098 layer calls: refused from that snapshot's config,
    before anything is packed or a visit schedule built."""
    import json

    from poros.core.errors import PorosConfigError
    from poros.metal import load as load_mod
    from tests.moe import inkling2_tiny as tiny

    newer = tmp_path / "newer"
    newer.mkdir()
    (newer / "config.json").write_text(json.dumps(
        {**tiny.config(loop_num_passes=2047).to_dict(), "model_type": lt.KIND}))
    monkeypatch.setattr(load_mod, "fetch", lambda config, weights=False: (newer, "m", "rev2"))

    def packed(*args, **kwargs):
        raise AssertionError("packed before the bound was checked")

    monkeypatch.setattr(load_mod, "load", packed)
    with pytest.raises(PorosConfigError, match="requires 4098 decoder-layer calls"):
        _trainer(source, tmp_path)


def _stand_in_fetch(monkeypatch, folder, revision="rev2"):
    """The snapshot the run resolves, stood in for: ``folder``, at ``revision``; and the pack
    made to fail if it is reached."""
    from poros.metal import load as load_mod

    monkeypatch.setattr(load_mod, "fetch",
                        lambda config, weights=False: (folder, "m", revision))

    def packed(*args, **kwargs):
        raise AssertionError("packed before the resolved snapshot was checked")

    monkeypatch.setattr(load_mod, "load", packed)


def test_a_resolved_config_read_whole_or_the_run_stops(source, tmp_path, monkeypatch):
    """The resolved snapshot's config.json is read whole: a longer loop padded past the 1 MiB a
    config read takes elsewhere is still refused by its arithmetic; one that does not parse stops
    the run (the pack's own read would fail on it too), before anything is packed."""
    import json

    from poros import metal
    from poros.core.errors import PorosConfigError
    from tests.moe import inkling2_tiny as tiny

    newer = tmp_path / "newer"
    newer.mkdir()
    long = {**tiny.config(loop_num_passes=2047).to_dict(), "model_type": lt.KIND,
            "padding": "x" * (2 << 20)}
    (newer / "config.json").write_text(json.dumps(long))
    assert (newer / "config.json").stat().st_size > 1 << 20
    _stand_in_fetch(monkeypatch, newer)
    with pytest.raises(PorosConfigError, match="requires 4098 decoder-layer calls"):
        _trainer(source, tmp_path / "a")
    (newer / "config.json").write_text('{"model_type": ')
    with pytest.raises(PorosConfigError, match=metal.RESOLVED_UNREAD.split("{")[0][:30]):
        _trainer(source, tmp_path / "b")


@pytest.mark.usefixtures("inkling_carried")  # the not-validated refusal: a carried family's
def test_a_snapshot_of_another_family_stops_the_run_before_its_pack(tmp_path, monkeypatch):
    """A base routed as a validated qwen3_moe (its cached config) that resolves to an Inkling 2
    Mini snapshot (the family as one Poros has not validated): unasserted, the family's
    not-validated refusal; asserted, still another family than the run was checked as. A qwen3_moe
    that resolves to a newer qwen3_moe revision goes on untouched and trains to the adapter of the
    unresolved run."""
    import shutil

    from poros import metal
    from poros.core.errors import PorosArchNotValidatedError, PorosConfigError
    from tests.metal import test_moe

    moe = test_moe._checkpoint(tmp_path / "qwen", "qwen3_moe")
    inkling = lt.write_checkpoint(tmp_path / "inkling")
    with monkeypatch.context() as m:
        _stand_in_fetch(m, inkling)
        with pytest.raises(PorosArchNotValidatedError):
            test_moe._trainer(moe, tmp_path / "unasserted")
        with asserted(lt.KIND), pytest.raises(
                PorosConfigError, match=metal.RESOLVED_OTHER_FAMILY.split("{")[0][:30]):
            test_moe._trainer(moe, tmp_path / "asserted")
    want = test_moe._trainer(moe, tmp_path / "as-is")
    want.train(arms.token_stream(test_moe.VOCAB, test_moe.SEQ, 2), steps=2)
    newer = tmp_path / "qwen-newer"
    shutil.copytree(moe.source, newer)
    from poros.metal import load as load_mod

    real_fetch = load_mod.fetch
    monkeypatch.setattr(load_mod, "fetch", lambda config, weights=False: (
        newer, "m", real_fetch(config, weights=weights)[2]))
    got = test_moe._trainer(moe, tmp_path / "newer-run")
    got.train(arms.token_stream(test_moe.VOCAB, test_moe.SEQ, 2), steps=2)
    mine, theirs = test_moe._lora(got), test_moe._lora(want)
    assert mine.keys() == theirs.keys()
    assert all(torch.equal(p, theirs[n]) for n, p in mine.items())


def _stray_folders(where):
    """What a working directory may hold under a family's name: a ``qwen3_moe/`` whose
    config.json names Inkling 2 Mini, and an empty ``inkling2_loop_text/``. A family's name read
    as a path would answer from them."""
    import json

    (where / "qwen3_moe").mkdir(parents=True)
    (where / "qwen3_moe" / "config.json").write_text(json.dumps({"model_type": "inkling2_loop"}))
    (where / "inkling2_loop_text").mkdir()
    (where / "inkling2_loop").mkdir()


@pytest.mark.parametrize("stray", [False, True], ids=["plain", "stray-folders"])
def test_a_change_between_two_once_through_families_trains_as_before(tmp_path, monkeypatch,
                                                                    stray):
    """A base whose cached config says qwen3_moe and whose resolved snapshot is a real
    qwen2_moe checkpoint (both validated, neither looped) trains as it did before the resolved
    snapshot was checked: the family check stands only where a looped decoder is on a side.
    Its adapter is the one a run on the qwen2_moe checkpoint itself trains. From a working
    directory with folders named after families, the same: a family's name is never a path."""
    from tests.metal import test_moe

    if stray:
        _stray_folders(tmp_path / "cwd")
        monkeypatch.chdir(tmp_path / "cwd")
    cached = test_moe._checkpoint(tmp_path / "qwen3", "qwen3_moe")
    resolved = test_moe._checkpoint(tmp_path / "qwen2", "qwen2_moe")
    want = test_moe._trainer(resolved, tmp_path / "direct")
    want.train(arms.token_stream(test_moe.VOCAB, test_moe.SEQ, 2), steps=2)
    from poros.metal import load as load_mod

    real_fetch = load_mod.fetch
    monkeypatch.setattr(load_mod, "fetch", lambda config, weights=False: real_fetch(
        config.model_copy(update={"model_name_or_path": str(resolved.source)}), weights=weights))
    got = test_moe._trainer(cached, tmp_path / "resolved")
    assert got._routed_type == "qwen3_moe"
    assert type(got.model).__name__ == type(want.model).__name__  # the resolved model, loaded
    got.train(arms.token_stream(test_moe.VOCAB, test_moe.SEQ, 2), steps=2)
    mine, theirs = test_moe._lora(got), test_moe._lora(want)
    assert mine.keys() == theirs.keys()
    assert all(torch.equal(p, theirs[n]) for n, p in mine.items())


def test_the_schedule_s_own_config_is_checked_before_it_is_built(tmp_path, monkeypatch):
    """A local checkpoint whose config.json is replaced by a longer loop after the pre-pack
    check: the loader reads the new one, and the check on the config the visit schedule is
    built from refuses it before any schedule exists."""
    import json

    from poros.core.errors import PorosConfigError
    from poros.moe.inkling2 import visits as visits_mod
    from poros.train.trainer import PorosTrainer
    from tests.moe import inkling2_tiny as tiny

    source = lt.write_checkpoint(tmp_path / "source")
    long = {**json.loads((source / "config.json").read_text()),
            **{k: v for k, v in tiny.config(loop_num_passes=2047).to_dict().items()
               if k.startswith("loop_")}}
    real_check = PorosTrainer._check_resolved_on_metal

    def check_then_swap(self, files):
        real_check(self, files)
        (source / "config.json").write_text(json.dumps(long))

    def built(*args, **kwargs):
        raise AssertionError("the visit schedule was built")

    monkeypatch.setattr(PorosTrainer, "_check_resolved_on_metal", check_then_swap)
    monkeypatch.setattr(visits_mod, "install_visits", built)
    with pytest.raises(PorosConfigError, match="requires 4098 decoder-layer calls"):
        _trainer(source, tmp_path)


def test_an_asserted_looped_run_trains_from_a_directory_of_stray_family_folders(
        source, tmp_path, monkeypatch):
    """An asserted run of the tiny looped decoder from a working directory holding an empty
    ``inkling2_loop_text/`` (and the rest of ``_stray_folders``): its family is read from its
    configs, never from those folders, so it trains as from anywhere else."""
    _stray_folders(tmp_path / "cwd")
    monkeypatch.chdir(tmp_path / "cwd")
    from poros import metal

    assert metal.runs_visits("inkling2_loop_text") and not metal.refuses_looped("inkling2_loop")
    assert not metal.declares_visits_of("qwen3_moe")
    trainer = _trainer(source, tmp_path / "run", steps=1)
    trainer.train(arms.token_stream(lt.VOCAB, lt.SEQ, 1), steps=1)
    assert trainer._witness.checked == len(VISITS) and trainer._witness.mismatches == 0


def test_a_local_path_switched_to_another_model_before_its_load_stops_the_run(
        source, tmp_path, monkeypatch):
    """An asserted local Inkling checkpoint reached through a symlink that is switched to a
    valid Qwen MoE checkpoint after the pre-pack check: the loader loads the Qwen model, and the
    run stops on the loaded model's family before any adapter is attached."""
    from poros import metal
    from poros.core.errors import PorosConfigError
    from poros.metal import experts as experts_mod
    from poros.train.trainer import PorosTrainer
    from tests.metal import test_moe

    qwen = test_moe._checkpoint(tmp_path / "qwen", "qwen3_moe")
    link = tmp_path / "model"
    link.symlink_to(source, target_is_directory=True)
    real_check = PorosTrainer._check_resolved_on_metal

    def check_then_switch(self, files):
        real_check(self, files)
        link.unlink()
        link.symlink_to(qwen.source, target_is_directory=True)

    def attached(*args, **kwargs):
        raise AssertionError("adapters attached to the switched model")

    monkeypatch.setattr(PorosTrainer, "_check_resolved_on_metal", check_then_switch)
    monkeypatch.setattr(experts_mod, "attach_adapters", attached)
    with pytest.raises(PorosConfigError,
                       match=metal.RESOLVED_OTHER_FAMILY.split("{")[0][:30]):
        _trainer(link, tmp_path / "run")

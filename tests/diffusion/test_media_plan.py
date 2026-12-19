"""The media memory plan: each placement's predicted peak from a probe, and the choice."""

import pytest

from poros.diffusion import plan
from poros.diffusion.plan import GIB, Probe, choose, headroom

torch = pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def exact(monkeypatch):  # the arithmetic below, without the activation margin
    monkeypatch.setattr(plan, "ACTIVATION_MARGIN", 1.0)


def probe(**kw):
    # four 1 GiB blocks, 0.5 GiB activations each, 1 GiB of boundary layers, one block ahead
    base = dict(fixed=1 * GIB, peak=1 * GIB + 2 * GIB + GIB // 2 + GIB // 4,
                blocks=[GIB] * 4, activations=[GIB // 2] * 4, adapter=GIB // 8, runs=1,
                prefetch=1, seconds=1.0)
    return Probe(**{**base, **kw})


def test_each_placement_adds_what_it_holds():
    plan = choose(probe(), 100 * GIB, 100 * GIB, "auto", "auto")
    peaks = plan.candidates
    moments, rest = GIB // 4, GIB // 4
    assert peaks["resident"] == GIB + rest + moments + 4 * GIB + 4 * (GIB // 2)
    assert peaks["checkpointed"] == GIB + rest + moments + 4 * GIB + GIB // 2
    assert peaks["streamed:0"] == GIB + rest + moments + 2 * GIB + GIB // 2
    assert plan.placement == "resident" and plan.keep == 4


@pytest.mark.parametrize("room, placement, keep", [
    (8 * GIB, "checkpointed", 4),  # 6 GiB fits beside the 1 GiB headroom; resident's 8 does not
    (6 * GIB, "streamed", 1),  # 1 kept + 2 GiB of buffers: 5 GiB
    (4 * GIB, "streamed", 0),  # 4 GiB is over 3: the fewest blocks, said so
])
def test_the_fastest_placement_that_fits_the_room(room, placement, keep):
    plan = choose(probe(), room, 8 * GIB, "auto", "auto")
    assert (plan.placement, plan.keep) == (placement, keep)
    assert plan.headroom == headroom(8 * GIB) == GIB
    if room == 4 * GIB:
        assert "every placement is predicted over the budget" in plan.reason


def test_runs_add_their_moments_but_pass_one_after_another_when_resident():
    one = choose(probe(), 100 * GIB, 100 * GIB, "auto", "auto").candidates
    two = choose(probe(runs=2, adapter=GIB // 4), 100 * GIB, 100 * GIB, "auto", "auto")
    assert two.candidates["resident"] - one["resident"] == GIB // 4


def test_named_kept_blocks_stream_the_rest():
    plan = choose(probe(), 100 * GIB, 100 * GIB, "auto", 1)
    assert (plan.placement, plan.keep) == ("streamed", 1)
    assert choose(probe(), 100 * GIB, 100 * GIB, "streamed", "auto").keep == 4


def test_a_probe_with_every_block_kept_predicts_as_a_streamed_one():
    streamed = choose(probe(), 100 * GIB, 100 * GIB, "auto", "auto").candidates
    kept = probe(kept=4, peak=GIB + 4 * GIB + GIB // 2 + GIB // 4)  # all four held, no buffers
    assert choose(kept, 100 * GIB, 100 * GIB, "auto", "auto").candidates == streamed


@pytest.mark.parametrize("room, placement, keep", [
    (100 * GIB, "resident", 4),  # every block and its activations fit: nothing to stream
    (8 * GIB, "streamed", 4),  # resident's 8 GiB does not fit: each kept block recomputed
])
def test_streamed_with_every_block_kept_runs_resident_where_it_fits(room, placement, keep):
    """Streamed with all blocks kept recomputed each block in backward: two SDXL runs on a 4090
    took 1.96 s a step against 0.91 resident, with nothing streamed."""
    plan = choose(probe(), room, 8 * GIB, "streamed", "auto")
    assert (plan.placement, plan.keep) == (placement, keep)
    if placement == "resident":
        assert plan.reason.startswith("the card holds every block, so nothing streams")


def test_a_budget_on_an_index_less_cuda_device_names_the_current_one(monkeypatch):
    """torch refuses torch.device('cuda') here: --vram-budget crashed on every CUDA machine."""
    from types import SimpleNamespace

    calls = []
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: SimpleNamespace(total_memory=24 * GIB))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda device: 1.0)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction",
                        lambda fraction, device: calls.append((fraction, device)))
    plan.cap(torch.device("cuda"), 12)
    plan.cap(torch.device("cuda", 0), 48)
    assert calls == [(0.5, 1), (1.0, 0)]
    plan.uncap()


def test_a_budget_ends_with_its_call(monkeypatch):
    """vram_budget capped the whole process: a notebook's later runs stayed held to it
    (PR 9 review). The fraction it found is put back when train returns, a check's too."""
    from types import SimpleNamespace

    from poros.diffusion import families

    held = {0: 0.8}
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: SimpleNamespace(total_memory=24 * GIB))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda device: held[device])
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction",
                        lambda fraction, device: held.__setitem__(device, fraction))
    monkeypatch.setattr(families, "_train", lambda *a: (
        plan.cap(torch.device("cuda"), 6), {"plan": None})[1])
    families.train("sdxl", data="d.jsonl", output="out", check=True, vram_budget=6)
    assert held == {0: 0.8}

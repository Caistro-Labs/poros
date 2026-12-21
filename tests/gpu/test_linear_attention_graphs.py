"""A dense Qwen3.5's reference gated delta rule replayed from CUDA graphs
(poros.core.rule_graphs) against the eager reference, bit for bit (CUDA)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
q35 = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(autouse=True)
def _fresh():
    from poros.moe.qwen4 import gdn_graphs

    orig = q35.torch_chunk_gated_delta_rule
    gdn_graphs.clear()
    yield
    q35.torch_chunk_gated_delta_rule = orig
    gdn_graphs.clear()
    gdn_graphs._State.off = False


def _layer(seed: int):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    cfg = Qwen3_5TextConfig(hidden_size=256, linear_num_key_heads=2, linear_num_value_heads=4,
                            linear_key_head_dim=128, linear_value_head_dim=128,
                            num_hidden_layers=1, layer_types=["linear_attention"])
    torch.manual_seed(seed)
    return q35.Qwen3_5GatedDeltaNet(cfg, 0).cuda().float()


def _run(layer, x, dout):
    x = x.detach().clone().requires_grad_(True)
    y = layer(x)
    params = [p for p in layer.parameters() if p.requires_grad]
    grads = torch.autograd.grad(y, [x, *params], dout)
    return (y.detach(), *grads)


@pytest.mark.parametrize("batch,seq", [(1, 72), (1, 285), (2, 200)])
def test_graphed_layer_equals_eager_bitwise(batch: int, seq: int) -> None:
    from poros.core.rule_graphs import GraphedReference, install
    from poros.moe.qwen4 import gdn_graphs

    layer = _layer(seq)
    g = torch.Generator(device="cuda").manual_seed(seq)
    x = torch.randn(batch, seq, 256, device="cuda", generator=g)
    dout = torch.randn(batch, seq, 256, device="cuda", generator=g)
    want = _run(layer, x, dout)
    assert install(layer)
    assert isinstance(q35.torch_chunk_gated_delta_rule, GraphedReference)
    for _ in range(3):  # the capture, then replays
        got = _run(layer, x, dout)
        assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))
    assert len(gdn_graphs._State.graphs) == 1
    with torch.no_grad():  # a pass without grad replays the graph
        assert torch.equal(layer(x), want[0])
    assert install(layer)  # idempotent: not wrapped twice
    assert not isinstance(q35.torch_chunk_gated_delta_rule.orig, GraphedReference)


def test_switch_off_and_carried_state_stay_eager(monkeypatch) -> None:
    from poros.core.rule_graphs import GRAPHS_ENV, install
    from poros.moe.qwen4 import gdn_graphs

    layer = _layer(1)
    install(layer)
    x = torch.randn(1, 100, 256, device="cuda")
    monkeypatch.setenv(GRAPHS_ENV, "0")
    _run(layer, x, torch.randn_like(x))
    assert not gdn_graphs._State.graphs
    monkeypatch.delenv(GRAPHS_ENV)
    rule = q35.torch_chunk_gated_delta_rule
    q, k, v = (torch.randn(1, 64, 4, 128, device="cuda") for _ in range(3))
    gate, beta = -torch.rand(1, 64, 4, device="cuda"), torch.rand(1, 64, 4, device="cuda")
    state = torch.zeros(1, 4, 128, 128, device="cuda")
    out, final = rule(q, k, v, gate, beta, initial_state=state, output_final_state=True,
                      use_qk_l2norm_in_kernel=True)
    want, want_final = rule.orig(q, k, v, gate, beta, initial_state=state,
                                 output_final_state=True, use_qk_l2norm_in_kernel=True)
    assert torch.equal(out, want) and torch.equal(final, want_final)
    assert not gdn_graphs._State.graphs


def test_a_checkpointed_layer_runs_the_rule_as_before() -> None:
    """The sequential loop's non-reentrant checkpoint: its forward and its recompute must save the
    same tensors, so under its saved-tensor hooks the rule is never captured or replayed."""
    from torch.utils.checkpoint import checkpoint

    from poros.core.rule_graphs import install
    from poros.moe.qwen4 import gdn_graphs

    layer = _layer(3)
    x = torch.randn(1, 285, 256, device="cuda")
    dout = torch.randn_like(x)
    want = _run(layer, x, dout)
    install(layer)

    def run(t):
        t = t.detach().clone().requires_grad_(True)
        y = checkpoint(layer, t, use_reentrant=False)
        params = [p for p in layer.parameters() if p.requires_grad]
        return (y.detach(), *torch.autograd.grad(y, [t, *params], dout))

    got = run(x)
    assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))
    assert not gdn_graphs._State.graphs


def test_rows_times_heads_past_the_grid_axis_are_not_the_kernels() -> None:
    """The kernel's launches put rows x heads on a grid axis capped at 65,535: more is refused
    by supports_kernel (the reference's), never a launch error."""
    from poros.core.linear_attention import supports_kernel

    def args(b, h):
        q = torch.zeros(b, 1, h, 8, device="cuda")
        return q, q, q, torch.zeros(b, 1, h, device="cuda"), torch.zeros(b, 1, h, device="cuda")

    assert supports_kernel(*args(1365, 48))[0]
    ok, why = supports_kernel(*args(1366, 48))
    assert not ok and "65,535" in why

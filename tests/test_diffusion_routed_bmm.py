"""Compare batched adapter GEMMs to native PEFT routing, including backward."""

import copy
from contextlib import nullcontext
from importlib import import_module
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")

route_adapters = import_module("poros.diffusion.parallel").route_adapters

nn = torch.nn


class Projections(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(8, 12)

    def forward(self, x):
        return self.query(x)


NAMES = ["catalog", "studio", "hero"]


def adapters(ranks=(2, 2, 2), dropout=0, bias=False):
    torch.manual_seed(511)
    net = Projections()
    for i, (name, rank) in enumerate(zip(NAMES, ranks, strict=True)):
        cfg = peft.LoraConfig(
            target_modules=["query"], r=rank, lora_alpha=3 + i, lora_dropout=dropout, lora_bias=bias
        )
        peft.inject_adapter_in_model(cfg, net, adapter_name=name)
    net.query.set_adapter(NAMES)
    for layer in net.query.lora_B.values():
        nn.init.normal_(layer.weight, std=0.12)
    return net


def run(net, x, names, batched, amp):
    net.zero_grad(set_to_none=True)
    x = x.detach().requires_grad_()
    torch.manual_seed(981)
    with route_adapters(net, names, batched=batched):
        with torch.autocast("cpu", dtype=torch.bfloat16) if amp else nullcontext():
            result = net(x)
        # Zero the last row's contribution to exercise gradient isolation.
        result[:-1].square().sum().backward()
    grads = {name: p.grad for name, p in net.named_parameters() if p.requires_grad}
    return result.detach(), x.grad, grads


@pytest.mark.parametrize("shape", [(3, 8), (3, 4, 8), (3, 2, 4, 8)])
@pytest.mark.parametrize("amp", [False, True])
def test_uniform_matches_peft_forward_and_backward(shape, amp):
    dtype = torch.float32 if amp else torch.float64
    net = adapters().to(dtype)
    copied = copy.deepcopy(net)
    source = torch.randn(*shape, dtype=dtype)
    expected = run(net, source, NAMES, False, amp)
    with patch.object(torch, "bmm", wraps=torch.bmm) as gemm:
        actual = run(copied, source, NAMES, True, amp)
    assert gemm.call_count == 2
    options = dict(atol=0.035, rtol=0.02) if amp else dict(atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(actual, expected, **options)
    assert copied.query.base_layer.weight.grad is None
    assert copied.query.lora_B[NAMES[-1]].weight.grad.count_nonzero() == 0


@pytest.mark.parametrize("case", ["unequal_rank", "dropout", "bias", "repeated", "singleton"])
def test_unsupported_layers_use_native_peft(case):
    net = adapters(
        ranks=(2, 3, 2) if case == "unequal_rank" else (2, 2, 2),
        dropout=0.25 if case == "dropout" else 0,
        bias=case == "bias",
    ).double()
    names = NAMES
    if case == "singleton":
        names = NAMES[:1]
    elif case == "repeated":
        names = [NAMES[0], NAMES[0], NAMES[1]]
    inputs = torch.randn(len(names), 3, 8, dtype=torch.float64)
    expected = run(net, inputs, names, False, False)
    with patch.object(torch, "bmm", side_effect=AssertionError("unexpected batched path")):
        actual = run(net, inputs, names, True, False)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_exception_leaves_no_hooks_or_replaced_parameters():
    net = adapters()
    layer = net.query
    x = torch.randn(3, 2, 8)
    before = net(x)
    params = dict(net.named_parameters())
    with pytest.raises(ValueError, match="number of inputs"):
        with route_adapters(net, NAMES, batched=True):
            net(x[:1])
    assert not layer._forward_pre_hooks and not layer._forward_hooks
    assert all(p is params[name] for name, p in net.named_parameters())
    torch.testing.assert_close(net(x), before, atol=0, rtol=0)


def test_disabled_merged_and_dtype_cast_settings_preserve_native_behavior():
    net = adapters().double()
    x = torch.randn(3, 2, 8, dtype=torch.float64)
    layer = net.query
    layer.enable_adapters(False)
    with route_adapters(net, NAMES, batched=True):
        torch.testing.assert_close(net(x), layer.base_layer(x), atol=0, rtol=0)
    layer.enable_adapters(True)
    layer.cast_input_dtype_enabled = False
    with patch.object(torch, "bmm", side_effect=AssertionError("unexpected batched path")):
        with route_adapters(net, NAMES, batched=True):
            actual = net(x)
        with route_adapters(net, NAMES):
            torch.testing.assert_close(net(x), actual, atol=0, rtol=0)
    layer.cast_input_dtype_enabled = True
    layer.merge(adapter_names=NAMES[:1])
    with pytest.raises(ValueError, match="merged adapters"):
        with route_adapters(net, NAMES, batched=True):
            net(x)


def test_opt_in_counts_completed_routes_and_native_fallback():
    net = adapters()
    inputs = torch.randn(3, 2, 8)
    with route_adapters(net, NAMES) as stats:
        net(inputs)
        assert stats is None
    with route_adapters(net, NAMES, batched=True) as stats:
        net(inputs)
        net.query.enable_adapters(False)
        net(inputs)
        net.query.enable_adapters(True)
        net(inputs)
    assert stats == {"batched_layer_calls": 2, "native_layer_calls": 1}
    with route_adapters(net, NAMES[:1], batched=True) as singleton:
        net(inputs[:1])
    assert singleton == {"batched_layer_calls": 0, "native_layer_calls": 1}

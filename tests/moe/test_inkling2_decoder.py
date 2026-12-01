"""Which decoder turns Inkling 2 Mini's released expert bytes into weights; it changes no bit.

On a CUDA card the Triton decoder (poros.moe.inkling2.released_kernels) runs where its probe
finds the torch decoder's bits on that card; otherwise, without Triton, turned off
(``POROS_RELEASED_DECODER=torch``), on the CPU or a Mac, the torch decoder runs, untouched. A run
records which and why. The CPU tests here check the choice, the fallback and the record; the GPU
test trains the tiny checkpoint with the kernel on and off, streamed and resident, to the same
adapters bit for bit (the kernel's own exactness: tests/gpu/test_released_kernels.py).
"""

from __future__ import annotations

import dataclasses
import sys
import types

import pytest

torch = pytest.importorskip("torch")
from tests.moe import require_tested_transformers  # noqa: E402

require_tested_transformers()

import poros.core.arch_registry as registry  # noqa: E402
from poros.moe.inkling2 import released  # noqa: E402
from tests.moe import inkling2_tiny as tiny  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_verdicts(monkeypatch):
    """Each test decides afresh (the verdicts are kept per process)."""
    monkeypatch.setattr(released, "_VERDICTS", {})
    monkeypatch.delenv(released.DECODER_ENV, raising=False)


def _fake_card(monkeypatch, probe):
    """A CUDA card as far as the choice sees one: Triton importable (a stand-in module), an
    sm_89 capability, and ``probe`` as the comparison of kernel and torch decoder."""
    monkeypatch.setitem(sys.modules, "poros.moe.inkling2.released_kernels",
                        types.ModuleType("released_kernels"))
    import poros.core.card as card

    monkeypatch.setattr(card, "capability", lambda device=None: (8, 9))
    monkeypatch.setattr(released, "probe_differences", probe)


def test_the_cpu_decodes_with_torch():
    assert released.decoder("cpu", torch.bfloat16) == {
        "path": "torch", "why": "the torch decoder on cpu: the kernel is CUDA's"}


def test_turned_off_the_torch_decoder_runs_on_cuda(monkeypatch):
    _fake_card(monkeypatch, lambda device, dtype: pytest.fail("no probe when turned off"))
    monkeypatch.setenv(released.DECODER_ENV, "torch")
    assert released.decoder("cuda:0", torch.bfloat16) == {
        "path": "torch", "why": "POROS_RELEASED_DECODER=torch"}


def test_without_triton_the_torch_decoder_runs(monkeypatch):
    monkeypatch.setitem(sys.modules, "poros.moe.inkling2.released_kernels", None)  # ImportError
    got = released.decoder("cuda:0", torch.bfloat16)
    assert got["path"] == "torch" and got["why"].startswith("Triton is not available")


def test_a_card_triton_does_not_compile_for_decodes_with_torch(monkeypatch):
    _fake_card(monkeypatch, lambda device, dtype: pytest.fail("no probe on such a card"))
    import poros.core.card as card

    monkeypatch.setattr(card, "capability", lambda device=None: (6, 1))
    got = released.decoder("cuda:0", torch.bfloat16)
    assert got["path"] == "torch" and "sm_61" in got["why"]


def test_the_kernel_runs_where_its_probe_finds_the_torch_bits(monkeypatch):
    seen = []
    _fake_card(monkeypatch, lambda device, dtype: seen.append((str(device), dtype)))
    assert released.decoder("cuda:0", torch.bfloat16)["path"] == "kernel"
    assert released.decoder("cuda:0", torch.bfloat16)["path"] == "kernel"  # kept: probed once
    assert released.decoder("cuda:0", torch.float32)["path"] == "kernel"  # each dtype its own
    assert seen == [("cuda:0", torch.bfloat16), ("cuda:0", torch.float32)]


def test_a_probe_that_finds_other_bits_falls_back_in_words(monkeypatch, caplog):
    _fake_card(monkeypatch, lambda device, dtype: "1 of 4096 nvfp4 elements differ")
    got = released.decoder("cuda:0", torch.bfloat16)
    assert got == {"path": "torch",
                   "why": f"{released.KERNEL_DIFFERS}: 1 of 4096 nvfp4 elements differ"}
    assert "decode with torch" in caplog.text


def test_a_probe_that_raises_is_tried_once_more_then_falls_back(monkeypatch):
    calls = []

    def flaky(device, dtype):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("out of memory")
        return None

    _fake_card(monkeypatch, flaky)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    assert released.decoder("cuda:0", torch.bfloat16)["path"] == "kernel" and len(calls) == 2

    def broken(device, dtype):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(released, "_VERDICTS", {})
    monkeypatch.setattr(released, "probe_differences", broken)
    got = released.decoder("cuda:0", torch.bfloat16)
    assert got["path"] == "torch" and "raised RuntimeError: out of memory" in got["why"]


def test_the_probe_covers_every_code_and_scale_byte():
    """Every (code, scale byte) pair of NVFP4 in both nibbles of a byte under every special
    factor, and every (value byte, scale byte) pair of MXFP8; tails beside them."""
    cases = released.probe_cases()
    nv_pairs, mx_pairs = set(), set()
    factors = set()
    tails = {"nvfp4": [], "mxfp8": []}
    for fmt, shape, experts in cases:
        rows, cols = shape
        if (fmt, shape) == ("nvfp4", (16, 256)):
            for p in experts:
                f = p["factor"].view(torch.int32).item()
                factors.add(f)
                packed = p["codes"].long()
                codes = torch.stack((packed & 15, packed >> 4), -1).view(rows, cols)
                scale = p["scale"].view(torch.uint8).long().repeat_interleave(16, 1)
                parity = torch.arange(cols).expand(rows, cols) % 2
                nv_pairs |= {(f, *t) for t in zip(codes.flatten().tolist(),
                                                  scale.flatten().tolist(),
                                                  parity.flatten().tolist())}
        elif (fmt, shape) == ("mxfp8", (256, 256)):
            (p,) = experts
            v = p["values"].view(torch.uint8).long()
            s = p["scale"].long().repeat_interleave(32, 1)
            mx_pairs |= set(zip(v.flatten().tolist(), s.flatten().tolist()))
        else:
            tails[fmt].append(rows * cols)
    assert len(factors) == len(released._FACTORS) == 14
    assert {0, -(2**31)} <= factors  # +0 and -0
    assert len(nv_pairs) == 14 * 16 * 256 * 2
    assert len(mx_pairs) == 256 * 256
    from poros.moe.inkling2.codec import E2M1_VALUES

    assert E2M1_VALUES[8] == 0.0 and str(E2M1_VALUES[8]) == "-0.0"  # NVFP4's negative zero code
    for fmt in tails:  # smaller than a kernel block, and ending inside one
        assert min(tails[fmt]) < 1024 and any(n > 1024 and n % 1024 for n in tails[fmt])


def test_the_probe_reports_the_first_difference_in_words():
    fmt, shape, experts = released.probe_cases()[0]
    slabs = released.probe_slabs(fmt, shape, experts, "cpu")
    want = released.decode(fmt, shape, slabs[:, released.PROBE_OFFSET:], torch.bfloat16)
    got = want.clone()
    got.view(torch.int16)[2, 1, 5] ^= 1  # one ulp
    words = released.first_difference(fmt, shape, slabs, got, want)
    assert words.startswith("1 of ") and "expert 2 row 1 column 5" in words
    # expert 2: the second factor (-1.0), nibble parity 0; code (5 + 1) % 16, scale byte 16
    assert "code 6, scale byte 0x10, factor -1.0" in words


def test_the_probe_says_a_negative_element_s_bits_at_its_own_width():
    """A bf16 element with its sign bit set: its 16 bits, never sign-extended to 32."""
    fmt, shape, experts = released.probe_cases()[0]
    slabs = released.probe_slabs(fmt, shape, experts, "cpu")
    want = released.decode(fmt, shape, slabs[:, released.PROBE_OFFSET:], torch.bfloat16)
    e, r, c = (int(i) for i in (want.view(torch.int16) < 0).nonzero()[0])
    got = want.clone()
    got.view(torch.int16)[e, r, c] ^= 1
    words = released.first_difference(fmt, shape, slabs, got, want)
    said = int(want.view(torch.int16)[e, r, c]) & 0xFFFF
    assert f"against torch {float(want[e, r, c])!r} (bits {said:#x})" in words
    assert "0xffff" not in words


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("inkling2_decoder")
    tiny.write_released(path)
    return path


def test_cpu_slabs_decode_with_torch_unchanged(checkpoint):
    """The store's resident decode declines CPU slabs: the caller stacks them for the torch
    decoder, as before."""
    from poros.moe.load import load_moe_streamed

    store = load_moe_streamed(str(checkpoint), torch.bfloat16)._poros_moe_store
    keys = [(0, 1), (0, 0)]
    slabs = []
    for k in keys:
        dst = torch.empty(store.slice_nbytes(k), dtype=torch.uint8)
        store.load_slice(k, dst)
        slabs.append(dst)
    assert store.dequantize_resident(keys, "gate_up_proj", slabs) is None
    assert store.decoder("cpu")["path"] == "torch"


@pytest.fixture
def validated(monkeypatch):
    for name in ("inkling2_loop", "inkling2_loop_text"):
        spec = dataclasses.replace(registry._BUILTIN_ARCHITECTURES[name], status="validated")
        monkeypatch.setitem(registry._BUILTIN_ARCHITECTURES, name, spec)
        monkeypatch.setitem(registry._ARCHITECTURES, name, spec)


def test_the_run_records_which_decoder_ran(cpu_only, validated, checkpoint, tmp_path,
                                           monkeypatch):
    """ran_compute (config.resolved.json, the setup event) says which decoder a released run's
    experts take and why; an nf4 run holds no released bytes and records none. On the CPU, a
    card present or not (``cpu_only``): on a card the probe decides."""
    from poros.train.trainer import PorosTrainer

    knobs = dict(max_steps=1, save_steps=0, progress=False)
    monkeypatch.delenv("POROS_INKLING_EXPERTS", raising=False)
    run = PorosTrainer.from_pretrained(str(checkpoint), output_dir=str(tmp_path / "a"), **knobs)
    want = {"path": "torch", "why": "the torch decoder on cpu: the kernel is CUDA's"}
    assert run.config.ran_compute["released_decoder"] == want
    assert run.compute.record()["released_decoder"] == want
    nf4 = PorosTrainer.from_pretrained(str(checkpoint), output_dir=str(tmp_path / "b"),
                                       moe_expert_format="nf4", **knobs)
    assert "released_decoder" not in (nf4.config.ran_compute or {})


# -- on a GPU: the kernel on and off train the same adapters --------------------------------------


def _train_released(path, streamed, steps=3):
    """The tiny released checkpoint loaded and prepared on CUDA (its experts streamed or resident),
    trained ``steps`` updates (keyed dropout 0.05, ExpertAdamW): the losses, the trained adapters
    and the optimizer's state."""
    from types import SimpleNamespace

    from poros.moe.load import load_moe_streamed
    from poros.moe.prepare import MoeConfig, prepare_moe, streaming_config
    from poros.train.expert_adamw import build_optimizer

    model = load_moe_streamed(str(path), torch.bfloat16)
    store = model._poros_moe_store
    config = (
        streaming_config(model.config, store=store, lora_dropout=0.05, device="cuda")
        if streamed
        else MoeConfig(streamed=False, look_ahead=0, lora_dropout=0.05, device="cuda")
    )
    prepare_moe(model, config)
    tiny.randomize_lora_b(model)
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
    return losses, [p.detach().cpu() for _, p in named], state


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernel runs on CUDA")
def test_the_kernel_trains_the_adapters_the_torch_decoder_does(checkpoint, monkeypatch):
    """Kernel on and forced off, streamed and resident: the same losses, adapters and optimizer
    state, bit for bit; the kernel decoded every layer's experts in the first arm and none in the
    second."""
    pytest.importorskip("triton")
    from poros.moe.inkling2 import released_kernels

    calls = {"n": 0, "formats": set()}
    real = released_kernels.decode_into

    def counting(out, ptrs, start, fmt, shape, **kw):
        calls["n"] += 1
        calls["formats"].add(fmt)
        return real(out, ptrs, start, fmt, shape, **kw)

    monkeypatch.setattr(released_kernels, "decode_into", counting)
    runs = {}
    for streamed in (True, False):
        for kernel in (True, False):
            if kernel:
                monkeypatch.delenv(released.DECODER_ENV, raising=False)
            else:
                monkeypatch.setenv(released.DECODER_ENV, "torch")
            before = calls["n"]
            runs[streamed, kernel] = _train_released(checkpoint, streamed)
            ran = calls["n"] - before
            assert (ran > 0) if kernel else (ran == 0), (streamed, kernel, ran)
    assert calls["formats"] == {"nvfp4", "mxfp8"}
    want = runs[True, False]
    for arm, got in runs.items():
        for a, b in zip(got, want, strict=True):
            assert len(a) == len(b) > 0, arm
            for x, y in zip(a, b, strict=True):
                assert x.dtype == y.dtype and torch.equal(x.view(-1).view(torch.uint8),
                                                          y.view(-1).view(torch.uint8)), arm


def test_a_kernel_that_raises_in_a_run_hands_the_run_to_torch_once_and_says_so(
        checkpoint, monkeypatch, caplog):
    """A kernel error at its use in a run (here a compile failure, injected) is not the run's
    end: that decode, and every later one, comes from the torch decoder with the reference's
    bits; the kernel is not tried again; an error line says it, and the run's record names the
    decoder that finishes the run and why."""
    from types import SimpleNamespace

    from poros.moe.load import load_moe_streamed
    from poros.moe.store import decode_experts
    from poros.train.compute import RunCompute

    model = load_moe_streamed(str(checkpoint), torch.bfloat16)
    store = model._poros_moe_store
    keys = [(0, 3), (0, 1)]
    slabs = {}
    for k in keys:
        slabs[k] = torch.empty(store.slice_nbytes(k), dtype=torch.uint8)
        store.load_slice(k, slabs[k])
    want = {name: store.dequantize_experts(keys, name, torch.stack([slabs[k] for k in keys]))
            for name in ("gate_up_proj", "down_proj")}

    # a CUDA card as far as the store sees one, whose probe passed, and a kernel that raises
    calls = []

    def failing(out, ptrs, start, fmt, shape, **kw):
        calls.append((fmt, shape))
        raise RuntimeError("compile failed for a new shape")

    fake = types.ModuleType("released_kernels")
    fake.supports = lambda fmt, shape: True
    fake.decode_into = failing
    monkeypatch.setitem(sys.modules, "poros.moe.inkling2.released_kernels", fake)
    fake_kernels = types.ModuleType("kernels")
    fake_kernels.slab_pointers = lambda s: None
    monkeypatch.setitem(sys.modules, "poros.moe.kernels", fake_kernels)
    monkeypatch.setattr(released, "_on_cuda", lambda slab: True)
    probed = {"path": "kernel", "why": "probed"}
    monkeypatch.setattr(released, "decoder", lambda device, dtype: dict(
        released._VERDICTS.get((str(torch.device(device)), dtype), probed)))

    config = SimpleNamespace(ran_compute=None, compute_reason=None)
    rc = RunCompute(SimpleNamespace(config=config, device=torch.device("cpu")))
    rc._record_released_decoder(model)
    assert config.ran_compute["released_decoder"] == probed

    block = SimpleNamespace(residency=SimpleNamespace(resident_qbytes=slabs.__getitem__),
                            store=store)
    for _ in range(2):  # the failing decode, then a later one: both torch's bits
        for name in ("gate_up_proj", "down_proj"):
            got = decode_experts(block, keys, name)
            assert torch.equal(released.bits(got), released.bits(want[name])), name
    assert len(calls) == 1  # never tried again
    record = config.ran_compute["released_decoder"]
    assert record["path"] == "torch" and record["switched_from"] == "kernel"
    assert record["why"].startswith(f"{released.KERNEL_RAISED} RuntimeError decoding nvfp4 "
                                    "gate_up_proj of layer 0 (compile failed for a new shape)")
    assert "to the end of the run" in record["why"]
    assert record["why"] in config.compute_reason and rc.record()["released_decoder"] == record
    errors = [r for r in caplog.records if r.levelname == "ERROR"]
    assert len(errors) == 1 and "compile failed" in errors[0].getMessage()

"""The LM head's bytes the plan charges against what the run's own head code holds at once.

A bytes differential: on the CPU, each head the run can take (the classic loop's fused chunks,
poros.Run's chunks, every position's logits) runs its forward and backward once through the run's
own functions (poros.train.head.DeviceHead, PorosTrainer's _logits_from_hidden and loss,
poros.train.run's hidden_logprobs and token_logprobs) on a small stand-in head, under a watch of
every vocabulary- and table-sized tensor's storage alive at once; the plan's charge for the same
head on the same path (poros.plan.estimate.head_charge, with poros.plan.make._head_holds's
reading) must be at least that peak.

What the CPU cannot do as a GPU does, done here as the GPU does it:
- an offloaded table is a host tensor: here it reports another device (``HOST``), so the run's
  own branches for an offloaded head run, and a copy of it in its own dtype is a new tensor, as a
  crossing to the GPU is;
- ``torch.mm(..., out_dtype=float32)`` on bf16 operands (the fused head's split GEMM) has no CPU
  kernel: it runs in fp32 here, unwatched, and only its fp32 result is counted, as on CUDA.
The watch sees tensors made by an op, not an op's own scratch inside one kernel (logsumexp's);
the charge counts that scratch from the code (poros.core.compute.head_holds).
"""

from __future__ import annotations

import itertools
import weakref
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")  # the run's own head code: the torch-free lane skips it
nn = torch.nn
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

HOST = torch.device("cpu", 1)  # an offloaded table's host RAM, apart from the device (cpu)


class _Live(TorchDispatchMode):
    """The peak bytes of vocabulary-sized ([..., V]) and table-sized ([V, H]) storages alive at
    once, each counted from the op that made it until its storage is freed."""

    def __init__(self, vocab: int, hidden: int) -> None:
        super().__init__()
        self.vocab, self.hidden = vocab, hidden
        self.live = self.peak = 0
        self.paused = False
        self._held: dict = {}

    def counts(self, t) -> bool:
        return (isinstance(t, torch.Tensor) and t.dim() >= 1
                and not getattr(t, "_poros_host", False)
                and (t.shape[-1] == self.vocab
                     or (t.dim() == 2 and tuple(t.shape) == (self.vocab, self.hidden))))

    def note(self, t: torch.Tensor) -> None:
        st = t.untyped_storage()
        ptr = st.data_ptr()
        if not ptr or ptr in self._held:
            return
        self._held[ptr] = st.nbytes()
        self.live += st.nbytes()
        self.peak = max(self.peak, self.live)

        def gone(ptr=ptr):
            self.live -= self._held.pop(ptr, 0)

        weakref.finalize(st, gone)  # the storage's own life: a saved tensor shares it

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if not self.paused and not getattr(func, "is_view", False):
            for t in (out if isinstance(out, (tuple, list)) else (out,)):
                if self.counts(t):
                    self.note(t)
        return out


#: (the dtype a run loads its tables in: torch_dtype, the load casts to it, streamed_load; the
#: one its config.json declares; the values it holds): bf16 as measured; a float16 checkpoint
#: loaded in the default bf16; a float16 checkpoint loaded in float16; a bf16 checkpoint loaded
#: in float32; an fp32 checkpoint of widened bf16 values, and one of fp32 values, loaded in
#: float32.
LOADS = (("bfloat16", "bfloat16", "bfloat16"), ("bfloat16", "float16", "float16"),
         ("float16", "float16", "float16"), ("float32", "bfloat16", "bfloat16"),
         ("float32", "float32", "bfloat16"), ("float32", "float32", "float32"))
BF16 = LOADS[0]


def _stand(vocab, hidden, *, offloaded, cap, softcap_loss, load=BF16):
    """A trainer as the head code reads it: its LM head a linear of the checkpoint's values
    (bf16 ones, or float16 ones for a float16 checkpoint), resident in fp32 (k-bit
    preparation's cast) or offloaded in host RAM as loaded (a 16-bit table kept compact,
    computing in fp32; an fp32 one as it is)."""
    from poros.train.head import DeviceHead, _Head

    class Stand(_Head):
        pass

    t = Stand.__new__(Stand)
    lin = nn.Linear(hidden, vocab, bias=False)
    w = (torch.randn(vocab, hidden) / 8).to(getattr(torch, load[2])).to(getattr(torch, load[0]))
    if offloaded:
        lin.weight = nn.Parameter(w, requires_grad=False)
        lin.weight._poros_host = True
        t._compact_tables = ({id(lin.weight): torch.float32} if w.dtype != torch.float32
                             else {})
    else:
        lin.weight = nn.Parameter(w.float(), requires_grad=False)
        t._compact_tables = {}
    t.device, t._metal = torch.device("cpu"), False
    t.model = SimpleNamespace(training=True)
    t.compute = SimpleNamespace(fused_ran=True)
    t.config = SimpleNamespace(offload_embeddings_and_head=offloaded)
    t.block_manager = object()
    t._get_lm_head = lambda: lin
    t._get_final_norm = lambda: None
    t._final_logit_softcapping = lambda: cap
    t.head = DeviceHead(t)
    t.head.softcap_loss = softcap_loss
    return t


class _Batch:
    def __init__(self, target):
        self._t = {"target": target, "mask": (target != -100).float()}

    def tensors(self, device):
        return self._t


def _peak(monkeypatch, vocab, hidden, rows, length, *, kind, offloaded, block_major, cap,
          chunked_loss, load=BF16):
    """The peak of the head's vocabulary- and table-sized tensors alive at once, the run's first
    micro-batch of ``rows`` x ``length``, through the run's own code for ``kind``, each tensor
    held as its driver holds it: the head's first call cold (a resident table's exactness probe
    runs inside it; an offloaded table's runs in host RAM, before); poros.Run's full logits on
    the block-major path kept by block_major.py until its autograd.grad returns; every other
    driver's dropped before its backward (the classic loop's head.loss, poros.Run's sequential
    pass's ``del logits``)."""
    import poros.train.head as run_head
    from poros.core.fused.head import HeadCrossEntropy
    from poros.train import run as prun

    torch.manual_seed(0)
    t = _stand(vocab, hidden, offloaded=offloaded, cap=cap,
               softcap_loss=cap if chunked_loss else None, load=load)
    hidden_states = torch.randn(rows, length, hidden, requires_grad=True)
    labels = torch.randint(0, vocab, (rows, length))
    if offloaded:  # an offloaded table's probe reads it in host RAM: no device bytes
        t.head.values_bf16()
    watch = _Live(vocab, hidden)
    real_mm, real_cast = torch.mm, run_head.cast_to
    base_device = torch._C.TensorBase.device

    def mm(a, b, *, out_dtype=None, out=None):
        if out_dtype is None:
            return real_mm(a, b) if out is None else real_mm(a, b, out=out)
        watch.paused = True
        try:
            r = real_mm(a.float(), b.float())
        finally:
            watch.paused = False
        if watch.counts(r):
            watch.note(r)
        return r

    def cast(src, device, dtype, out=None):  # a crossing makes a device tensor, in any dtype
        if getattr(src, "_poros_host", False) and src.dtype == dtype and out is None:
            return src.detach().clone()
        return real_cast(src, device, dtype, out=out)

    monkeypatch.setattr(torch, "mm", mm)
    monkeypatch.setattr(run_head, "cast_to", cast)
    monkeypatch.setattr(torch.Tensor, "device", property(
        lambda x: HOST if getattr(x, "_poros_host", False) else base_device.__get__(x)),
        raising=False)
    try:
        with watch:
            if block_major and offloaded:  # block_major.py: the update's upload, kept for the head
                t.head.weight_device = t.head.end_upload(t.head.begin_upload())
            if kind == "chunked":  # DeviceHead.fused_dense_loss past its check
                h, w = t.head.dense_head_inputs(hidden_states)
                loss = (HeadCrossEntropy.apply(h, w, labels) if t.head.softcap_loss is None
                        else HeadCrossEntropy.apply(h, w, labels, float(t.head.softcap_loss)))
            elif kind == "classic-full":
                loss = t._compute_loss(t._logits_from_hidden(hidden_states), labels)
            elif kind == "run-chunked":
                t.head.run_head = "chunked"
                loss = prun.hidden_logprobs(t, hidden_states, _Batch(labels), normed=True).sum()
            elif block_major:  # "run-full", block_major.py: logits kept through the grad
                logits = t._logits_from_hidden(hidden_states)
                loss = prun.token_logprobs(logits, _Batch(labels)).sum()
                torch.autograd.grad(loss, hidden_states)
                del logits
                loss = None
            else:  # "run-full", Run's sequential pass: ``del logits`` before the backward
                logits = t._logits_from_hidden(hidden_states)
                lp = prun.token_logprobs(logits, _Batch(labels))
                del logits
                loss = lp.sum()
            if loss is not None:
                loss.backward()
            t.head.weight_device = None
    finally:
        monkeypatch.undo()
    return watch.peak


def _charge(vocab, hidden, rows, length, *, kind, offloaded, block_major, cap, chunked_loss,
            load=BF16):
    """The plan's charge for the same head on the same path, through the plan's own dispatch: a
    config of that shape (its loop told, its head left to the run's decision by chunked_head,
    its placement set, its load and its rows reaching the length) planned by make_plan on a
    config.json of the stand-in's vocabulary and width; token_estimate's head term as
    _calibrated called it (head_charge of its own arguments). Also returns the head the plan
    took (_effective_head), which must be the run's."""
    import json as _json

    from poros.core import compute
    from poros.core.config import PorosConfig
    from poros.core.schemas import PlanGpu
    from poros.plan import make
    from poros.plan.estimate import _sizes, head_charge
    from poros.preflight import fit as F
    from tests.test_plan_long_rows import Q27

    mc = _json.loads(_json.dumps(Q27))
    text = mc.get("text_config", mc)
    text.update(vocab_size=vocab, hidden_size=hidden)
    for where in (mc, text):
        where["dtype"] = load[1]
        where.pop("torch_dtype", None)
    if cap:
        text["final_logit_softcapping"] = cap
    run = kind in ("run-chunked", "run-full")
    cfg = PorosConfig(model_name_or_path="org/model-x", dataset="x.jsonl", quantization="nf4",
                      torch_dtype=load[0], max_seq_length=length, per_device_batch_size=rows,
                      gradient_accumulation_steps=1, lora_rank=16, lora_alpha=32,
                      lora_dropout=0.0, block_size=1,
                      path="efficient" if block_major else "sequential",
                      offload_embeddings_and_head=offloaded,
                      **({"chunked_softcap_loss": True} if chunked_loss else {}),
                      **({"chunked_head": kind == "run-chunked"} if run and not chunked_loss
                         else {}))
    cfg._reached_length = length
    cfg.tell_loop("sft" if run else "classic")
    gpu = PlanGpu(name="card", total_gib=24.0, free_gib=23.5, source="nvidia-smi")
    seen = {}
    real = make.token_estimate

    def spy(*a, **k):
        seen.update(k)
        return real(*a, **k)

    mp = pytest.MonkeyPatch()
    mp.setattr(make, "token_estimate", spy)
    mp.setattr(compute, "triton_installed", lambda: True)
    try:
        F.run_planner("qwen3_5", gpu=gpu, model_config=mc, host_free_gib=128.0)(cfg)
        took = make._effective_head(cfg, mc, gpu)
    finally:
        mp.undo()
    assert seen, (kind, "the plan's figure did not come from _calibrated")
    s = _sizes(mc)
    charged = head_charge(s, rows=seen["rows"], length=seen["length"], fused=seen["fused"],
                          chunk_rows=seen.get("chunk_rows"), tables=seen["tables"],
                          head_bf16=seen["head_bf16"],
                          head_weight_bytes=seen.get("head_weight_bytes"),
                          holds=seen.get("holds"))
    return charged, took, seen.get("holds") is None


def _cases():
    for (vocab, hidden), kind, offloaded, block_major, cap, chunked_loss, (rows, length), load in (
            itertools.product(((2048, 640), (4096, 64)),
                              ("chunked", "classic-full", "run-chunked", "run-full"),
                              (False, True), (False, True), (None, 30.0), (False, True),
                              ((1, 1200), (2, 1200), (1, 300)), LOADS)):
        if chunked_loss and cap is None:
            continue  # the chunked soft-capped loss is a capped head's
        if kind == "chunked" and cap is not None and not chunked_loss:
            continue  # a capped head without the chunked loss takes the full logits
        if kind in ("classic-full", "run-full") and chunked_loss:
            continue  # the chunked loss is a chunked head
        if kind == "classic-full" and cap is None:
            continue  # the classic loop's uncapped head on the fused compute is the chunks
        yield vocab, hidden, kind, offloaded, block_major, cap, chunked_loss, rows, length, load


def test_the_plan_charges_at_least_what_every_head_holds_at_once(monkeypatch):
    """Bytes differential (the module docstring): every head, on the sequential and block-major
    paths, its table resident or offloaded, capped or not, with and without the chunked
    soft-capped loss, one and two rows, one chunk and several: the plan's charge is at least the
    peak of the head's vocabulary- and table-sized tensors alive at once."""
    cells, short, fitted = 0, [], 0
    want = {"chunked": "chunked", "classic-full": "full", "run-chunked": "run-chunked",
            "run-full": "full"}
    for vocab, hidden, kind, off, bm, cap, cl, rows, length, load in _cases():
        charged, took, kept_fit = _charge(vocab, hidden, rows, length, kind=kind, offloaded=off,
                                          block_major=bm, cap=cap, chunked_loss=cl, load=load)
        assert took == want[kind], (kind, took)  # the plan takes the head the run computes
        if kept_fit:
            # the calibrated shape on the measured load keeps its fitted terms: the five
            # measured runs pin it (test_the_calibrated_classic_shape_...)
            assert kind == "chunked" and load[0] == "bfloat16" and rows == 1
            fitted += 1
            continue
        held = _peak(monkeypatch, vocab, hidden, rows, length, kind=kind, offloaded=off,
                     block_major=bm, cap=cap, chunked_loss=cl, load=load)
        cells += 1
        if charged < held:
            short.append((vocab, hidden, kind, off, bm, cap, cl, rows, length, load, charged,
                          held))
    print(f"head bytes cells: {cells}; the calibrated shape's, on its fitted terms: {fitted}")
    assert not short, short
    assert cells > 600


@pytest.mark.parametrize("case", [
    dict(kind="run-chunked", offloaded=True, block_major=True, cap=None, chunked_loss=False),
    dict(kind="run-chunked", offloaded=False, block_major=False, cap=30.0, chunked_loss=False),
    dict(kind="run-full", offloaded=True, block_major=True, cap=None, chunked_loss=False),
    dict(kind="classic-full", offloaded=False, block_major=False, cap=30.0, chunked_loss=False),
    dict(kind="chunked", offloaded=False, block_major=False, cap=None, chunked_loss=False),
    # the full logits kept through block-major's grad, one row, no cap
    dict(kind="run-full", offloaded=False, block_major=True, cap=None, chunked_loss=False),
    # the first chunked soft-capped run-head call on a resident table: the probe, cold
    dict(kind="run-chunked", offloaded=False, block_major=False, cap=30.0, chunked_loss=True),
    # a float16 checkpoint loaded in bf16, offloaded on block-major: upload beside fp32 copy
    dict(kind="run-chunked", offloaded=True, block_major=True, cap=None, chunked_loss=False,
         load=("bfloat16", "float16", "float16")),
    # a bf16 checkpoint loaded in fp32, offloaded: its fp32 upload and the bf16 cast beside it
    dict(kind="chunked", offloaded=True, block_major=True, cap=None, chunked_loss=False,
         load=("float32", "bfloat16", "bfloat16")),
    # an fp32 checkpoint of widened bf16 values, its chunked soft-capped loss on an offloaded
    # table: the runtime check finds them exact and holds the bf16 copy beside the upload
    dict(kind="run-chunked", offloaded=True, block_major=True, cap=30.0, chunked_loss=True,
         load=("float32", "float32", "bfloat16"))])
def test_what_a_head_holds_is_read_off_its_code(monkeypatch, case):
    """The cases the reviews named, each on a head where it decides the peak: an offloaded
    head's upload beside its fp32 copy (6 bytes a weight), a capped run's previous tanh beside
    the next chunk's (three buffers), the capped full logits (four), the classic chunk's split
    (3.5), the logits block-major keeps through its grad (four), a resident table's exactness
    probe on the first call (6 bytes a weight), a table as the run loads it: the plan's charge,
    through its own dispatch (_charge), is at least what the run's code holds."""
    load = case.get("load", BF16)
    vocab, hidden = (2048, 640) if case.get("load") or case["chunked_loss"] else (4096, 64)
    rows, length = 1, 1200
    held = _peak(monkeypatch, vocab, hidden, rows, length, **case)
    charged, took, kept_fit = _charge(vocab, hidden, rows, length, **{**case, "load": load})
    assert not kept_fit or case["kind"] != "chunked" or load[0] == "bfloat16"
    if kept_fit:
        pytest.skip("the calibrated shape on the measured load: its fitted terms")
    assert charged >= held, (case, charged, held)


#: The classic 27B runs measured on the RTX 4090 (settings unset, rows reaching the length; the
#: allocated peak, GiB), the same over five builds of this branch: the calibrated shape's plan,
#: on its fitted terms, is at least each.
MEASURED_4090 = (
    ("4,096", 4096, 23.5, {}, 11.96),
    ("4,096 with 12 GiB free", 4096, 11.5, {}, 9.65),
    ("2,048", 2048, 23.5, {}, 12.49),
    ("8,192", 8192, 23.5, {}, 15.77),
    ("4,096, no pinned pool", 4096, 23.5,
     dict(path="sequential", block_size=1, offload_embeddings_and_head=True,
          offload_suffix_inputs_to_cpu=True), 9.57),
)


@pytest.mark.parametrize("host", [64.0, 128.0])
@pytest.mark.parametrize("name, length, free, settings, measured", MEASURED_4090)
def test_the_calibrated_classic_shape_holds_its_runs(monkeypatch, host, name, length, free,
                                                      settings, measured):
    """The classic loop's chunked head keeps its fitted terms (the calibration was fitted to
    peaks its runs reached, the head's 3.5 chunk buffers inside them): the plan's figure for
    each measured run's own shape is at least its measured peak."""
    from poros.core import compute
    from poros.core.config import PorosConfig
    from poros.core.schemas import PlanGpu
    from poros.preflight import fit as F
    from tests.test_plan_long_rows import Q27

    monkeypatch.setattr(compute, "triton_installed", lambda: True)  # the 4090 has Triton
    gpu = PlanGpu(name="NVIDIA GeForce RTX 4090", total_gib=23.52, free_gib=free,
                  source="nvidia-smi", capability=(8, 9))
    plan = F.run_planner("qwen3_5", gpu=gpu, model_config=Q27, host_free_gib=host)
    cfg = PorosConfig(model_name_or_path="Qwen/Qwen3.8-27B", quantization="nf4",
                      max_seq_length=length, lora_rank=16, lora_alpha=32, lora_dropout=0.0,
                      per_device_batch_size=1, gradient_accumulation_steps=8,
                      dataset="x.jsonl", **settings)
    cfg._reached_length = length
    cfg.tell_loop("classic")
    figure = F.check(cfg, plan).p.peak_vram_allocated
    assert figure.value is not None and figure.value >= measured, (name, figure)

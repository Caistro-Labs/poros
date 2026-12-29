"""poros.Run's LM head at long rows (``poros.core.compute.head_choice``): the full logits, as
1.0.0, below the rule, which every published and certified run is; the chunked per-token log
probabilities above it, or where ``chunked_head`` says so. Torch-free arithmetic first."""

from __future__ import annotations

import json
import math
import types
from pathlib import Path

import pytest

from poros.core import compute

GiB = 2**30
CARD_24 = 24564 * 2**20
CARD_8 = 8188 * 2**20
Q27_VOCAB = 248_320  # Qwen3.8-27B
QWEN25_VOCAB = 152_064


def _cfg(**kw):
    base = dict(chunked_head=None, max_seq_length=512, per_device_batch_size=1, recipe="sft")
    return types.SimpleNamespace(**{**base, **kw})


@pytest.mark.parametrize("length,vocab,rows,total,kernel", [
    (8192, Q27_VOCAB, 1, CARD_24, "chunked"),  # 7.58 GiB: the measured out of memory
    (4096, Q27_VOCAB, 1, CARD_24, "chunked"),  # 3.79 GiB > 3.00
    (2048, Q27_VOCAB, 1, CARD_24, "full"),  # 1.89 GiB
    (512, QWEN25_VOCAB, 8, CARD_24, "full"),  # the 72B 1 x 8 receipts' passes: 2.32 GiB
    (2048, QWEN25_VOCAB, 1, CARD_8, "chunked"),  # 1.16 GiB > an 8 GB card's 1.00
    (512, QWEN25_VOCAB, 1, None, "full"),  # total unknown
])
def test_the_rule(length, vocab, rows, total, kernel):
    cfg = _cfg(max_seq_length=length, per_device_batch_size=rows)
    got = compute.head_choice(cfg, vocab=vocab, total_bytes=total)
    assert got.kernel == kernel and got.reason


def test_the_setting_and_the_head_decide_first():
    assert compute.head_choice(_cfg(chunked_head=True), vocab=10, total_bytes=80 * GiB).kernel \
        == "chunked"
    assert compute.head_choice(_cfg(chunked_head=False, max_seq_length=65536),
                               vocab=Q27_VOCAB, total_bytes=GiB).kernel == "full"
    got = compute.head_choice(_cfg(chunked_head=True, max_seq_length=65536), vocab=Q27_VOCAB,
                              total_bytes=GiB, plain=False)
    assert got.kernel == "full" and got.reason == compute.HEAD_NOT_PLAIN
    # a pair recipe holds both answers in a pass
    pair = compute.head_choice(_cfg(max_seq_length=2048, recipe="dpo"), vocab=Q27_VOCAB,
                               total_bytes=CARD_24)
    assert pair.kernel == "chunked"


ROOT = Path(__file__).resolve().parents[2]
# the cards the receipts ran on, total memory in MiB (nvidia-smi's)
TOTAL_MIB = {"RTX 4090": 24564, "NVIDIA GeForce RTX 3090": 24576, "NVIDIA GeForce RTX 5090": 32607,
             "NVIDIA RTX PRO 6000 Blackwell Workstation Edition": 97887,
             "NVIDIA A100 80GB PCIe": 81920, "RTX 4060 Laptop GPU": 8188}
VOCAB = {"Qwen3.8-27B": Q27_VOCAB}


def test_no_published_receipt_cell_or_certified_recipe_switches():
    """Every dense receipt cell in poros/plan/cells.json on its own (CUDA) card at its rows a
    pass (these are the classic loop's runs, which never take poros.Run's head: checked all the
    same), and every certified recipe (poros.Run's, chats and pairs, pairs at two rows a pass):
    the full logits, as they ran."""
    cells = json.loads((ROOT / "poros/plan/cells.json").read_text())
    facts = json.loads((ROOT / "poros/plan/config_facts.json").read_text())["models"]
    seen = 0
    for cell in cells:
        k = cell["key"]
        if k.get("entry") != "dense" or k["gpu"] not in TOTAL_MIB:
            continue
        name = k["model"]
        f = facts.get(name) or facts.get(name + "-Instruct")
        vocab = f["fields"]["vocab_size"] if f else VOCAB.get(name.split("/")[-1], Q27_VOCAB)
        got = compute.head_choice(_cfg(max_seq_length=k["seq_len"]), vocab=vocab,
                                  total_bytes=TOTAL_MIB[k["gpu"]] << 20, rows=k["batch"])
        assert got.kernel == "full", (cell["id"], got)
        seen += 1
    assert seen >= 40
    book = json.loads((ROOT / "poros/recipes/certified.json").read_text())["recipes"]
    runs = [run for entries in book.values() for run in entries]
    assert runs
    for run in runs:
        st, machine = run["settings"], run["machine"]
        total = int(float(machine.get("vram_gib") or 8) * GiB)  # the card it certified on
        got = compute.head_choice(
            _cfg(max_seq_length=st["max_seq_length"],
                 per_device_batch_size=st.get("per_device_batch_size", 1),
                 recipe="dpo" if run.get("data") == "pairs" else "sft"),
            vocab=Q27_VOCAB, total_bytes=total)  # the largest vocabulary among the families
        assert got.kernel == "full", (run["receipt"], got)

def test_the_config_field_is_unset_by_default():
    from poros.core.config import PorosConfig

    assert PorosConfig(model_name_or_path="m", dataset="synthetic").chunked_head is None


# -- poros.Run on a tiny dense model, below and above the rule ------------------------------------


def _tiny_run(tmp_path, name, chunked):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from poros.train.run import Run
    from tests.conftest import Tok
    from tests.test_train_loop_cpu import _make_trainer, _tiny_peft_qwen2

    torch.manual_seed(0)
    model, _ = _tiny_peft_qwen2(torch, targets=("q_proj", "v_proj", "gate_proj"))
    tr = _make_trainer(torch, model, str(tmp_path / name), max_steps=3)
    if chunked:  # above the rule: what install_run_head sets on a CUDA card at a long length
        tr.compute.apply_run_head("chunked", "a test above the rule")
    return Run.from_trainer(tr, Tok())


def _chats(n=4):
    from poros import data as pdata
    from tests.conftest import Tok

    rows = [{"messages": [{"role": "user", "content": f"say {i}"},
                          {"role": "assistant", "content": f"{i} {i} {i} and more {i}"}]}
            for i in range(n)]
    return pdata.chats(rows, Tok(), batch_size=2)


def _vocab_wide(run, fn):
    """The fp32 tensors as wide as the vocabulary (made, not views) the call creates: their
    row counts."""
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    vocab = run._engine._get_lm_head().weight.shape[0]
    rows = []

    class Watch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            for t in (out if isinstance(out, (tuple, list)) else (out,)):
                if (isinstance(t, torch.Tensor) and t.dtype == torch.float32 and t.dim() >= 2
                        and t.shape[-1] == vocab and not getattr(func, "is_view", False)):
                    rows.append(t.numel() // vocab)
            return out

    with Watch():
        out = fn()
    return out, rows


def test_poros_run_above_the_rule_takes_the_chunked_head_and_matches_the_full_logits(
        tmp_path, monkeypatch):
    """A tiny dense model through poros.Run (training and scoring), the full logits (below the
    rule: as 1.0.0) and the chunked head (above it): equal to fp32 rounding, repeatable bit for
    bit, and the chunked run makes no fp32 tensor of a slice's [tokens, vocab] while the full
    one does."""
    torch = pytest.importorskip("torch")

    from poros.core.fused import head

    monkeypatch.setattr(head, "MOE_ROWS", 4)  # several chunks a slice
    data = _chats()
    got = {}
    for name, chunked in (("full", False), ("chunked", True), ("again", True)):
        run = _tiny_run(tmp_path, name, chunked)
        assert run._engine.head.run_head == ("chunked" if chunked else "full")
        tokens = data.batch(0).length  # one row a slice (per_device_batch_size 1)

        def train(run=run):
            losses = []
            for step in range(2):
                losses.append(run.forward_backward(data.batch(step)).loss)
                run.optim_step()
            return losses

        losses, rows = _vocab_wide(run, train)
        scored, srows = _vocab_wide(run, lambda run=run: run.forward(data.batch(0)).loss)
        params = {n: p.detach().clone() for n, p in run._engine.model.named_parameters()
                  if p.requires_grad}
        got[name] = (losses, scored, params, max(rows + srows))
        if chunked:
            assert max(rows + srows) <= head.MOE_ROWS < tokens
        else:
            assert max(rows + srows) >= tokens  # the full logits, as before
    (fl, fs, fp, _), (cl, cs, cp, _), (al, as_, ap, _) = got["full"], got["chunked"], got["again"]
    assert cl == al and cs == as_ and all(torch.equal(cp[n], ap[n]) for n in cp)
    torch.testing.assert_close(torch.tensor(cl), torch.tensor(fl), rtol=1e-5, atol=0)
    torch.testing.assert_close(torch.tensor(cs), torch.tensor(fs), rtol=1e-5, atol=0)
    for n in fp:  # two Adam steps at the run's lr: held to the step's scale
        torch.testing.assert_close(cp[n], fp[n], rtol=1e-4, atol=1e-4)


def _engine_for(tmp_path, monkeypatch, *, length, total=CARD_24, **config):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from tests.test_train_loop_cpu import _make_trainer, _tiny_peft_qwen2

    torch.manual_seed(0)
    model, _ = _tiny_peft_qwen2(torch, targets=("q_proj", "v_proj"))
    tr = _make_trainer(torch, model, str(tmp_path / "e"), max_steps=1)
    tr.config.max_seq_length = length
    for k, v in config.items():
        setattr(tr.config, k, v)
    monkeypatch.setattr(tr, "device", torch.device("cuda"), raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device=None: types.SimpleNamespace(total_memory=total))
    return tr


def test_install_decides_once_and_records_it(tmp_path, monkeypatch):
    """On a (CUDA) dense run: the rule over this head's vocabulary (256 here); the record says
    which and why; a head that trains stays on the full logits, said why; chunked_head: true
    there, or off CUDA, is refused."""
    from poros.core.errors import PorosConfigError

    short = _engine_for(tmp_path, monkeypatch, length=512)
    short.compute.install_run_head()
    assert short.head.run_head == "full" and short.config.ran_compute["run_head"] == "full"
    # 256 x T x 4 B over an eighth of a card of 1 MiB: T = 1,024
    long = _engine_for(tmp_path, monkeypatch, length=1024, total=1 << 20)
    long.compute.install_run_head()
    assert long.head.run_head == "chunked"
    from poros.core.compute import HEAD_LONG

    assert long.config.ran_compute["run_head_reason"].startswith(HEAD_LONG.split("{")[0])
    trained = _engine_for(tmp_path, monkeypatch, length=1024, total=1 << 20)
    trained._get_lm_head().weight.requires_grad_(True)
    trained.compute.install_run_head()
    assert trained.head.run_head == "full"
    assert trained.config.ran_compute["run_head_reason"] == compute.HEAD_NOT_PLAIN
    set_on = _engine_for(tmp_path, monkeypatch, length=64, chunked_head=True)
    set_on.compute.install_run_head()
    assert set_on.head.run_head == "chunked"  # set: whatever the length
    set_trained = _engine_for(tmp_path, monkeypatch, length=64, chunked_head=True)
    set_trained._get_lm_head().weight.requires_grad_(True)
    with pytest.raises(PorosConfigError, match="chunked_head"):
        set_trained.compute.install_run_head()
    import torch

    cpu = _engine_for(tmp_path, monkeypatch, length=64)
    cpu.device = torch.device("cpu")
    cpu.compute.install_run_head()
    assert cpu.head.run_head == "full" and "run_head" not in (cpu.config.ran_compute or {})
    cpu.config.chunked_head = True
    with pytest.raises(PorosConfigError, match="chunked_head"):
        cpu.compute.install_run_head()


def test_train_at_another_length_decides_the_run_head_again(tmp_path, monkeypatch):
    # 256 x T x 4 B against an eighth of 16 MiB (2 MiB): 512 tokens full, 4,096 chunked
    t = _engine_for(tmp_path, monkeypatch, length=512, total=16 << 20)
    t.compute.install_run_head()
    assert t.head.run_head == "full"
    t.config.max_seq_length = 4096  # train(seq_len=)
    t.compute.reconsider_run_head()
    assert t.head.run_head == "chunked"


# -- a resume and an eval follow the record --------------------------------------------------------


def _long(tmp_path, monkeypatch, **config):
    """A run a fresh decision puts on the chunked head (256 x 4,096 x 4 B over an eighth of 1
    MiB)."""
    t = _engine_for(tmp_path, monkeypatch, length=4096, total=1 << 20, **config)
    t.compute.install_run_head()
    assert t.head.run_head == "chunked"
    return t


@pytest.mark.parametrize("resume", [True, False], ids=["resume", "eval"])
def test_a_checkpoint_with_no_record_stays_on_the_full_logits(tmp_path, monkeypatch, resume):
    """A 1.0.0 checkpoint (or any run before the choice), resumed or scored in a config a fresh
    run would put on the chunked head: the full logits it trained on, and they stay through
    train() at that length."""
    t = _long(tmp_path, monkeypatch)
    t.compute.keep_checkpoint_run_head({"ran_compute": {}}, resume=resume)
    assert t.head.run_head == "full"
    assert t.config.ran_compute["run_head_reason"] == "checkpoint recorded no head mode"
    t.compute.reconsider_run_head()  # train() with no new length declared: it stands
    assert t.head.run_head == "full"


def test_a_resume_follows_the_record_and_refuses_a_set_clash(tmp_path, monkeypatch):
    from poros.core.errors import PorosConfigError

    t = _engine_for(tmp_path, monkeypatch, length=512)  # full here
    t.compute.install_run_head()
    t.compute.keep_checkpoint_run_head({"ran_compute": {"run_head": "chunked",
                                                        "run_head_reason": "x"}}, resume=True)
    assert t.head.run_head == "chunked"
    t = _long(tmp_path, monkeypatch, chunked_head=True)
    t.config.model_fields_set.add("chunked_head")
    with pytest.raises(PorosConfigError, match="chunked_head"):
        t.compute.keep_checkpoint_run_head({"ran_compute": {"run_head": "full"}}, resume=True)
    t = _engine_for(tmp_path, monkeypatch, length=512)
    t.compute.install_run_head()
    t._get_lm_head().weight.requires_grad_(True)  # this model cannot take a chunked head here
    with pytest.raises(PorosConfigError, match="chunked_head"):
        t.compute.keep_checkpoint_run_head({"ran_compute": {"run_head": "chunked"}},
                                           resume=False)


def test_a_start_from_an_adapter_restores_no_run_head(tmp_path, monkeypatch):
    """--from a run that took the full logits, into a new run a fresh decision puts on the
    chunked head: weights only (the shared rule), so the new run keeps its own head."""
    import json

    t = _long(tmp_path, monkeypatch)
    ckpt = tmp_path / "checkpoint-2"
    ckpt.mkdir()
    (ckpt / "poros_config.json").write_text(json.dumps({"ran_compute": {"run_head": "full"}}))
    t.config.init_adapter = str(ckpt)
    monkeypatch.setattr("poros.preflight.resume.require_start",
                        lambda cfg: (str(ckpt), None, {"lora_alpha": t.config.lora_alpha}))
    monkeypatch.setattr("poros.core.checkpoints.is_complete", lambda c: True)
    try:
        t.start_from_adapter()
    except Exception:  # past the compute: the adapter's weights, which this folder has none of
        pass
    assert t.head.run_head == "chunked" and t._weights_only is False
    assert t.compute.run_head_pinned is False


@pytest.mark.parametrize("hdtype", ["float32", "bfloat16"])
def test_the_uncapped_dense_chunked_head_is_the_full_logits_to_fp32_rounding(hdtype,
                                                                              monkeypatch):
    """The run head's arithmetic (plain_head_inputs: the hidden state in the head's fp32, the
    fp32 head; HeadTokenLogprobs with no cap, the dense GEMM) against autograd of the full
    logits' log probabilities (token_logprobs' cross-entropy): log probabilities to fp32
    rounding, the hidden state's gradient likewise; the same bits twice; -100 gives 0."""
    torch = pytest.importorskip("torch")
    from poros.core.fused import head

    monkeypatch.setattr(head, "MOE_ROWS", 64)  # 301 rows: four whole chunks and a partial one
    F = torch.nn.functional
    g = torch.Generator().manual_seed(12)
    V, H = 211, 32
    h = torch.randn(1, 301, H, generator=g).to(getattr(torch, hdtype))
    W = torch.randn(V, H, generator=g) * 0.3
    target = torch.randint(0, V, (1, 301), generator=g)
    target[0, :20] = -100
    up = torch.randn(1, 301, generator=g)

    x = h.clone().requires_grad_(True)
    logits = F.linear(x.float(), W)  # the full logits, fp32 head
    want = -F.cross_entropy(logits[0], target[0], reduction="none", ignore_index=-100)[None]
    (want * up).sum().backward()
    want_g = x.grad
    runs = []
    for _ in range(2):
        x = h.clone().requires_grad_(True)
        lp = head.head_token_logprobs(x.float(), W, target, None, True)
        (lp * up).sum().backward()
        runs.append((lp.detach(), x.grad))
    (got, got_g), (again, again_g) = runs
    assert torch.equal(got, again) and torch.equal(got_g, again_g)
    assert bool((got[target == -100] == 0).all())
    torch.testing.assert_close(got, want.detach(), rtol=1e-5, atol=1e-5)
    rel = ((got_g.float() - want_g.float()).norm() / want_g.float().norm()).item()
    assert rel < (1e-5 if hdtype == "float32" else 1e-2), rel


@pytest.mark.parametrize("scale", [1e-3, 1.0, 30.0, 1e3, 2.0 ** 20, 2.0 ** 26])
def test_the_chunked_log_probabilities_are_log_softmax_at_any_magnitude(scale):
    """Against F.log_softmax of the full logits in fp64 (the reference for both routes): the
    chunked head (shifted by the row maximum, as log_softmax is) and the full logits' route
    (cross_entropy) are equally close at every magnitude, two equal huge logits included
    (-log 2, where an unshifted log-sum-exp in fp32 gives 0); the gradient likewise."""
    torch = pytest.importorskip("torch")
    from poros.core.fused import head

    F = torch.nn.functional
    g = torch.Generator().manual_seed(13)
    V, H = 50, 8
    W = torch.eye(V, H)  # logits = the hidden state's first H entries, then zeros
    h = torch.randn(1, 6, H, generator=g) * scale
    h[0, 0, :2] = scale if scale >= 1 else 1.0  # two equal largest logits in row 0
    h[0, 0, 2:] = -abs(scale)
    target = torch.tensor([[0, 1, 2, 3, 4, 5]])
    ref = F.log_softmax(F.linear(h.double(), W.double()), -1).gather(2, target[..., None])[..., 0]
    up = torch.ones(1, 6)
    x = h.clone().requires_grad_(True)
    lp = head.head_token_logprobs(x, W, target, None, True)
    (lp * up).sum().backward()
    xf = h.clone().requires_grad_(True)
    full = -F.cross_entropy(F.linear(xf, W)[0], target[0], reduction="none")[None]
    (full * up).sum().backward()
    xr = h.double().clone().requires_grad_(True)
    (F.log_softmax(F.linear(xr, W.double()), -1).gather(2, target[..., None])[..., 0]
     * up.double()).sum().backward()
    tol = 1e-6 * max(1.0, float(h.abs().max()))
    assert (lp.double() - ref).abs().max() <= tol
    assert (full.double() - ref).abs().max() <= tol
    if scale == 2.0 ** 26:
        assert abs(float(lp[0, 0]) + math.log(2)) < 1e-6  # the two equal huge logits
    assert (x.grad.double() - xr.grad).abs().max() <= 1e-5
    assert (xf.grad.double() - xr.grad).abs().max() <= 1e-5


def test_a_checkpoint_with_no_readable_config_resumes_on_the_full_logits(tmp_path, monkeypatch):
    """No poros_config.json (an older or a bare checkpoint): the full logits, as an unrecorded
    1.0.0 checkpoint, pinned through train()."""
    t = _long(tmp_path, monkeypatch)
    t.compute.keep_checkpoint_run_head(None, resume=True)
    assert t.head.run_head == "full" and t.compute.run_head_pinned
    t.compute.reconsider_run_head()
    assert t.head.run_head == "full"


@pytest.mark.parametrize("where", ["trained_head", "bf16_head", "no_run_head_here"])
def test_a_recorded_chunked_head_is_refused_where_it_cannot_run(tmp_path, monkeypatch, where):
    """A checkpoint that recorded the chunked head, resumed or scored where it cannot run (a
    head that trains, one not computing in fp32, or no run head chosen here: off CUDA, a MoE
    model): refused with the reason, never the full logits in its place."""
    torch = pytest.importorskip("torch")

    from poros.core.errors import PorosConfigError

    t = _engine_for(tmp_path, monkeypatch, length=512)
    if where == "no_run_head_here":
        t.device = torch.device("cpu")
    t.compute.install_run_head()
    if where == "trained_head":
        t._get_lm_head().weight.requires_grad_(True)
    if where == "bf16_head":
        t._table_dtype = lambda w: torch.bfloat16
    for resume in (True, False):
        with pytest.raises(PorosConfigError, match="chunked head"):
            t.compute.keep_checkpoint_run_head({"ran_compute": {"run_head": "chunked"}},
                                               resume=resume)


def test_one_setting_decides_each_kind_of_head(tmp_path, monkeypatch):
    """chunked_softcap_loss decides a soft-capped head, chunked_head an uncapped one: the two
    in conflict are refused when the config is read, and a soft-capped head whose loss runs in
    chunks records the run head as chunked, as it runs (never "full")."""
    from poros.core.config import CHUNKED_SETTINGS_CLASH, PorosConfig
    from poros.core.errors import PorosConfigError

    with pytest.raises(PorosConfigError) as err:
        PorosConfig(model_name_or_path="m", dataset="synthetic", chunked_softcap_loss=True,
                    chunked_head=False)
    assert str(err.value).startswith(CHUNKED_SETTINGS_CLASH[:40])
    for ok in ({"chunked_softcap_loss": True, "chunked_head": True},
               {"chunked_softcap_loss": True}, {"chunked_head": False}):
        PorosConfig(model_name_or_path="m", dataset="synthetic", **ok)
    t = _engine_for(tmp_path, monkeypatch, length=512)
    t.head.softcap_loss = 30.0  # what install_head_loss sets for chunked_softcap_loss
    t.compute.install_run_head()
    assert t.head.run_head == "chunked" and t.head.chunked_run
    assert t.config.ran_compute["run_head_reason"] == compute_train().HEAD_BY_LOSS
    t.config.max_seq_length = 64
    t.compute.reconsider_run_head()
    assert t.head.run_head == "chunked"


def compute_train():
    from poros.train import compute as train_compute

    return train_compute


def test_scoring_with_an_offloaded_head_copies_the_table_once(tmp_path, monkeypatch):
    """A compact (bf16) head held elsewhere, scored with the chunked run head: the log
    probabilities and the turn-end reads of every row share the one eval copy
    (DeviceHead.eval_weight), never a copy per call."""
    torch = pytest.importorskip("torch")

    from poros.train import head as head_mod
    from poros.train import run

    t = _engine_for(tmp_path, monkeypatch, length=512)
    t.device = torch.device("cpu")
    lm = t._get_lm_head()
    lm.weight.data = lm.weight.data.to(torch.bfloat16)  # kept compact, computed in fp32
    t._compact_tables = {id(lm.weight): torch.float32}
    t.head.run_head = "chunked"
    t.model.eval()
    copies = []
    real = head_mod.cast_to

    def counted(*a, **k):
        copies.append(a[0].shape)
        return real(*a, **k)

    monkeypatch.setattr(head_mod, "cast_to", counted)
    h = torch.randn(2, 8, lm.weight.shape[1])
    batch = types.SimpleNamespace(tensors=lambda device: {
        "target": torch.zeros(2, 8, dtype=torch.long), "mask": torch.ones(2, 8)})
    for _ in range(3):
        run.hidden_logprobs(t, h, batch, normed=True)
        rows = run._RowLogits(t, h, normed=True)
        rows[0, [1, 2]]
        rows[1, [3]]
    assert len(copies) == 1, copies


def test_a_run_with_the_long_row_settings_unset_saves_the_keys_it_saved_before(tmp_path):
    """A tiny dense run with every long-row setting unset saves the same poros_config.json keys
    (and so the same adapter manifest keys) as the release before them
    (tests/data/poros_config_keys_dense_b7df188e1.json, taken at b7df188e1 the same way), plus
    template_date, the moment its text is rendered at (1.0.7); a set value is written."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from tests.test_train_loop_cpu import _make_trainer, _tiny_peft_qwen2

    before = json.loads((ROOT / "tests/data/poros_config_keys_dense_b7df188e1.json").read_text())
    torch.manual_seed(0)
    model, _ = _tiny_peft_qwen2(torch, targets=("q_proj", "v_proj"))
    tr = _make_trainer(torch, model, str(tmp_path / "r"), max_steps=1)
    said = json.loads((Path(tr._save_checkpoint()) / "poros_config.json").read_text())
    assert sorted(said) == sorted(before + ["template_date"])
    tr.config.chunked_head, tr.config.memory_efficient_attention = True, False
    tr.config.chunked_softcap_loss = True
    dumped = tr.config.model_dump()
    assert dumped["chunked_head"] is True and dumped["memory_efficient_attention"] is False
    assert dumped["chunked_softcap_loss"] is True


# -- the rows a pass holds: the data as resolved, or the first pass's own --------------------------


def test_a_pair_file_counts_two_rows_whatever_recipe_was_named():
    from poros.core.config import PorosConfig

    cfg = PorosConfig(model_name_or_path="m", dataset="synthetic", max_seq_length=2048)
    assert cfg.recipe == "auto" and compute.pass_rows(cfg) == 1
    cfg._data_shape = "pairs"  # what poros train sets from recipes.choose
    assert compute.pass_rows(cfg) == 2
    # one 27B pair at 2,048 tokens on a 24 GB card: 3.79 GiB of logits a pass, over the line
    assert compute.head_choice(cfg, vocab=Q27_VOCAB, total_bytes=CARD_24).kernel == "chunked"
    cfg._data_shape = "chats"
    assert compute.head_choice(cfg, vocab=Q27_VOCAB, total_bytes=CARD_24).kernel == "full"


def test_the_first_pass_decides_from_its_own_rows_then_never_again(tmp_path, monkeypatch):
    """A poros.Run driven with no recipe named: setup decided on one row; the first pass holds
    two (a pair), seen before its forward, and the head is decided again from them; later
    passes change nothing. A checkpoint's head stands."""
    # 256 x 1,024 x 4 B = 1 MiB a row against an eighth of 12 MiB (1.5 MiB)
    t = _engine_for(tmp_path, monkeypatch, length=1024, total=12 << 20)
    t.compute.install_run_head()
    assert t.head.run_head == "full"
    t.compute.first_pass(2)
    assert t.head.run_head == "chunked"
    t.compute.first_pass(1)  # a later pass: the choice stands
    assert t.head.run_head == "chunked"
    pinned = _engine_for(tmp_path, monkeypatch, length=1024, total=12 << 20)
    pinned.compute.install_run_head()
    pinned.compute.keep_checkpoint_run_head({"ran_compute": {"run_head": "full"}}, resume=True)
    pinned.compute.first_pass(2)
    assert pinned.head.run_head == "full"


def test_poros_run_tells_the_compute_its_first_passs_rows_before_the_forward(tmp_path):
    """Run.forward_backward and Run.forward hand the first slice's rows (a pair's two) to the
    run's compute before any forward."""
    from poros import data as pdata
    from tests.conftest import Tok

    run = _tiny_run(tmp_path, "pairs", chunked=False)
    seen = []

    class Stop(Exception):
        pass

    def first_pass(rows):
        seen.append(rows)
        raise Stop

    run._engine.compute.first_pass = first_pass
    pairs = pdata.pairs([{"prompt": "say 1", "chosen": "1 1", "rejected": "2"}], Tok(),
                        batch_size=1)
    for call in (run.forward_backward, run.forward):
        with pytest.raises(Stop):
            call(pairs.batch(0), loss="dpo") if call == run.forward_backward \
                else call(pairs.batch(0), loss="dpo")
    assert seen == [2, 2]


def test_a_model_with_no_lm_head_to_find_takes_the_full_logits(tmp_path, monkeypatch):
    """_get_lm_head raising (no accessor finds a head): the run head treats it as a head it
    cannot compute, the full logits with the reason, never an AttributeError out of setup."""
    t = _engine_for(tmp_path, monkeypatch, length=1024, total=1 << 20)

    def missing():
        raise AttributeError("Could not locate the model's LM head")

    t._get_lm_head = missing
    assert t.compute._plain_head() is False
    t.compute.install_run_head()
    assert t.head.run_head == "full"
    assert t.config.ran_compute["run_head_reason"] == compute.HEAD_NOT_PLAIN


def test_a_smaller_first_pass_never_lowers_the_runs_rows(tmp_path, monkeypatch):
    """The rows a pass only ever go up from the config's: (a) a 1-row scoring slice before
    4-row training keeps the 4-row decision (the training bits do not depend on an eval having
    run first); (b) a 1-row warm-up training slice likewise; (c) a pair seen first under
    recipe "auto" still raises 1 to 2; (d) a resumed run's pinned head stands."""
    # 256 x 1,024 x 4 B = 1 MiB a row; an eighth of 24 MiB is 3 MiB: 4 rows chunked, 1 full
    for first in (1, 1):  # (a) scoring, (b) warm-up: the same call, before any forward
        t = _engine_for(tmp_path, monkeypatch, length=1024, total=24 << 20,
                        per_device_batch_size=4)
        t.compute.install_run_head()
        assert t.head.run_head == "chunked"
        t.compute.first_pass(first)
        assert t.head.run_head == "chunked" and t.compute.pass_rows() == 4
        t.compute.first_pass(4)
        assert t.head.run_head == "chunked"
    # (c) one row a pass in the config, a pair first: 2 rows, over an eighth of 12 MiB
    t = _engine_for(tmp_path, monkeypatch, length=1024, total=12 << 20)
    t.compute.install_run_head()
    assert t.head.run_head == "full"
    t.compute.first_pass(2)
    assert t.head.run_head == "chunked" and t.compute.pass_rows() == 2
    # (d) a resume's head stands whatever the first pass holds
    t = _engine_for(tmp_path, monkeypatch, length=1024, total=12 << 20)
    t.compute.install_run_head()
    t.compute.keep_checkpoint_run_head({"ran_compute": {"run_head": "full"}}, resume=True)
    t.compute.first_pass(2)
    assert t.head.run_head == "full"


@pytest.mark.parametrize("stored,copies", [("bfloat16", 1), ("float16", 1), ("float32", 0),
                                           ("float32_bf16_valued", 0)])
def test_scoring_copies_the_head_at_most_once_in_every_placement(tmp_path, monkeypatch,
                                                                 stored, copies):
    """Scoring with the chunked run head, three slices of log probabilities and turn-end reads:
    a head stored compact (bf16, or fp16 as loaded) and computed in fp32 is copied once, the
    eval copy every later call shares; an fp32 head where it computes is used as it is,
    whatever its values (an fp32 table whose values are bf16 ones included). Any tensor the
    size of the table made by an op (not a view) is counted."""
    torch = pytest.importorskip("torch")
    from torch.utils._python_dispatch import TorchDispatchMode

    from poros.train import run

    t = _engine_for(tmp_path, monkeypatch, length=512)
    t.device = torch.device("cpu")
    lm = t._get_lm_head()
    if stored == "float32_bf16_valued":  # fp32 storage, values exactly bf16 ones
        lm.weight.data = lm.weight.data.to(torch.bfloat16).float()
    else:
        lm.weight.data = lm.weight.data.to(getattr(torch, stored))
    if stored in ("bfloat16", "float16"):
        t._compact_tables = {id(lm.weight): torch.float32}
    t.head.run_head = "chunked"
    t.model.eval()
    shape = tuple(lm.weight.shape)
    made = []

    class Watch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            for x in (out if isinstance(out, (tuple, list)) else (out,)):
                if (isinstance(x, torch.Tensor) and tuple(x.shape) == shape
                        and not getattr(func, "is_view", False)):
                    made.append(func)
            return out

    h = torch.randn(2, 8, shape[1])
    batch = types.SimpleNamespace(tensors=lambda device: {
        "target": torch.zeros(2, 8, dtype=torch.long), "mask": torch.ones(2, 8)})
    with Watch():
        for _ in range(3):
            run.hidden_logprobs(t, h, batch, normed=True)
            rows = run._RowLogits(t, h, normed=True)
            rows[0, [1, 2]]
            rows[1, [3]]
    assert len(made) == copies, made


def test_which_published_lengths_can_take_the_chunked_head_unset():
    """With settings unset: at 512 tokens (one row or a pair) and at 1,024 (one row), no
    vocabulary up to 262,144 takes the chunked head on any card of 8 GiB or more; a pair at
    1,024 does on 8 GiB above a 131,072 vocabulary and on 12 GiB above 196,608, and on no card
    of 16 GiB or more. (A card a little under 8 GiB, an 8 GB laptop's 8,188 MiB, can take it
    with a pair at 512 and a 262,144 vocabulary: under the "8 GiB or more" of this table.) No
    published cell or certified recipe is in that set (the sweep above)."""
    vocabs = range(32_768, 262_144 + 1, 4_096)
    cards = [8, 12, 16, 24, 32, 48, 80, 96]
    for gib in cards:
        total = gib * GiB
        for vocab in vocabs:
            for length, rows in ((512, 1), (512, 2), (1024, 1)):
                got = compute.head_choice(_cfg(max_seq_length=length), vocab=vocab,
                                          total_bytes=total, rows=rows)
                assert got.kernel == "full", (gib, vocab, length, rows)
            pair = compute.head_choice(_cfg(max_seq_length=1024), vocab=vocab,
                                       total_bytes=total, rows=2).kernel
            switches = (gib == 8 and vocab > 131_072) or (gib == 12 and vocab > 196_608)
            assert pair == ("chunked" if switches else "full"), (gib, vocab)
    assert compute.head_choice(_cfg(max_seq_length=512), vocab=262_144,
                               total_bytes=CARD_8, rows=2).kernel == "chunked"


def test_the_updates_uploaded_head_is_widened_once_and_kept(tmp_path, monkeypatch):
    """A compact head's bf16 upload asked for in fp32 (the full logits, the chunked run head's
    fp32 GEMM) is widened on its device once, to the host table's own cast, and every later call
    of the update takes that copy: no pageable copy of the table a call."""
    torch = pytest.importorskip("torch")
    from poros.core.tables import cast_to
    from poros.train.head import DeviceHead

    host = torch.randn(48, 16).to(torch.bfloat16)
    head = DeviceHead(types.SimpleNamespace())
    head.weight_device = host.clone()
    first = head.update_weight(torch.device("cpu"), torch.float32)
    assert first.dtype == torch.float32 and torch.equal(first, cast_to(host, first.device,
                                                                        torch.float32))
    assert head.weight_device is first
    assert head.update_weight(torch.device("cpu"), torch.float32) is first
    head.weight_device = None
    assert head.update_weight(torch.device("cpu"), torch.float32) is None


def test_the_chunked_head_multiplies_only_the_rows_with_a_target(monkeypatch):
    """HeadTokenLogprobs computes the logits of the positions with a target alone (the others
    are 0 and take no gradient), and without a gradient forms no row gradients."""
    torch = pytest.importorskip("torch")
    from poros.core.fused import head

    rows = []
    real = head.HeadTokenLogprobs._logits

    def seen(hc, W, dense):
        rows.append(hc.shape[0])
        return real(hc, W, dense)

    monkeypatch.setattr(head.HeadTokenLogprobs, "_logits", staticmethod(seen))
    g = torch.Generator().manual_seed(3)
    h = torch.randn(2, 9, 16, generator=g, requires_grad=True)
    W = torch.randn(40, 16, generator=g)
    target = torch.randint(0, 40, (2, 9), generator=g)
    target[0, 4:] = -100
    target[1, :2] = -100
    lp = head.head_token_logprobs(h, W, target, None, True)
    assert rows == [int((target != -100).sum())]
    assert bool((lp[target == -100] == 0).all())
    lp.sum().backward()
    assert bool((h.grad[target == -100] == 0).all())
    with torch.no_grad():
        head.head_token_logprobs(h, W, target, None, True)


def test_a_dense_qwen35_takes_the_chunked_head_at_every_length():
    """1.0.5: a dense Qwen3.5 model's run head is chunked unset, at any rows and length; set, a
    resume's record, or a head that is not plain decide as before."""
    def inputs(**kw):
        base = dict(dense_cuda=True, loss_chunked=False, linear_no_bias=True, frozen=True,
                    table_fp32=True, vocab=Q27_VOCAB, total_bytes=CARD_24, rows=1, graphed=True)
        return compute.RunHeadInputs(**{**base, **kw})

    for length in (256, 1024, 2048):
        got = compute.run_head_decision(_cfg(max_seq_length=length), inputs())
        assert got.kernel == "chunked" and got.reason == compute.HEAD_GRAPHED
    assert compute.run_head_decision(_cfg(chunked_head=False), inputs()).kernel == "full"
    assert compute.run_head_decision(_cfg(), inputs(linear_no_bias=False)).kernel == "full"
    assert compute.run_head_decision(_cfg(), inputs(pinned="full")).kernel == "full"
    assert compute.run_head_decision(_cfg(max_seq_length=512), inputs(graphed=False)).kernel \
        == "full"

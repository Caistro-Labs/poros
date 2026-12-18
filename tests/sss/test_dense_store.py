"""A dense model's frozen layers on the SSD store (poros.sss.dense): the same bytes as the RAM
store, so the same training, bit for bit; the file built once and reused while its key matches.

The real path quantizes to NF4 on CUDA (tests/gpu/test_dense_ssd_store.py). On the CPU a tiny
Qwen2's frozen layer tensors stand in for the 4-bit weights: the block manager reads them from the
store a layer's slab at a time, through the same ``SsdSource``, exactly as it reads NF4 slabs.
"""

from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

pytestmark = pytest.mark.skipif(not hasattr(os, "posix_fadvise"), reason="no posix_fadvise")


def _model():
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    return get_peft_model(Qwen2ForCausalLM(cfg), LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "v_proj"], bias="none",
        task_type="CAUSAL_LM"))


def _layers(model):
    from poros.core.arch_registry import discover_named_layers

    return [[(f"{ln}.{n}", p) for n, p in layer.named_parameters() if not p.requires_grad]
            for ln, layer in discover_named_layers(model)]


META = {"model_id": "tiny", "checkpoint": {"revision": "x"}}


def _to_store(model, path, **kw):
    """Move ``model``'s frozen layer tensors into a dense store at ``path`` (built or reused)."""
    from poros.sss.dense import DenseStore

    layers = _layers(model)
    store = DenseStore(path, ssd_options={"direct": False}, **kw)
    reused = store.prepare(META, [[(n, p.dtype, tuple(p.shape)) for n, p in ps] for ps in layers])
    if not reused:
        for ps in layers:
            for n, p in ps:
                store.write(n, p.data)
        store.commit()
    store.open()
    for ps in layers:
        for n, p in ps:
            store.bind(n, p)
            p.data = torch.empty(0, dtype=p.dtype)
    model._poros_dense_store = store
    return store, reused


def _loader(n=16, seq=16):
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, 256, (n, seq), generator=g)

    class _DS(torch.utils.data.Dataset):
        def __len__(self):
            return n

        def __getitem__(self, i):
            return {"input_ids": ids[i], "labels": ids[i].clone()}

    return torch.utils.data.DataLoader(_DS(), batch_size=1, shuffle=False, drop_last=True)


def _train(model, out, path="sequential"):
    from poros.core.config import PorosConfig
    from poros.train.trainer import PorosTrainer

    cfg = PorosConfig(model_name_or_path="dummy", block_size=2, deterministic=True,
                      output_dir=str(out), blockwise_arch_check="off", enable_prefetch=False,
                      per_device_batch_size=1, gradient_accumulation_steps=2, max_steps=4,
                      warmup_steps=0, save_steps=0, eval_steps=0, logging_steps=1,
                      lora_dropout=0.0, path=path)
    tr = PorosTrainer(cfg)
    tr.model = model
    tr.device = torch.device("cpu")
    tr._adapter_backend = "peft"
    tr._setup_blockwise_training()
    metrics = tr.train(_loader(), steps=4, seq_len=16)
    adapters = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    host = {b: dict(s) for b, s in tr.block_manager._cpu_weight_store.items()}
    source = tr._sss_source
    assert tr._block_major_ran is (path != "sequential")  # the loop the path asks for ran
    tr.close()
    return metrics["loss_history"], adapters, host, source


@pytest.mark.parametrize("path", ["sequential", "efficient"])
def test_layers_from_the_ssd_store_train_as_from_ram_bit_for_bit(tmp_path, path):
    ref_loss, ref_ad, _, _ = _train(_model(), tmp_path / "ram", path)
    model = _model()
    store, reused = _to_store(model, tmp_path / "sss" / "tiny.dense.sss")
    assert not reused
    loss, ad, host, source = _train(model, tmp_path / "ssd", path)
    assert loss == ref_loss
    assert sorted(ad) == sorted(ref_ad)
    for k in ref_ad:
        assert torch.equal(ad[k], ref_ad[k]), k
    assert not any(host.values())  # no frozen layer tensor kept a host copy
    assert source is store.source and store.source.stats["reads"] > 0


def test_the_store_is_built_once_and_reused(tmp_path):
    file = tmp_path / "tiny.dense.sss"
    _, reused = _to_store(_model(), file)
    assert not reused and file.exists() and file.with_name(file.name + ".idx").exists()
    stamp = file.stat().st_mtime_ns
    ref_loss, ref_ad, _, _ = _train(_model(), tmp_path / "ram")
    model = _model()
    _, reused = _to_store(model, file)
    assert reused and file.stat().st_mtime_ns == stamp  # read, never written again
    loss, ad, _, _ = _train(model, tmp_path / "again")
    assert loss == ref_loss and all(torch.equal(ad[k], ref_ad[k]) for k in ref_ad)


def test_another_model_or_layout_rebuilds(tmp_path):
    from poros.sss.dense import DenseStore

    file = tmp_path / "tiny.dense.sss"
    _to_store(_model(), file)
    layers = [[("w", torch.uint8, (8, 1))]]
    assert not DenseStore(file).prepare({**META, "model_id": "other"}, layers)


def test_quantization_states_are_committed_with_the_file_and_checked(tmp_path):
    from poros.sss.dense import DenseStore

    file = tmp_path / "q.dense.sss"
    layers = [[("a", torch.uint8, (5, 1)), ("b", torch.uint8, (3, 1))]]
    store = DenseStore(file)
    assert not store.prepare(META, layers)
    store.write("a", torch.arange(5, dtype=torch.uint8).reshape(5, 1))
    store.write("b", torch.arange(3, dtype=torch.uint8).reshape(3, 1))
    states = {"a": {"absmax": torch.tensor([1.5, 2.0])}, "b": {"absmax": torch.tensor([3.0])}}
    store.commit(states)
    again = DenseStore(file)
    assert again.prepare(META, layers)
    got = again.quant_states()
    assert torch.equal(got["a"]["absmax"], states["a"]["absmax"])
    # a states file changed after the commit: the store is not reused
    store.quant_path.write_bytes(store.quant_path.read_bytes() + b" ")
    assert not DenseStore(file).prepare(META, layers)


def test_a_recorded_store_path_is_only_read_the_store_builds_where_told(tmp_path):
    from poros.sss.dense import DenseStore

    recorded, build = tmp_path / "recorded", tmp_path / "build"
    recorded.mkdir()
    layers = [[("w", torch.uint8, (4, 1))]]
    store = DenseStore(recorded / "m.dense.sss", build_path=build)
    assert not store.prepare(META, layers)
    store.write("w", torch.zeros(4, 1, dtype=torch.uint8))
    store.commit()
    assert store.path == build / "m.dense.sss" and store.path.exists()
    assert list(recorded.iterdir()) == []


def test_tensors_sit_512_byte_aligned_in_their_layer_slab(tmp_path):
    from poros.sss.dense import ALIGN, DenseStore

    store = DenseStore(tmp_path / "a.dense.sss")
    store.prepare(META, [[("a", torch.bfloat16, (3,)), ("b", torch.bfloat16, (7, 2))]])
    assert [v.offset % ALIGN for v in store._views.values()] == [0, 0]
    store.abort()


def test_the_disk_check_counts_the_quantization_states_and_a_failed_commit_leaves_none(
        tmp_path, monkeypatch):
    import shutil

    import safetensors.torch

    from poros.core.errors import PorosDiskError
    from poros.sss.dense import DenseStore
    from poros.sss.format import ALIGNMENT, HEADER_NBYTES

    n = 64 * ALIGNMENT
    layers = [[("w", torch.uint8, (n, 1))]]
    real = shutil.disk_usage
    room = real(tmp_path)._replace(free=HEADER_NBYTES + n)  # the slab's room, not the .qs's
    monkeypatch.setattr(shutil, "disk_usage", lambda p: room)
    with pytest.raises(PorosDiskError):
        DenseStore(tmp_path / "full.dense.sss").prepare(META, layers)
    monkeypatch.setattr(shutil, "disk_usage", real)

    def full(flat, path):  # the disk fills while the states are written
        open(path, "wb").write(b"partial")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(safetensors.torch, "save_file", full)
    store = DenseStore(tmp_path / "q.dense.sss")
    assert not store.prepare(META, layers)
    store.write("w", torch.zeros(n, 1, dtype=torch.uint8))
    with pytest.raises(OSError):
        store.commit({"w": {"absmax": torch.ones(2)}})
    assert list(tmp_path.iterdir()) == []


def test_a_read_ahead_load_starts_the_disk_reads_and_copies_when_the_block_is_asked_for(
        tmp_path):
    """A load on the read-ahead stream returns at once with the block's slabs in flight; the load
    that asks for the block copies them, the same bytes."""
    from poros.core.residency import BlockManager

    model = _model()
    want = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    store, _ = _to_store(model, tmp_path / "m.dense.sss")
    bm = BlockManager(model, block_size=2, managed_parameter_filter=lambda _n, p: (
        not p.requires_grad), train_managed_parameters=False)
    bm.attach_store(store)
    cpu = torch.device("cpu")
    bm.load_block_for_inference(1, cpu, stream=object())  # read ahead: nothing copied yet
    params = dict(bm.get_block_named_parameters(1))
    assert all(p.numel() == 0 for p in params.values())
    assert store.source.stats["hinted"] == 2  # its two layers' slabs are being read
    bm.load_block_for_inference(1, cpu)
    for name, p in bm.get_block_named_parameters(1):
        key = name.replace("base_model.model.", "", 1)
        assert torch.equal(p.data, next(v for k, v in want.items() if k.endswith(key))), name
    assert store.source.stats["prefetch_hits"] == 2 and store.source.stats["sync_reads"] == 0


def test_held_out_scoring_reads_each_layer_once_and_scores_as_from_ram(tmp_path):
    from poros.core.config import PorosConfig
    from poros.train.trainer import PorosTrainer

    def trainer(model, out):
        cfg = PorosConfig(model_name_or_path="dummy", block_size=2, deterministic=True,
                          output_dir=str(out), blockwise_arch_check="off",
                          enable_prefetch=False, lora_dropout=0.0)
        tr = PorosTrainer(cfg)
        tr.model, tr.device, tr._adapter_backend = model, torch.device("cpu"), "peft"
        tr._setup_blockwise_training()
        return tr

    ram = trainer(_model(), tmp_path / "ram")
    rows: list = []
    ref = ram._eval_pass(_loader(n=6), row_losses=rows)
    model = _model()
    store, _ = _to_store(model, tmp_path / "m.dense.sss")
    ssd = trainer(model, tmp_path / "ssd")
    got_rows: list = []
    before = store.source.stats["reads"]
    rng = torch.get_rng_state()
    got = ssd._eval_pass(_loader(n=6), row_losses=got_rows)
    assert torch.equal(torch.get_rng_state(), rng)  # a scored run trains the same bytes after
    assert got == ref and got_rows == rows
    assert store.source.stats["reads"] - before == 4  # each of the 4 layers once, not 6 times
    ssd._SCORED_GROUP_BYTES = 1  # a group a batch: the same score, read once a batch
    assert ssd._eval_pass(_loader(n=6)) == (ref[0], ref[1])
    ram.close()
    ssd.close()


def test_a_runs_held_out_score_reads_each_layer_once_and_scores_as_from_ram(tmp_path):
    """poros.Run.evaluate (what poros train scores with): the same numbers as the RAM store,
    each layer read once for all the held-out batches."""
    from poros.train.run import Run
    from tests.test_run_api import Tok, _chats
    from tests.test_train_loop_cpu import _make_trainer, _tiny_peft_qwen2

    def run_on(name, store):
        torch.manual_seed(0)
        model, _ = _tiny_peft_qwen2(torch)
        kept = _to_store(model, tmp_path / "s.dense.sss")[0] if store else None
        return Run.from_trainer(_make_trainer(torch, model, str(tmp_path / name)), Tok()), kept

    ram, _ = run_on("ram", False)
    ref = ram.evaluate(_chats())
    ssd, store = run_on("ssd", True)
    before = store.source.stats["reads"]
    assert ssd.evaluate(_chats()) == ref
    assert store.source.stats["reads"] - before == 4  # 4 batches of 2 rows, 4 layers once

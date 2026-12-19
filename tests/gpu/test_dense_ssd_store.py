"""store: ssd on a dense NF4 model (poros.sss.dense), CUDA: the decoder layers' 4-bit weights live
in a .sss file, not host RAM, and every path trains the same losses and adapters as the RAM store,
bit for bit, on the run that builds the file and on the run that reuses it."""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.gpu

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("NF4 needs CUDA", allow_module_level=True)
pytest.importorskip("bitsandbytes")
transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(vocab_size=32000, hidden_size=128, intermediate_size=320,
                                   num_hidden_layers=6, num_attention_heads=4,
                                   num_key_value_heads=2, tie_word_embeddings=False)
    model = transformers.AutoModelForCausalLM.from_config(cfg)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.05)
    path = tmp_path_factory.mktemp("qwen2_tiny")
    model.to(torch.bfloat16).save_pretrained(path)
    return str(path)


def _train(checkpoint, out, **knobs):
    from poros.train.trainer import PorosTrainer

    base = dict(output_dir=str(out), quantization="nf4", block_size=2, max_steps=3, save_steps=0,
                progress=False, lora_dropout=0.0, learning_rate=1e-3, warmup_steps=0,
                gradient_accumulation_steps=4, per_device_batch_size=1, max_seq_length=48,
                blockwise_arch_check="off", eval_split=0)
    base.update(knobs)
    tr = PorosTrainer.from_pretrained(checkpoint, **base)
    store = getattr(tr.model, "_poros_dense_store", None)
    reused = None if store is None else store.reused
    metrics = tr.train("synthetic", steps=3, seq_len=48)
    adapters = {n: p.detach().cpu().clone()
                for n, p in tr.model.named_parameters() if p.requires_grad}
    host = sum(t.numel() for s in tr.block_manager._cpu_weight_store.values() for t in s.values()
               if t.dtype == torch.uint8)
    tr.close()
    torch.cuda.empty_cache()
    return metrics["loss_history"], adapters, reused, host


@pytest.mark.parametrize("path", ["sequential", "efficient", "fast"])
def test_the_ssd_store_trains_as_the_ram_store_bit_for_bit(checkpoint, tmp_path, path,
                                                            monkeypatch):
    # the blocks kept after update 1 (poros.train.compute) would leave the RAM store's 4-bit
    # layers on the GPU, and the reference run no host bytes: off, so each store is what holds them
    monkeypatch.setenv("POROS_KEEP_BLOCKS", "0")
    ref_loss, ref_ad, _, ram_host = _train(checkpoint, tmp_path / "ram", path=path)
    assert ram_host > 0  # the RAM store holds the 4-bit layers in host RAM
    sss = tmp_path / "sss"
    for run, built in (("build", False), ("reuse", True), ("resident", True)):
        extra = dict(resident_blocks=1) if run == "resident" else {}
        loss, ad, reused, host = _train(checkpoint, tmp_path / run, path=path, store="ssd",
                                        store_path=str(sss), **extra)
        assert reused is built, run
        assert host == 0, run  # no 4-bit layer in host RAM
        assert loss == ref_loss, run
        for k in ref_ad:
            assert torch.equal(ad[k], ref_ad[k]), f"{run}: {k}"
    assert len(list(sss.glob("*.dense.sss"))) == 1

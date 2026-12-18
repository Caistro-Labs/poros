"""A streamed block's page-locked weights cross in one copy per run of back-to-back host tensors
(BlockManager._copy_spans), each parameter a view of one device buffer: the same bytes as one
copy per tensor, on the prefetch stream and the default one, and the block releases as before."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.gpu

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("page-locked copies need CUDA", allow_module_level=True)
transformers = pytest.importorskip("transformers")

from poros.core.residency import BlockManager  # noqa: E402


def _model():
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(vocab_size=256, hidden_size=256, intermediate_size=512,
                                   num_hidden_layers=4, num_attention_heads=4,
                                   num_key_value_heads=2)
    model = transformers.Qwen2ForCausalLM(cfg).to("cuda", torch.bfloat16)
    ref = {n: p.detach().clone() for n, p in model.named_parameters()}
    bm = BlockManager(model, block_size=2)
    bm.offload_all_to_cpu()
    return model, bm, ref


@pytest.mark.parametrize("on_prefetch", [False, True])
def test_a_block_loads_in_few_copies_with_the_same_bytes(on_prefetch):
    model, bm, ref = _model()
    dev = torch.device("cuda", torch.cuda.current_device())
    named = dict(model.named_parameters())
    for block_id in range(bm.num_blocks):
        copies = bm.h2d_copy_count
        stream = torch.cuda.Stream() if on_prefetch else None
        bm.load_block_for_inference(block_id, device=dev, stream=stream)
        if stream is not None:
            torch.cuda.current_stream().wait_stream(stream)
        params = list(bm.get_block_named_parameters(block_id))
        assert bm.h2d_copy_count - copies < len(params) // 2  # runs, not one copy a tensor
        for name, p in params:
            assert p.device == dev and not p.requires_grad
            assert torch.equal(p.data, ref[name]), name
            assert p.data.is_contiguous() and p.data.shape == ref[name].shape
        bases = {p.data.untyped_storage().data_ptr() for _, p in params}
        assert len(bases) < len(params)  # views of a few buffers
        bm.release_block(block_id)
        assert all(named[n].data.numel() == 0 for n, _ in params)
    torch.cuda.synchronize()


def test_bytes_counted_are_the_tensors_bytes():
    model, bm, _ = _model()
    want = sum(t.numel() * t.element_size() for b in bm._cpu_weight_store.values()
               for t in b.values())
    for block_id in range(bm.num_blocks):
        bm.load_block_for_inference(block_id, device=torch.device("cuda"))
        bm.release_block(block_id)
    assert bm.h2d_bytes_total == want

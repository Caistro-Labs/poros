"""poros.core.graph_key: what a layer's CUDA graphs are kept apart by, beside its tensors. The
layers of one model that shared graphs still do; two models of one shape and other constants, or a
switch read during the call, do not (each switch on a real capture: tests/gpu/test_layer_graphs)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from poros.core import graph_key  # noqa: E402

REAL = Path(__file__).resolve().parents[1] / "metal" / "real_configs"


def _layers(name):
    from transformers import AutoConfig, AutoModel

    raw = json.loads((REAL / name).read_text())
    kind = raw.get("text_config", raw)["model_type"]
    if kind not in __import__("transformers").CONFIG_MAPPING:
        pytest.skip(f"this transformers has no {kind}")
    text = AutoConfig.for_model(**raw.get("text_config", raw))
    with torch.device("meta"):
        return AutoModel.from_config(text).layers


@pytest.mark.parametrize("name", ["qwen3_8_27b.json", "muse_glimmer_1_5_30b.json"])
def test_the_layers_of_a_real_model_share_as_before(name):
    kinds = {}
    for layer in _layers(name):
        attn = getattr(layer, "self_attn", None)
        kind = getattr(layer, "block_type", None), getattr(attn, "sliding_window", None)
        kinds.setdefault(kind, set()).add(graph_key.settings(layer))
    assert len(kinds) == 2 and all(len(seen) == 1 for seen in kinds.values())


def test_a_constant_of_the_kernels_is_a_setting():
    layer = _layers("qwen3_8_27b.json")[0]
    was = graph_key.settings(layer)
    layer.input_layernorm.eps *= 2
    assert graph_key.settings(layer) != was


def test_torchs_own_switches():
    was, tf32 = graph_key.process(), torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = not tf32
        assert graph_key.process() != was
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    assert graph_key.process() == was


def test_qwen4s_layers_share_as_before_and_keep_its_kernel_switches_apart(monkeypatch):
    from tests.moe import require_tested_transformers

    require_tested_transformers()
    from poros.moe.qwen4 import layer_graphs, modeling
    from tests.moe.qwen4_tiny import tiny_config

    text = tiny_config().text_config
    kinds = [text.layer_types[i % text.num_hidden_layers] for i in range(12)]
    text.layer_types, text.num_hidden_layers = kinds, len(kinds)
    layers = [modeling.Qwen4MoeTextDecoderLayer(text, i) for i in range(len(kinds))]

    def keys():
        for layer in layers:
            layer.__dict__.pop("_poros_lg_key", None)
        return [layer_graphs._kind_key(layer) for layer in layers]

    was = keys()
    with monkeypatch.context() as m:
        m.setattr(graph_key, "settings", lambda module: ())
        assert len(set(was)) == len(set(keys())) < len(layers)
    for name in ("POROS_QWEN4_GDN", "POROS_QWEN4_ATTENTION", "POROS_QWEN4_HC"):
        with monkeypatch.context() as m:
            m.setenv(name, "torch")
            assert not set(keys()) & set(was), name

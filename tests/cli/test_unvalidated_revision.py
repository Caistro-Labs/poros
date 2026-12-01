"""--unvalidated at a pinned revision reads the architecture there, as it reads the family there;
without the flag, or without a revision, the reader is called as the release calls it."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from poros.cli.verbs import arch  # noqa: E402

# SmolLM2-135M's config: a llama, which the registry does not name (tests/cli/test_unvalidated.py)
LLAMA = {"model_type": "llama", "architectures": ["LlamaForCausalLM"], "hidden_size": 576,
         "intermediate_size": 1536, "num_hidden_layers": 30, "num_attention_heads": 9,
         "num_key_value_heads": 3, "vocab_size": 49152, "max_position_embeddings": 8192,
         "rms_norm_eps": 1e-5, "rope_theta": 100000, "tie_word_embeddings": True}
QWEN2 = {"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"], "hidden_size": 896,
         "intermediate_size": 4864, "num_hidden_layers": 24, "num_attention_heads": 14,
         "num_key_value_heads": 2, "vocab_size": 151936}


@pytest.fixture
def two_families(monkeypatch):
    """A stand-in Hub repo: a validated Qwen2 at the default branch, a llama (not validated,
    dense) at revision "pinned". Records each read's revision."""
    reads = []

    def from_hub(model, *revision):
        reads.append(revision)
        return arch._Seen(LLAMA if revision == ("pinned",) else QWEN2)

    monkeypatch.setattr(arch, "_from_hub", from_hub)
    return reads


def test_the_pinned_architecture_is_the_one_read(two_families, monkeypatch):
    import poros.cli.train_cmd as train_cmd
    from poros.cli import contract

    refused = []
    monkeypatch.setattr(contract, "refused", lambda r: refused.append(r.reason))
    monkeypatch.setattr("poros.core.arch_registry.assert_this_command", lambda mt: None)
    train_cmd._assert_family("org/two-families", "llama", False, "pinned")
    assert refused == [] and two_families == [("pinned",)]


def test_without_a_revision_the_reader_is_called_as_released(two_families, monkeypatch):
    import poros.cli.train_cmd as train_cmd
    from poros.cli import contract

    refused = []
    monkeypatch.setattr(contract, "refused", lambda r: refused.append(r.reason))
    monkeypatch.setattr("poros.core.arch_registry.assert_this_command", lambda mt: None)
    train_cmd._assert_family("org/two-families", "llama", False, None)
    assert two_families == [()]  # no revision argument reached the reader
    assert refused  # the default branch's qwen2 is not the llama asserted, as released


def test_the_hub_reader_sends_no_revision_unless_given(monkeypatch):
    import huggingface_hub

    asked = []

    class Api:
        def __init__(self, token=None):
            pass

        def model_info(self, model, **kw):
            asked.append(("info", kw.get("revision", "absent")))
            raise OSError("offline")

    def download(model, name, **kw):
        asked.append(("config", kw.get("revision", "absent")))
        raise OSError("offline")

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    arch._from_hub("org/m")
    arch._from_hub("org/m", "pinned")
    assert asked == [("info", "absent"), ("config", "absent"),
                     ("info", "pinned"), ("config", "pinned")]

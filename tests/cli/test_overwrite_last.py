"""`poros train --overwrite` clears the earlier run last: once this run's data has been read whole,
as it trains it, on every machine and by every loop."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("datasets")

from poros.cli import train_cmd  # noqa: E402
from poros.core.config import PorosConfig  # noqa: E402
from tests.conftest import Tok  # noqa: E402

CHAT = {"messages": [{"role": "user", "content": "q" * 300}, {"role": "assistant", "content": "a"}]}
BAD = {"sft": (CHAT, "every row's answer is cut away"), "classic": ({"n": 1}, "0 usable training")}


class _Tok(Tok):
    pad_token = eos_token = "x"
    pad_token_id = eos_token_id = 0

    def __call__(self, said, **how):
        ids = [self.enc(x) for x in ([said] if isinstance(said, str) else said)]
        out = {"input_ids": ids, "attention_mask": [[1] * len(x) for x in ids]}
        if "return_tensors" in how:  # a Mac's rows: padded to the length
            import torch

            pad = [x + [0] * (how["max_length"] - len(x)) for x in ids]
            out = {"input_ids": torch.tensor(pad), "attention_mask": torch.tensor(pad) * 0}
        return {k: v[0] for k, v in out.items()} if isinstance(said, str) else out


@pytest.mark.parametrize("mac", [False, True], ids=["cuda", "mac"])
@pytest.mark.parametrize("loop", list(BAD))
def test_data_that_does_not_train_leaves_the_earlier_run(loop, mac, tmp_path, monkeypatch):
    row, said = BAD[loop]
    data = tmp_path / "rows.jsonl"
    data.write_text(json.dumps(row) + "\n")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr("poros.core.tokenizer.load_tokenizer", lambda *a, **k: _Tok())
    monkeypatch.setattr(train_cmd, "_before_the_load", lambda *a, **k: SimpleNamespace(
        choice=SimpleNamespace(name=loop, shape="chats" if loop == "sft" else None), sim=False,
        mac=mac, replaces=True, gpu="", card=24.0, redecide=None, mt=None, attention=None))
    monkeypatch.setattr(train_cmd, "_steps_left_none", lambda *a: None)
    monkeypatch.setattr(train_cmd, "_show_settings", lambda *a, **k: None)
    monkeypatch.setattr("poros.train.trainer.PorosTrainer.from_pretrained",
                        lambda *a, **k: pytest.fail("loaded"))
    cleared = []

    def told(exc):
        raise exc

    cfg = PorosConfig(model_name_or_path="m", dataset=str(data), max_seq_length=64,
                      output_dir=str(tmp_path / "out"))
    with pytest.raises(Exception, match=said):
        train_cmd.run(cfg, config_path="", resume_from=None, trust_remote_code=False,
                      friendly_error=told, replaces=True, began=lambda: cleared.append(1))
    assert not cleared

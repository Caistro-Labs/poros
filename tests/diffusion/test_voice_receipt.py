import json
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("safetensors")


def test_voice_receipt_records_the_placement(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    from poros.diffusion import voice
    from poros.diffusion.recipe import Recipe

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = torch.nn.ModuleDict({"to_q": torch.nn.Linear(4, 4)})

        def forward(self, mel, text):
            return (self.transformer["to_q"](mel).square().mean(),)

    def tiny(r):
        model = Tiny().requires_grad_(False)
        voice.inject_adapter_in_model(voice.LoraConfig(r=2, target_modules=["to_q"]),
                                      model.transformer)
        return model

    def mels(model, sources, folder, cache):
        paths = [folder / f"{i}.safetensors" for i, _ in enumerate(sources)]
        for path in paths:
            save_file({"mel": torch.ones(1, 3, 4)}, path)
        return paths, 0

    monkeypatch.setattr(voice, "_model", tiny)
    monkeypatch.setattr(voice, "prepare_mels", mels)
    monkeypatch.setattr(voice, "read_splits", lambda *_: ([("a.wav", "hi")], [("b.wav", "yo")]))
    monkeypatch.setitem(sys.modules, "poros.diffusion.f5.utils",
                        SimpleNamespace(convert_char_to_pinyin=lambda text: text))
    out = tmp_path / "run"
    out.mkdir()
    recipe = Recipe(media="voice", data=tmp_path / "d.jsonl", output=out, device="cpu", steps=1)
    voice.train(recipe, torch.device("cpu"), out)
    assert json.loads((out / "receipt.json").read_text())["placement"] == "resident"


def test_an_interrupted_voice_run_resumes_to_the_same_adapter(tmp_path, monkeypatch):
    import random

    from safetensors.torch import save_file

    from poros.diffusion import voice
    from poros.diffusion.recipe import Recipe

    calls = []

    class Tiny(torch.nn.Module):  # draws from torch and Python RNG, as CFM does
        def __init__(self):
            super().__init__()
            self.transformer = torch.nn.ModuleDict({"to_q": torch.nn.Linear(4, 4)})

        def forward(self, mel, text):
            calls.append(1)
            if stop and len(calls) == stop:
                raise KeyboardInterrupt
            noisy = mel * random.random() + torch.randn_like(mel)
            return (torch.nn.functional.dropout(self.transformer["to_q"](noisy), 0.5,
                                                self.training).square().mean(),)

    def tiny(r):
        model = Tiny().requires_grad_(False)
        voice.inject_adapter_in_model(voice.LoraConfig(r=2, target_modules=["to_q"]),
                                      model.transformer)
        return model

    def mels(model, sources, folder, cache):
        paths = [folder / f"{i}.safetensors" for i, _ in enumerate(sources)]
        for i, path in enumerate(paths):
            save_file({"mel": torch.full((1, 3, 4), float(i + 1))}, path)
        return paths, 0

    monkeypatch.setattr(voice, "_model", tiny)
    monkeypatch.setattr(voice, "prepare_mels", mels)
    monkeypatch.setattr(voice, "read_splits", lambda *_: (
        [("a.wav", "hi"), ("c.wav", "ho")], [("b.wav", "yo")]))
    monkeypatch.setitem(sys.modules, "poros.diffusion.f5.utils",
                        SimpleNamespace(convert_char_to_pinyin=lambda text: text))
    weights = []
    # b stops in its third step, then resumes; c stops in the held-out pass after its last update
    for name, stop in (("a", 0), ("b", 4), ("b", 0), ("c", 6), ("c", 0)):
        calls.clear()
        out = tmp_path / name / "run"
        out.mkdir(parents=True, exist_ok=True)
        recipe = Recipe(media="voice", data=tmp_path / "d.jsonl", output=out, device="cpu",
                        steps=4, checkpoint_every=2, validation_data=tmp_path / "h.jsonl")
        try:
            voice.train(recipe, torch.device("cpu"), out)
        except KeyboardInterrupt:
            assert (tmp_path / name / ".run.resume.pt").exists()
            continue
        weights.append((out / "adapter" / "adapter_model.safetensors").read_bytes())
    assert weights[0] == weights[1] == weights[2]

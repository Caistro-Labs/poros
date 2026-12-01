"""The on-card check's rules that need no model (poros.moe.card_check): when a passed check is
reused, what its comparison counts as the same bits, what its reuse key holds, and when a retry
cuts a smaller slice."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
# Inkling stands in for a carried family here, validated or not (tests/conftest.py)
pytestmark = pytest.mark.usefixtures("inkling_carried")

from poros.core.config import PorosConfig  # noqa: E402
from poros.moe import card_check  # noqa: E402


def _passed(folder, ident):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "card_check.json").write_text(json.dumps(
        {"passed": True, "loss": card_check.LOSS_OWN, "identity": ident}))


@pytest.mark.parametrize("revision, reused", [
    (None, False), ("main", False), ("v1.0", False), ("a" * 39, False),
    ("0123456789abcdef0123456789abcdef01234567", True),
    ("0123456789ABCDEF0123456789ABCDEF01234567", True),
])
def test_a_hub_check_is_reused_only_at_a_commit_hash(tmp_path, revision, reused):
    """A branch (main) or a tag can move to new weights under the same name: their pass is
    never reused; a full commit hash names one snapshot."""
    config = PorosConfig(model_name_or_path="org/model", output_dir=str(tmp_path / "run"))
    ident = {"model": "org/model", "revision": revision, "files": None}
    _passed(tmp_path / "run", ident)
    assert (card_check.reusable(config, ident) is not None) is reused


def test_a_local_folder_is_reused_by_its_files(tmp_path):
    config = PorosConfig(model_name_or_path=str(tmp_path), output_dir=str(tmp_path / "run"))
    ident = {"model": str(tmp_path), "revision": None, "files": [["config.json", 2, 1]]}
    _passed(tmp_path / "run", ident)
    assert card_check.reusable(config, ident) is not None


def _arm(loss, norm, weight):
    return {"losses": [torch.tensor(loss)], "norms": [torch.tensor(norm)],
            "adapters": {"a": weight}, "loss": card_check.LOSS_OWN}


def test_signed_zeros_are_not_the_same_bits():
    plus = torch.zeros(4, dtype=torch.bfloat16)
    minus = -plus
    assert torch.equal(plus, minus)  # what the values say
    same = card_check.compare(_arm(1.0, 2.0, plus), _arm(1.0, 2.0, plus.clone()))
    assert same["passed"]
    out = card_check.compare(_arm(1.0, 2.0, plus), _arm(1.0, 2.0, minus))
    assert not out["passed"] and out["differs"] == ["adapter weights"]
    out = card_check.compare(_arm(0.0, 2.0, plus), _arm(-0.0, -0.0, plus))
    assert out["differs"] == ["losses", "gradient norms"]


def test_a_nan_in_both_arms_still_fails_and_dtypes_must_match():
    nan = float("nan")
    assert not card_check.compare(_arm(nan, 1.0, torch.zeros(2)),
                                  _arm(nan, 1.0, torch.zeros(2)))["passed"]
    out = card_check.compare(_arm(1.0, 1.0, torch.zeros(2)),
                             _arm(1.0, 1.0, torch.zeros(2, dtype=torch.float64)))
    assert out["differs"] == ["adapter weights"]


def _ident(tmp_path, **settings):
    config = PorosConfig(model_name_or_path=str(tmp_path), output_dir=str(tmp_path / "r"),
                         **settings)
    return card_check.identity(config, torch.device("cpu"), "inkling2_loop", "released",
                               "reference")


def test_the_reuse_key_holds_what_the_arms_load_and_stream_with(tmp_path):
    """The attention implementation, the dense layers' block size (block-major: 1) and the
    store's options change what the arms run: another of any is checked again."""
    base = _ident(tmp_path, path="sequential")
    for other, field in ((dict(attn_implementation="eager"), "attn_implementation"),
                         (dict(path="efficient"), "dense_block_size"),
                         (dict(store_options={"cache": "4G"}), "store_options")):
        changed = _ident(tmp_path, **{"path": "sequential", **other})
        assert changed["settings"][field] != base["settings"][field], other
        assert changed != base, other
    assert _ident(tmp_path, path="sequential") == base
    assert json.loads(json.dumps(base)) == base  # what card_check.json keeps


def test_no_smaller_slice_for_a_family_the_slicer_does_not_cut_or_an_unsized_one():
    inkling = {"model_type": "inkling2_loop", "text_config": {
        "model_type": "inkling2_loop_text", "num_hidden_layers": 24, "n_routed_experts": 64,
        "num_experts_per_tok": 4}}
    assert card_check._smaller(inkling, None) == (24, 48)
    other = {"model_type": "qwen3_moe", "num_hidden_layers": 4, "num_experts": 8}
    assert card_check._smaller(other, None) is None
    unsized = {"model_type": "inkling2_loop", "text_config": {"num_hidden_layers": 24}}
    assert card_check._smaller(unsized, None) is None


def test_the_revision_a_run_trains_is_the_one_its_carried_family_is_read_at(monkeypatch):
    """--unvalidated with a pinned model_revision: the carried family's reasons are read at that
    revision, not at the Hub's default branch."""
    import sys

    import poros.preflight.arch as preflight_arch
    from poros.preflight import command

    if sys.platform == "darwin":
        pytest.skip("a Mac reads no carried family here")
    seen = []
    monkeypatch.setattr(preflight_arch, "carried_refusal",
                        lambda model, model_type, revision=None: seen.append(revision) or "")
    assert command.unvalidated_refusal("org/model", "inkling2_loop", False, lambda m: None,
                                       revision="0123abc") is None
    assert seen == ["0123abc"]


def test_the_train_command_passes_its_revision_to_the_assertion(monkeypatch):
    import poros.cli.train_cmd as train_cmd
    from poros.preflight import command

    seen = []

    def refusal(model, model_type, trust_remote_code, reading, revision=None):
        seen.append(revision)

    monkeypatch.setattr(command, "unvalidated_refusal", refusal)
    monkeypatch.setattr("poros.core.arch_registry.assert_this_command", lambda mt: None)
    train_cmd._assert_family("org/model", "inkling2_loop", False, "0123abc")
    assert seen == ["0123abc"]


def test_unvalidated_asserts_the_family_at_the_pinned_revision(monkeypatch):
    """A stand-in Hub repo whose default branch is Inkling 2 and whose pinned revision is a
    Qwen2: the family asserted is the pinned revision's; with no revision nothing more is
    read."""
    import poros.cli.train_cmd as train_cmd
    import poros.plan.configs as configs

    read = []

    def config(model, revision=None):
        read.append(revision)
        return {"model_type": "qwen2"} if revision == "pinned" else {
            "model_type": "inkling2_loop"}

    monkeypatch.setattr(configs, "read_model_config", config)
    assert train_cmd._family_trained("org/model", "inkling2_loop", "pinned") == "qwen2"
    assert train_cmd._family_trained("org/model", "inkling2_loop", None) == "inkling2_loop"
    assert read == ["pinned"]
    monkeypatch.setattr(configs, "read_model_config", lambda model, revision=None: None)
    assert train_cmd._family_trained("org/model", "inkling2_loop", "pinned") == "inkling2_loop"



def _pinned_repo(monkeypatch, pinned, default):
    """A stand-in Hub repo: config.json ``pinned`` at revision "pinned", ``default`` (None: no
    config.json) at the default branch."""
    import poros.plan.configs as configs

    monkeypatch.setattr(configs, "read_model_config", lambda model, revision=None: (
        pinned if revision == "pinned" else default))


def test_on_a_mac_the_pinned_family_meets_the_looped_gate(monkeypatch):
    """--unvalidated on a Mac, Inkling 2 at the default branch and a Qwen2 at the pin: the pin's
    family is what the looped-decoder gate reads, so the run is not refused; the pin's Inkling
    2 is refused, and without the flag the release's line reads the default branch's family.
    The gate refuses a looped decoder whose visits the Mac's path does not run: Inkling 2 stands
    for one here, its entry taken out of ``poros.metal.VISIT_FAMILIES``."""
    import poros.cli.train_cmd as train_cmd
    import poros.metal
    from poros.cli import contract

    monkeypatch.setattr(poros.metal, "VISIT_FAMILIES", frozenset())
    refused = []
    monkeypatch.setattr(contract, "refused", lambda r: refused.append(r.title))
    _pinned_repo(monkeypatch, {"model_type": "qwen2"}, {"model_type": "inkling2_loop"})
    assert train_cmd._family_gate("org/m", "inkling2_loop", "pinned", True, mac=True) == "qwen2"
    assert refused == []
    _pinned_repo(monkeypatch, {"model_type": "inkling2_loop"}, {"model_type": "qwen2"})
    train_cmd._family_gate("org/m", "qwen2", "pinned", True, mac=True)
    assert refused == ["Not on a Mac"]
    assert train_cmd._family_gate("org/m", "qwen2", "pinned", False, mac=True) == "qwen2"
    assert refused == ["Not on a Mac"]  # no flag: the default branch's family, as released


def test_on_a_mac_the_pinned_inkling_2_is_not_refused_as_looped(monkeypatch):
    """The Mac's path runs Inkling 2's visits: at the pin, with --unvalidated, the looped gate
    lets it through (its not being validated is the assertion's to lift)."""
    import poros.cli.train_cmd as train_cmd
    from poros.cli import contract

    refused = []
    monkeypatch.setattr(contract, "refused", lambda r: refused.append(r.title))
    _pinned_repo(monkeypatch, {"model_type": "inkling2_loop"}, {"model_type": "qwen2"})
    assert train_cmd._family_gate("org/m", "qwen2", "pinned", True, mac=True) == "inkling2_loop"
    assert refused == []


def test_a_config_only_at_the_pin_names_the_family(monkeypatch):
    import poros.cli.train_cmd as train_cmd

    _pinned_repo(monkeypatch, {"model_type": "qwen2"}, None)
    assert train_cmd._family_trained("org/m", None, "pinned") == "qwen2"


def test_a_pinned_model_type_that_is_not_a_name_reads_as_unknown(monkeypatch):
    """A list (or any non-name) at the pin is "unknown", which the ordinary architecture
    refusal refuses, never a TypeError."""
    import poros.cli.train_cmd as train_cmd
    from poros.preflight import command

    _pinned_repo(monkeypatch, {"model_type": ["qwen2"]}, {"model_type": "qwen2"})
    kind = train_cmd._family_trained("org/m", "qwen2", "pinned")
    assert kind == "unknown"
    seen = type("Seen", (), {"refused": "its family could not be read", "model_type": "unknown"})
    refusal = command.unvalidated_refusal("org/m", kind, False, lambda m: seen(),
                                          revision="pinned")
    assert refusal is not None and refusal.code == "E_ARCH_UNSUPPORTED"

def test_the_disk_is_measured_where_the_slice_is_made(tmp_path, monkeypatch):
    """The check measures free space in the folder the slice's own folder is made in."""
    from types import SimpleNamespace

    measured, made = [], []
    monkeypatch.setattr(card_check, "_room_on_disk", lambda folder, need: measured.append(folder))
    monkeypatch.setattr(card_check, "slice_bytes", lambda *a, **k: 1)

    def cut(src, dst, layers, experts):
        made.append(dst.parent)
        raise RuntimeError("stop here")

    import poros.moe.inkling2.slice as slicer

    monkeypatch.setattr(slicer, "cut", cut)
    config = SimpleNamespace(output_dir=str(tmp_path / "run"), store="ram")
    with pytest.raises(RuntimeError, match="stop here"):
        card_check._attempt("inkling2_loop", config, "cpu", "slice", (6, 3), None, None,
                            lambda: tmp_path, None)
    assert measured == made == [tmp_path / "run"]


def test_a_shard_with_a_damaged_header_length_is_refused_after_eight_bytes(tmp_path, monkeypatch):
    import builtins

    from poros.moe.inkling2 import slice as slicer

    shard = tmp_path / "model.safetensors"
    shard.write_bytes((2**62).to_bytes(8, "little") + b"{}" + b"\0" * 4096)
    reads = []
    real_open = builtins.open

    class Counting:
        def __init__(self, f):
            self.f = f

        def read(self, n=-1):
            out = self.f.read(n)
            reads.append(len(out))
            return out

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.f.close()

    monkeypatch.setattr(builtins, "open", lambda p, *a, **k: Counting(real_open(p, *a, **k))
                        if str(p) == str(shard) else real_open(p, *a, **k))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "inkling2_loop",
                                                      "n_routed_experts": 8}))
    for read_it in (slicer.header, slicer._names,
                    lambda shard: card_check.slice_bytes(tmp_path, 6, 3)):
        with pytest.raises(ValueError):
            read_it(shard)
    assert sum(reads) <= 3 * 8  # the length alone, each time

"""`poros init` and `poros train <config>`: a config scaffolded, trained
(the flow itself is ``poros.cli.train_cmd``; the gate before the download renders
``poros.preflight.fit``), and planned."""

from __future__ import annotations

import dataclasses
import functools
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

import typer

from poros.cli import contract
from poros.cli.contract import refuse
from poros.cli.errors import _friendly_error
from poros.cli.root import _JSON_OPTION, _load_yaml_config, _no_grants, _ui, app
from poros.core import checkpoints as ckpt_contract
from poros.preflight import arch as preflight_arch
from poros.preflight import command

if TYPE_CHECKING:  # torch-free at runtime; PorosConfig is imported per-command
    from poros.core.config import PorosConfig


def _starter_config_yaml(model: str, dataset: str, output: str) -> str:
    """The YAML `poros init` writes: three required fields, defaults explained."""
    import json

    # json.dumps produces valid double-quoted YAML scalars, so user-supplied
    # values can never break the file.
    q = json.dumps
    if sys.platform == "darwin":
        intro = ("# On a Mac, Poros picks the rest for the model. "
                 "Full reference: poros schema config")
        source = "an HF Hub id"
        knobs = "# lora_rank: 16           # higher = more adapter capacity, more memory\n"
    else:
        intro = """\
# Everything omitted uses the validated defaults (NF4, rank-16 LoRA, automatic
# block size: 1 on Mac, 1 or 4 on NVIDIA). Full reference: poros schema config"""
        source = "an HF Hub id or a local model directory"
        knobs = """\
# max_seq_length: 1024    # tokens per training example
# lora_rank: 16           # higher = more adapter capacity, more VRAM
# block_size: 4           # omit for auto (1 or 4); lower saves VRAM where 4 is default
# save_steps: 50          # write checkpoint-<step> dirs during training;
#                         # resume later with: poros train ... --resume-from latest
# path: fast              # CUDA: fastest, more VRAM (default efficient: less VRAM than
#                         # fast; sequential: one micro-batch at a time, slower, and
#                         # can peak lower; same result)
"""
    return f"""\
# Poros starter config -- the three fields below are all Poros needs.
{intro}

# Base model: {source}.
model_name_or_path: {q(model)}

# Training data: a local .jsonl/.json/.csv file, an HF dataset id,
# or "synthetic" (built-in smoke-test data -- runs with no data at all).
dataset: {q(dataset)}

# Where the trained adapter is written.
output_dir: {q(output)}

# Common knobs (uncomment to customize):
# max_steps: 100          # -1 = one full pass over the dataset
{knobs}"""


# The model a first run starts on, everywhere Poros names one: `poros init`, `poros machine`'s
# next step, the agents' guide (poros.cli.verbs.shared.START_WITH).
STARTER_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def _free_name(path: Path) -> Path:
    """``path`` with the first number after its name that no file has: train-2.yaml."""
    n = 2
    while (free := path.with_name(f"{path.stem}-{n}{path.suffix}")).exists():
        n += 1
    return free


@app.command()
def init(
    path: Path = typer.Argument(
        Path("train.yaml"),
        help="Where to write the starter config.",
    ),
    model: str = typer.Option(
        STARTER_MODEL, "--model", "-m",
        help="Base model: a Hub id or a local model folder. The default is the small model a "
        "first run starts on; for chats, take an Instruct model.",
    ),
    dataset: str = typer.Option(
        "./my_data.jsonl", "--dataset", "-d",
        help="Training data: a local .jsonl/.json/.csv file, or an HF dataset id.",
    ),
    output: str = typer.Option(
        "./my-adapter", "--output", "-o",
        help="Directory the trained adapter is written to.",
    ),
    force: bool = typer.Option(
        False, "--force", help="Replace an existing file with a new starter config: nothing "
        "in the old one is kept."
    ),
    json_output: bool = _JSON_OPTION,
) -> None:
    """Write a ready-to-run starter training config.

    The file contains the three fields Poros needs (model, dataset, output);
    everything else uses the validated defaults. Works without torch -- run
    it right after pip install, then: poros train train.yaml
    """
    from poros.cli.ui import components as uc
    from poros.cli.ui.live import columns
    from poros.cli.ui.term import out
    from poros.cli.ui.text import S
    from poros.cli.words.models import is_model_dir, looks_local

    if not looks_local(model) and not is_model_dir(model):  # a config names a model by its full id
        from poros.cli.context import Context
        from poros.cli.verbs.shared import one_model
        from poros.core.refusal import Refusal

        try:
            model = one_model(model, Context(), verb="init")
        except Refusal as r:
            contract.refused(r)
    if path.exists() and not force:
        # the safe next step first: --force would replace a config someone edited with the
        # starter's own model, data and output
        refuse("E_USAGE", "Already exists", f"{path} already exists, and init leaves it as it is",
               context=[f"--force replaces it with a new starter config: nothing in {path.name} "
                        "is kept"],
               fix=f"poros init {_free_name(path)}", note="writes a new starter config beside it")
    if path.is_symlink():  # a link is replaced, whatever it points at
        path.unlink()

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_starter_config_yaml(model, dataset, output))
    if contract.json_mode():
        from poros.cli.schemas import InitOutput

        contract.emit(InitOutput(path=str(path), model=model, dataset=dataset, output_dir=output))
        return

    w = min(columns(), uc.CAP)
    lines = [uc.event("Wrote", str(path)), uc.kv("model", model, lw=9, vw=0)]
    missing = False
    if dataset.strip().lower() != "synthetic":
        ds_path = Path(dataset)
        looks_local = dataset.startswith((".", "/", "~")) or ds_path.suffix in (
            ".jsonl", ".json", ".csv",
        )
        missing = looks_local and not ds_path.expanduser().exists()
    lines.append(uc.kv("dataset", dataset, lw=9, vw=0, style="tx",
                       tail="not there yet" if missing else None))
    lines.append(uc.kv("output", output, lw=9, vw=0))
    if missing:
        lines.append(uc.rail())
        lines.append(uc.rail(S("put your data at ", "dm"), S(dataset),
                             S(": one JSON object per line,", "dm")))
        lines.append(uc.rail(S('with "text", instruction/output, or chat "messages" fields', "dm")))
    lines.append([])
    lines += uc.continue_with(f"poros train {path}", w)
    out(lines)


_STORE_HELP = ("Where the frozen weights live (a MoE model's experts, a dense model's layers): "
               "'ram' (default), 'ssd:/path' (a .sss file on a local SSD, written on the first "
               "run and reused; it does not change what training computes), or a MoE expert "
               "store an installed plugin package provides: 'name' or 'name:/path'.")


def _resolve_resume_from(resume_from: str, output_dir: str) -> Path:
    """Resolve --resume-from conveniences to a concrete checkpoint directory.

    "latest" (or "auto") picks the newest checkpoint-<step> under output_dir.
    A run directory that contains checkpoint-<step> subdirs but no adapter
    weights of its own also resolves to its newest checkpoint. Fails fast
    (before any model download) when nothing resumable exists.
    """

    def _newest(root: Path) -> Optional[Path]:
        # Adopt any complete checkpoint stranded under checkpoint-N.tmp/.old
        # by a kill inside the save's promote window, then enumerate through
        # the one shared completeness contract (poros.core.checkpoints,
        # torch-free): the trainer-written sentinel, or for legacy dirs the
        # adapter weights AND rng_state.pt -- weights alone resume from
        # step 0 with fresh optimizer moments, silently discarding progress.
        ckpt_contract.recover_checkpoint_dirs(root)
        complete = dict(ckpt_contract.list_checkpoints(root))
        # newest by step across runs is no run's newest: never guess (a run and the unstamped
        # checkpoints it resumed from are one)
        if clash := ckpt_contract.mixed_runs_clash(root):
            refuse("E_CONFIG", "More than one run", clash,
                   context=["pass the checkpoint to continue: --resume-from "
                            f"{root}/checkpoint-<step>"])
        skipped: list[str] = []
        for d in root.glob("checkpoint-*"):
            step = ckpt_contract.checkpoint_step(d)
            if step is not None and step not in complete:
                skipped.append(d.name)
        for step in sorted(complete, reverse=True):
            if skipped:
                from poros.cli import views

                _ui()[0].print(views.note(
                    f"Resuming from {complete[step].name}",
                    f"skipped incomplete {', '.join(sorted(skipped))} (interrupted mid-save)"))
            return complete[step]
        return None

    if resume_from.strip().lower() in ("latest", "auto"):
        newest = _newest(Path(output_dir))
        if newest is None:
            refuse("E_NOT_FOUND", "No checkpoint",
                   f"--resume-from latest found no complete checkpoint in {output_dir}",
                   context=["a run writes one every save_steps updates (500 unless set) and "
                            "one when it finishes",
                            "pass a checkpoint directory explicitly if it lives elsewhere"])
        return newest

    path = Path(resume_from)
    if not path.exists():
        refuse("E_NOT_FOUND", "Not found", f"--resume-from directory {resume_from} does not exist")
    if not path.is_dir():
        refuse("E_NOT_FOUND", "Not a checkpoint",
               f"--resume-from {resume_from} is a file, not a checkpoint folder",
               context=["name a checkpoint-<N> folder, the run's folder, or latest"])
    if path.is_dir() and not (
        (path / "adapter_config.json").exists()
        or (path / "adapter_weights.pt").exists()
    ):
        newest = _newest(path)
        if newest is not None:
            return newest
    return path


@app.command()
def train(
    config: Path = typer.Argument(
        ...,
        help="Path to a YAML training config.",
        exists=True,
        readable=True,
    ),
    output_dir: Optional[str] = typer.Option(
        None, "--output-dir", "-o", help="Override output directory."
    ),
    steps: Optional[int] = typer.Option(
        None, "--steps", "-s", help="Override max_steps."
    ),
    resume_from: Optional[str] = typer.Option(
        None, "--resume-from", "-r",
        help="Resume from a checkpoint directory written by a prior run "
        "(restores adapter weights, optimizer, RNG state, and step counter). "
        "Pass 'latest' to auto-pick the newest checkpoint in output_dir.",
    ),
    trust_remote_code: bool = typer.Option(
        False, "--trust-remote-code",
        help="Allow the model repo to execute its own Python on load. OFF by "
        "default: only enable it for a base you trust that ships custom "
        "modeling code. Poros's validated architectures never need it.",
    ),
    block_size: Optional[int] = typer.Option(
        None, "--block-size", help="Override block_size (lower = less VRAM, slower steps)."
    ),
    seq_len: Optional[int] = typer.Option(
        None, "--seq-len", help="Override max_seq_length (tokens per example)."
    ),
    path_name: Optional[str] = typer.Option(
        None, "--path", help="Override how a CUDA run trains a step: efficient, fast, or "
        "sequential."
    ),
    overwrite: bool = typer.Option(
        False, "--overwrite",
        help="Train into an output_dir that holds a trained adapter: this run overwrites it.",
    ),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="The same as --overwrite: its name before."
    ),
    force: bool = typer.Option(
        False, "--force", help="Train even if the check before the download refuses it, or "
        "the download is larger than the free disk."
    ),
    store: Optional[str] = typer.Option(
        None, "--store", help=_STORE_HELP,
    ),
    sss_ram: Optional[str] = typer.Option(
        None, "--sss-ram", help="Cap on the pinned SSD read ring, e.g. 4G (default 4G).",
    ),
    detach: bool = typer.Option(
        False, "--detach", "-d",
        help="Run as a background job and print its id; see `poros jobs`.",
    ),
    stop_file: Optional[Path] = typer.Option(None, "--stop-file", hidden=True),
    allow_unvalidated: bool = typer.Option(False, "--allow-unvalidated", hidden=True),
    unvalidated: bool = typer.Option(
        False, "--unvalidated",
        help="Train a model whose family Poros has not validated: this run only, with no parity "
             "guarantee, and every result about it says so.",
    ),
    json_output: bool = _JSON_OPTION,
) -> None:
    """Train from a YAML config file.

    Reads the config, checks it, and trains. Requires torch.

    New here? Run 'poros init' to write a ready-to-run starter config,
    or 'poros schema config' to see every field.
    """
    from poros.core.config import PorosConfig

    # Validate the config BEFORE the torch gate: a YAML mistake should be
    # reported as such even on a box without torch (a light install).
    raw = _load_yaml_config(config)
    _no_grants(raw, config, flagged=trust_remote_code)
    if output_dir is not None:
        raw["output_dir"] = output_dir
    if steps is not None:
        raw["max_steps"] = steps
    _apply_store_flags(raw, store, sss_ram)
    if block_size is not None:
        raw["block_size"] = block_size
    if seq_len is not None:
        raw["max_seq_length"] = seq_len
    if path_name is not None:
        raw["path"] = path_name
    # allow_unvalidated: accepted, and nothing to do here. Every Apple silicon Mac trains on rows
    # derived for it (poros.metal.table), so no Mac needs an override any more.

    try:
        cfg = PorosConfig(**raw)
    except Exception as exc:
        _friendly_error(exc)
        return  # unreachable, _friendly_error raises Exit

    from poros.cli import train_cmd

    if detach and resume_from is not None:
        refuse("E_USAGE", "Can't run that",
               "--detach starts a new job; poros jobs resume <id> continues one.")
    from poros.preflight.disk import output_over_start

    # output_dir on the adapter it starts from (init_adapter): before the overwrite is asked
    if (over := output_over_start(cfg.output_dir, cfg.init_adapter, resume_from=resume_from)):
        contract.refused(over)
    if (not detach and resume_from is None and ckpt_contract.has_weights(Path(cfg.output_dir))
            # a folder that also holds a run's checkpoints is refused whatever is agreed to
            # (the flow's fresh-run check says so): nobody is asked a yes that changes nothing
            and command.fresh_run_refusal(None, cfg) is None):
        _ask_to_overwrite(cfg.output_dir, overwrite or yes)
    # the flow asks at its device step, after the output folder and the data: the GPU first,
    # then torch (poros.preflight.command.device_refusal); on a Mac torch alone (train_cmd)
    if resume_from is not None:
        resume_from = str(_resolve_resume_from(resume_from, cfg.output_dir))

    def submit() -> None:
        # The fit check runs in the job, against the GPU's free memory when
        # its turn comes: now, another job may be holding it.
        from poros.cli.commands.jobs import _jobs

        jobs = _jobs()
        if trust_remote_code:  # the job's runner reads its config, not this flag
            raw["trust_remote_code"] = True
        if cfg.store_path:  # a Mac's, as the store rule settled it
            raw["store_path"] = cfg.store_path
        if "template_date" in raw:  # an unquoted one is YAML's own date, which JSON cannot hold
            raw["template_date"] = cfg.template_date
        family = (preflight_arch.resolve_model_type(cfg.model_name_or_path)[0] if unvalidated
                  else None)
        job = jobs.submit(raw, model=cfg.model_name_or_path, gpu=jobs.gpu_uuid(), force=force,
                          unvalidated=family)
        if contract.json_mode():
            contract.emit(job)
            return
        from poros.cli import views

        t, _, w = _ui()
        t.print(views.job_submitted(job.job_id, job.state, job.output_dir, w))

    from poros.core.arch_registry import one_command

    with one_command():  # what --unvalidated asserts ends with this run
        train_cmd.run(cfg, config_path=str(config), resume_from=resume_from,
                      trust_remote_code=trust_remote_code,
                      friendly_error=_friendly_error,
                      plan_gate=lambda c, mt, **kw: _plan_gate(c, mt, force, **kw),
                      submit=submit if detach else None,
                      should_stop=stop_file.exists if stop_file is not None else None,
                      job_id=stop_file.parent.name if stop_file is not None else None,
                      unvalidated=unvalidated, force=force)


def _ask_to_overwrite(output_dir: str, agreed: bool, said: str = "",
                      verb: str = "train") -> None:
    """A second run into a folder that holds a trained adapter, asked as `poros train <model>
    --output` asks it: a person at a terminal picks, and anyone else gets the question as data
    (``poros.needs_input.v1``, id ``overwrite``) whose one choice is this command with
    ``--overwrite``. ``--yes`` says the same, as it did before the two forms shared a flag.
    ``said`` and ``verb``: another command's question of its own folder (`poros export DIR`)."""
    import shlex

    from rich.markup import escape

    from poros.cli import questions

    if agreed:
        return
    said = said or f"{output_dir} already holds a trained adapter; this run overwrites it."
    if questions.interactive():
        contract.confirm(escape(said), False, flag="--overwrite")
        return
    argv = [a for a in (contract._argv or [verb, "<config.yaml>" if verb == "train" else "DIR"])
            if a != "--json"]
    again = shlex.join(["poros", *argv, "--overwrite",
                        *(["--json"] if contract.json_mode() else [])])
    questions.needs_input(verb, [questions.confirmation(
        "overwrite", said, "--overwrite", "Overwrite it", command=again)])


def _apply_store_flags(raw: dict, store: Optional[str], sss_ram: Optional[str]) -> None:
    """Fold --store / --sss-ram into a raw config dict (validated by PorosConfig)."""
    from poros.core.config import parse_store

    if store is not None:
        try:
            kind, path = parse_store(store)
        except ValueError as exc:
            refuse("E_USAGE", "Can't run that", str(exc))
        raw["store"] = kind
        if path is not None:
            raw["store_path"] = path
    if sss_ram is not None:
        raw["sss_ram"] = sss_ram


def _as_it_runs(cfg: "PorosConfig") -> "PorosConfig":
    """``cfg`` as the plan should read it: a recipe whose rows fit one micro-batch
    (``per_device_batch_size``) runs every step as that one micro-batch."""
    return _as_it_runs_for(cfg)(cfg)


def _as_it_runs_for(cfg: "PorosConfig") -> Callable[["PorosConfig"], "PorosConfig"]:
    """_as_it_runs for every plan of one check, its data read once: the loop poros train told
    (PorosConfig.tell_loop; else poros.recipes.choose, once) and the data's rows, decided here,
    never again a placement trial."""
    from poros import recipes

    loop = getattr(cfg, "_loop", None)
    if loop is None:
        try:
            loop = recipes.choose(cfg).name
        except ValueError:  # the run refuses it with its own words
            return lambda c: c
    rows = _train_rows(cfg) if loop != "classic" else None
    if rows is not None and rows <= cfg.per_device_batch_size:
        return lambda c: c.model_copy(update={"gradient_accumulation_steps": 1})
    return lambda c: c


LENGTH_NOTE = "planned at max_seq_length"  # a plan's note of a length its config did not set


def _at_data_length(cfg: "PorosConfig",
                    tokens_from: Optional[str] = None) -> tuple["PorosConfig", str]:
    """``cfg`` at the length its CUDA run reaches, and where that length is from, in words. A
    config that sets max_seq_length trains at it. One that sets none cuts no row before the
    default, and each batch is padded to its own longest row: its run reaches its data's longest
    row, read as train reads a data file (about 4 characters a token, each non-ASCII
    character a token, as a power of two from 256). Data that is not a file here (a Hub
    dataset, synthetic) plans at the default. The copy carries whether its data proves that
    length reached (_proven: a row its builder keeps, tokenized, fills it; characters never
    prove it). The rule `poros train <config>`'s fit check reads. ``tokens_from``: the folder
    whose tokenizer files prove it (at the load: the snapshot the loader fetched), else the
    model's own on this machine."""
    seq = cfg.max_seq_length
    scan = _scanned(str(cfg.dataset), _stamp(cfg.dataset)) if cfg.dataset else None
    cfg._longest_rows = scan.longest_rows if scan is not None else None
    if "max_seq_length" in cfg.model_fields_set:
        at, said = cfg.model_copy(), "max_seq_length in the config"
    elif scan is None or not scan.chars:
        at, said = cfg.model_copy(), (
            "the default: the config sets no max_seq_length, and its data's rows are not read "
            "here. Set max_seq_length to plan the length you train at")
    else:
        whole = min(seq, scan.whole_len)
        said = (f"your data: the longest of {scan.rows:,} rows is about "
                f"{scan.longest_tokens:,} tokens (an estimate from its characters; the "
                "tokenizer counts them in the run), and the config sets no max_seq_length, so no "
                f"row is cut before {seq:,}")
        if scan.seq_len < whole:
            said += (f". 95% of the rows are no longer than {scan.seq_len:,} tokens: "
                     f"max_seq_length: {scan.seq_len} trains and plans at that")
        # a copy that still reads as unset: the run's own length is the config's
        at = cfg.model_copy(update={"max_seq_length": whole})
        at.model_fields_set.discard("max_seq_length")
    # reached only where a row its builder keeps is proven to fill the planned length
    at._reached_length = (at.max_seq_length if _proven(at, at.max_seq_length, tokens_from)
                          else None)
    return at, said


def _proven(cfg: "PorosConfig", length: int, tokens_from: Optional[str] = None) -> Optional[bool]:
    """_proof's answer alone."""
    return _proof(cfg, length, tokens_from)[0]


def _proof(cfg: "PorosConfig", length: int,
           tokens_from: Optional[str] = None) -> tuple[Optional[bool], Optional[str]]:
    """Whether ``cfg``'s data proves ``length`` reached (train_data.proven_length, with the
    model's tokenizer from this machine and the loop poros train resolved); None where it cannot
    say: no data file here, no tokenizer on this machine yet, or a recipe run that holds rows of
    its data out (which rows, the run's own split decides once its data is built: a witness must
    be a row it trains on; _redecide reads that split at the load). The classic loop holds none
    of its training rows out (an eval file is its own file)."""
    if not cfg.dataset or not Path(str(cfg.dataset)).expanduser().exists():
        return None, None
    if _holds_out(cfg):
        return None, None
    model, revision = ((tokens_from, None) if tokens_from is not None
                       else (str(cfg.model_name_or_path), cfg.model_revision))
    # the proof, with the digest of the tokenizer bytes it is made from: cached by that digest,
    # so other bytes under the same name are proven again
    files = _tokenizer_files(model, revision)
    said = _proven_for(str(cfg.dataset), _stamp(cfg.dataset), model, revision, files, length,
                       getattr(cfg, "_loop", None), getattr(cfg, "train_on", "answers"))
    return said, files


@functools.lru_cache(maxsize=16)
def _proven_for(dataset: str, stamp: tuple, model: str, revision: Optional[str],
                files: Optional[str], length: int, loop: Optional[str],
                train_on: str) -> Optional[bool]:
    """A proof keyed by the digest of the tokenizer bytes (``files``) it is made from."""
    from poros.cli.verbs import train_data

    tokenizer = _tokenizer_for(model, revision, files)
    if tokenizer is None or getattr(tokenizer, "poros_files", files) != files:
        return None  # none here, or the bytes staged are not the ones named: no proof
    return train_data.proven_length(dataset, Path.cwd(), tokenizer, length, loop, train_on)


def _tokenizer_for(model: str, revision: Optional[str], files: Optional[str]):
    """_tokenizer_here's, kept by the digest of its bytes (``files``) as well as its name; with
    no bytes named (none here), read again each time, never kept."""
    if files is None:
        return _tokenizer_here(model, revision)
    return _tokenizer_kept(model, revision, files)


@functools.lru_cache(maxsize=2)
def _tokenizer_kept(model: str, revision: Optional[str], files: str):
    return _tokenizer_here(model, revision)


def _tokenizer_here(model: str, revision: Optional[str]):
    """The model's tokenizer from this machine's files, or None: none there, or no transformers
    to read it with (a torch-free install proves no length: it plans at the cap)."""
    from poros.core.tokenizer import local_tokenizer

    try:
        return local_tokenizer(model, revision)
    except ImportError:
        return None


def _stamp(dataset: Optional[str]) -> tuple:
    """What changes when a data file does (where it is read from, its size and time), so a scan
    is read once a file: for a folder, each file training reads from it (folder_files), so an
    edit inside it is a new stamp."""
    path = Path(str(dataset)).expanduser()
    if path.is_dir():
        from poros.cli.verbs.train_data import _in_folder

        files = _in_folder(path)
    else:
        files = [path]
    stamps = []
    for f in files:
        try:
            st = f.stat()
        except OSError:
            continue
        stamps.append((str(f), st.st_size, st.st_mtime_ns))
    return (str(Path.cwd()), *stamps)


@functools.lru_cache(maxsize=4)
def _scanned(dataset: str, stamp: tuple):
    from poros.cli.verbs import train_data

    return train_data.scan(dataset, Path.cwd())


def _tell_fit(cfg: "PorosConfig", fit: Any, force: bool, notes: bool = True) -> None:
    """The gate's check said: its decisions in words, its warnings, and its refusals (each
    passed with --force, said so). The gate before the download and the run's own load alike
    (_coverage_at_the_load)."""
    from poros.cli import views

    p = fit.p
    from poros.cli.sheets.fit import mac_memory_note, plain, unfit_refusal
    from poros.preflight.fit import block_words

    # the decisions in words: the planner's figures stay inside the check
    if fit.path is not None:  # the path a CUDA run would take is short of host RAM or VRAM
        _ui()[0].print(views.note(f"path: {fit.path[0]}", plain(fit.path[1])))
    if fit.offload:  # the plan decided it as the run does: the run takes it
        restored = fit.offload in (getattr(fit, "floor", None) or "")  # the release's place
        _ui()[0].print(views.note("tables: host RAM", plain(fit.offload) if restored
                                  else "to leave GPU memory for training"))
    if getattr(fit, "inputs", None):  # the sequential loop's saved inputs, as the run takes them
        _ui()[0].print(views.note("saved inputs: host RAM", plain(fit.inputs)))
    if getattr(fit, "block", None):  # a block_size left unset, lowered as the last step
        _ui()[0].print(views.note(f"block_size: {cfg.block_size}", plain(fit.block)))
    if getattr(fit, "cap", None):  # the one warning of a run planned at a cap
        _ui()[0].print(views.note("at a cap", plain(fit.cap)))
    if getattr(fit, "host_warning", None) and not force:  # an estimate past the host RAM free
        _ui()[0].print(views.note("may run out of host RAM", plain(fit.host_warning)))
    if getattr(fit, "note", None):  # quiet: a calibrated figure at a placement no run measured
        _ui()[0].print(views.note("estimate", plain(fit.note)))
    from poros.core.compute import LINEAR_ATTENTION_HINTS
    from poros.plan.make import gpu_unmeasured, unmeasured_head

    if notes and (said := gpu_unmeasured(p)) and not fit.warning and not force:
        _ui()[0].print(views.note(unmeasured_head(said), said))
    for said in (getattr(p, "warnings", None) or ()) if notes else ():  # the plan's
        # linear-attention note (once: the gate's, not again at the load's re-check)
        if said in LINEAR_ATTENTION_HINTS:
            _ui()[0].print(views.note("linear attention", said))
    if fit.warning:
        from poros.preflight.mac import SHORT

        said = mac_memory_note(p, cfg) if p.gpu is not None and p.gpu.unified else (
            "it may not fit the GPU at these settings, and could stop at its first step"
            + ("; " + block_words(cfg, fit.advice) if fit.advice else ""))
        if said:
            _ui()[0].print(views.note(SHORT if p.gpu and p.gpu.unified else "may not fit", said))
    unfit = unfit_refusal(fit)  # the trainer's refusal, in words without the planner's figures
    kept = getattr(cfg, "_kernel_path", None)  # a kernel run's resume on its recorded path
    if unfit is not None and kept is not None and cfg.path == kept:
        from poros.core.compute import LINEAR_ATTENTION_PATH_ADOPTED_FIX

        # its two ways on: another path is refused by the kernel's rule, so not "path: ..."
        unfit.fix = f"{LINEAR_ATTENTION_PATH_ADOPTED_FIX.format(path=kept)}. {unfit.fix}"
    if unfit is not None:
        if not force:
            contract.refused(unfit)
        _ui()[0].print(views.note("--force", unfit.reason))  # the reason names the model
    err = fit.host
    if err is not None:
        if not force:
            contract.refused(unfit_refusal(fit, host=True))
        _ui()[0].print(views.note("--force", "not enough host RAM for this run"))


def _plan_gate(cfg: "PorosConfig", model_type: Optional[str], force: bool,
               attention: Optional[str] = None) -> None:
    """Refuse (exit 3) a run that cannot fit the GPU or host RAM, before the download.
    ``attention``: a looped decoder's decided attention, which the plan judges."""

    from poros.cli import views  # noqa: F401
    from poros.plan.configs import read_model_config
    from poros.preflight.fit import check, planner_here

    # the decisions PorosTrainer takes too (poros.preflight.fit.check)
    here = planner_here(model_type, read_model_config(cfg.model_name_or_path,
                                                      cfg.model_revision), attention=attention)
    # planned at the length the run reaches (_at_data_length); a Mac's
    # table sets its own
    mac = sys.platform == "darwin"
    asked = cfg.model_copy(deep=True)  # as given: what a decision after the download starts from
    if mac:
        fit = check(cfg, here, as_runs=_as_it_runs_for(cfg))
    else:  # one config, at the one length planned, through the check and the plan alike
        at, _ = _at_data_length(cfg)
        fit = check(at, here, as_runs=_as_it_runs_for(at))
        if fit.vram is not None and at.path == "fast" and cfg._kernel_path == "fast":
            # a kernel run's resume on its recorded fast path, past this GPU's memory: efficient,
            # the same side of the kernel's rule (the same results), once, before refusing; from
            # the config as given, never with fast's own fallbacks
            won = _kernel_fast_to_efficient(asked, here)
            if won is not None:
                at, fit = won
                cfg._kernel_path = "efficient"
                asked.path, asked.path_reason = at.path, at.path_reason  # the load starts here
        decided_back(cfg, at)  # the one check that stands
    _tell_fit(cfg, fit, force)
    if mac:
        return None
    # where the gate could not prove the length (no tokenizer yet; a recipe's held-out rows), the
    # run decides again at its own load, after every refusal (the disk's, a finished resume's)
    # proven only by a witness: a bounded scan that found none (False) leaves the load's own
    # evidence (its built rows) to prove it
    # (a classic run's scan with the tokenizer here answers: no row fills it; a recipe's rows are
    # proven again from what its load builds, the run's own split)
    # the proof and the digest of the tokenizer bytes it was made with, from one call: it holds
    # at the load only for the same bytes
    said, proof_files = _proof(asked, _at_data_length(asked)[0].max_seq_length)
    proven = said is True or (said is False and getattr(asked, "_loop", None) == "classic")

    def at_the_load(built=None, resume_from=None) -> bool:
        # THE RULE: at the load, every decision that can grant, keep or retry a measured
        # placement reads the files the loader fetched for this attempt (_the_loads_files: its
        # config.json, shape and family; its tokenizer files, the length proof), never what the
        # gate read from the cache. Where no such file is known, no measured run covers the run.
        granted = cfg._measured_placement  # what the gate's check granted on coverage
        # fetched for every dense streamed load: the trainer's own check before the weights
        # (preflight.start.on_cuda) reads that snapshot too (streamed_load.held)
        files = _the_loads_files(asked, here, model_type, needed=True)
        loads = files.plan
        # the gate's proof stands only where it was made with the loader's tokenizer files
        stands = proven and (files.snapshot is None or files.tokenizer == proof_files
                             == _tokenizer_files(str(asked.model_name_or_path),
                                                 asked.model_revision))  # the cache's, unchanged
        # the length as the load proves it (that proof, or the load's own evidence: its built
        # rows split as the run splits them, a resume's split, the fetched tokenizer)
        at = (_at_data_length(asked)[0] if stands
              else _reached_at_the_load(asked, loads, built, resume_from, files.snapshot))
        evidence = at.model_copy(deep=True)
        # the re-decision's input is the live config too (every setting as the run resolved it
        # since the gate), its placement undecided and its rows the load's evidence
        changed = False if stands else _redecide(cfg, asked, loads, at=_undecided(cfg, at))
        if files.snapshot is not None:
            # the reached length every later check reads (the trainer's own, on_cuda's) is the
            # one the load's files proved, never one they did not
            cfg._reached_length = evidence._reached_length  # as decided_back carries it
        # a placement the gate granted, or this re-decision did, is checked against the
        # compute this process loads
        dropped = _coverage_at_the_load(cfg, evidence, loads,
                                        granted=granted or cfg._measured_placement)
        if dropped is not None:  # said as the gate says its check, before the weights
            fit, why = dropped
            from poros.cli import views
            from poros.cli.sheets.fit import plain

            _ui()[0].print(views.note("placement", plain(COVERAGE_DROPPED.format(why=why))))
            _tell_fit(cfg, fit, force, notes=False)
        return changed or dropped is not None

    return at_the_load


def _kernel_fast_to_efficient(asked: "PorosConfig", here) -> Optional[tuple]:
    """A kernel run's resume that took its recorded path fast (poros.preflight.resume.
    adopt_kernel_path) and that the check refuses for GPU memory: the check again on path
    efficient, which the kernel's rule lets a fast run resume on, from ``asked`` (the config as
    given to the check, none of fast's own fallbacks in it). (its config at the planned length,
    its check) where neither GPU memory nor host RAM is refused, said; else None (fast's
    refusal stands). Nothing is set on ``asked``: the caller decides back the check that won."""
    from poros.core.compute import LINEAR_ATTENTION_PATH_ADOPTED_EFFICIENT
    from poros.preflight.fit import check

    trial = asked.model_copy(deep=True)
    trial.path, trial.path_reason = "efficient", LINEAR_ATTENTION_PATH_ADOPTED_EFFICIENT
    at, _ = _at_data_length(trial)
    again = check(at, here, as_runs=_as_it_runs_for(at))
    if again.vram is not None or again.host is not None:
        return None
    from poros.cli import views

    _ui()[0].print(views.note("path: efficient", LINEAR_ATTENTION_PATH_ADOPTED_EFFICIENT))
    return at, again


#: The settings the check places, and their reasons: all decided_back takes from the check's
#: copy (every other setting stays the live config's own: a grant like trust_remote_code given
#: after the gate, a preset, the length as you left it).
PLACEMENT_FIELDS = ("path", "path_reason", "offload_embeddings_and_head", "offload_reason",
                    "offload_suffix_inputs_to_cpu", "inputs_reason", "block_size",
                    "block_size_reason")


def decided_back(cfg: "PorosConfig", at: "PorosConfig") -> None:
    """``cfg`` takes what the check decided on ``at`` (its copy at the planned length): the
    placement settings and their reasons (PLACEMENT_FIELDS), each set where the check set it;
    nothing else."""
    for name in PLACEMENT_FIELDS:
        if getattr(cfg, name) != getattr(at, name):
            setattr(cfg, name, getattr(at, name))
    if at.block_size_reason and not cfg.block_size_reason:  # a block the check chose, and why
        cfg.block_size_reason = at.block_size_reason
    placed = set(PLACEMENT_FIELDS)
    cfg.__pydantic_fields_set__ = ((set(cfg.model_fields_set) - placed)
                                   | (set(at.model_fields_set) & placed))
    cfg._path_decided = at._path_decided
    cfg._reached_length = at._reached_length  # reached at its own length only where it is equal
    cfg._measured_placement = at._measured_placement  # what the check granted on coverage


#: The placement decided again after the
#: download, once the model's tokenizer was on this machine and proved the rows reach the length.
REDECIDED = ("after downloading the model, its tokenizer confirmed that dataset rows reach "
             "max_seq_length, so placement was recomputed for that length")


def _holds_out(cfg: "PorosConfig") -> bool:
    """Whether a recipe run of ``cfg`` keeps rows of its own data out to score (eval_split,
    eval_rows; none under 40 rows, none with an eval file): poros.data.held_rows, as
    poros.cli.train_recipe splits it, counted once a data file and setting (_held_for)."""
    loop = getattr(cfg, "_loop", None)
    if loop in (None, "classic") or cfg.eval_dataset or not cfg.dataset:
        return False
    return _held_for(str(cfg.dataset), _stamp(cfg.dataset), float(cfg.eval_split or 0),
                     int(cfg.eval_rows or 0)) > 0


@functools.lru_cache(maxsize=8)
def _held_for(dataset: str, stamp: tuple, share: float, count: int) -> int:
    """poros.data.held_rows of the file's rows (_rows_in: counted once a file)."""
    from poros.data import held_count

    rows = _rows_in(dataset, stamp)
    return held_count(rows, share, count) if rows is not None else 0


@functools.lru_cache(maxsize=8)
def _rows_in(dataset: str, stamp: tuple) -> Optional[int]:
    """The rows of a local data file, parsed once a file and stamp (_stamp): what
    poros.data.train_rows and held_rows each count (None: not a file, or unreadable)."""
    from poros.data import _rows

    path = Path(dataset).expanduser()
    if not path.is_file():
        return None
    try:
        return sum(1 for _ in _rows(path))
    except (OSError, ValueError):
        return None


def _train_rows(cfg: "PorosConfig") -> Optional[int]:
    """poros.data.train_rows from one count of the file (_rows_in) and the same held-out rule:
    the rows a recipe trains on, at most; None where the data is not a local file."""
    if not cfg.dataset:
        return None
    rows = _rows_in(str(cfg.dataset), _stamp(cfg.dataset))
    if rows is None:
        return None
    held = 0 if cfg.eval_dataset else _held_for(str(cfg.dataset), _stamp(cfg.dataset),
                                                float(cfg.eval_split or 0),
                                                int(cfg.eval_rows or 0))
    return rows - held


def _reached_at_the_load(asked: "PorosConfig", here, built=None,
                         resume_from: Optional[str] = None,
                         snapshot: Optional[str] = None) -> "PorosConfig":
    """``asked`` at its planned length, its rows reaching it as the load's own evidence proves
    (_redecide's): a recipe's rows as the load built them (``built``), split as the run splits
    them (a resume's split: ``resume_from``); a classic run's data proven with the tokenizer
    files of the snapshot the loader fetched (``snapshot``, _the_loads_files)."""
    at, _ = _at_data_length(asked)
    # reached only where this load's own evidence proves it (its built rows, or the tokenizer
    # files of the snapshot it fetched): never on a proof from the cache's files
    at._reached_length = None
    length = at.max_seq_length
    if built is not None:  # a recipe's: the rows it trains on, as the load built them
        from poros.cli.train_recipe import training_split

        tok, data, held = built
        data, _ = training_split(asked, data, held, resume_from)  # as the run splits it
        items = data.items
        fills = any(max(len(d.tokens) for d in (x if isinstance(x, tuple) else (x,))) >= length
                    for x in items)
        at._reached_length = length if fills else None
    elif (getattr(asked, "_loop", None) == "classic" and here(at).entry == "dense"
          and snapshot is not None):  # proven with the tokenizer files the loader fetched
        at, _ = _at_data_length(asked, tokens_from=snapshot)
    return at


def _redecide(cfg: "PorosConfig", asked: "PorosConfig", here, built=None,
              resume_from: Optional[str] = None, at: Optional["PorosConfig"] = None,
              snapshot: Optional[str] = None) -> bool:
    """At the start of the run's own load, after every refusal and a finished resume's return,
    where the gate planned a cap for want of evidence: the evidence the load brings, then, where
    the rows prove the length, the check again on the config as given, its decisions taking the
    place of the cap's, each reason ending with REDECIDED. True where it took them.

    The evidence: a recipe run's data as the load builds it (``built``: the tokenizer, its data,
    its held-out file), split as the run splits it, a row it trains on filling the length; a
    classic run's tokenizer from the files the loader fetches (its one request: the streamed
    loader's snapshot, kept for the load), the data proven with it."""
    from poros.plan.make import rows_reach
    from poros.preflight.fit import check

    if at is None:
        at = _reached_at_the_load(asked, here, built, resume_from, snapshot)
    if not rows_reach(at):
        return False
    check(at, here, as_runs=_as_it_runs_for(at))  # placement only: the gate's verdict stands
    for field in ("path_reason", "offload_reason", "inputs_reason", "block_size_reason"):
        if getattr(at, field, None):
            setattr(at, field, f"{getattr(at, field)}; {REDECIDED}")
    decided_back(cfg, at)
    return True


#: A setting the run resolved after the gate is
#: no longer the measured runs'.
COVERAGE_FIELDS = "a setting resolved after the pre-run check differs from the measured runs"
#: The snapshot the load fetched is not the
#: model's shape the check read (a newer one than the cache's), and no measured run has its shape.
COVERAGE_SHAPE = "the model files being loaded have a shape that differs from the measured runs"
#: The tokenizer the load fetched no longer
#: proves the rows reach the length the gate's proof (an older tokenizer's) said they reach.
COVERAGE_WITNESS = ("the fetched tokenizer no longer confirms that dataset rows reach the planned "
                    "length")
#: A measured placement the gate granted,
#: dropped at the run's own load because the compute is not the measured runs'.
COVERAGE_DROPPED = ("before loading weights, {why}, so no measured run covers this compute; "
                    "placement was recomputed using the default placement and estimate where they "
                    "are more conservative")


def _coverage_at_the_load(cfg: "PorosConfig", at: "PorosConfig", here,
                          granted: Optional[tuple] = None) -> Optional[tuple]:
    """At the start of the run's own load, before its weights: where the gate's check granted a
    measured placement on PEFT's probed import (poros.core.compute.peft_probe), the compute the
    load is about to take, in this process: the loader's own choice of adapters
    (poros.train.model._resolve_adapter_backend), the fused kernels on this device
    (poros.core.fused.available), the fused linears' own condition (bitsandbytes' NF4 linear
    under PEFT's LoRA: fused._static_ok's imports) and this card's capability at the LoRA rank
    (poros.core.card.fused_rank_reason, which fused.install keeps to). For the measured runs'
    settings (every linear layer under LoRA over NF4) fused.install then routes every targeted
    linear, so it is never zero where these hold. Any of them not so: no coverage, the probe's
    answer becomes that, and the check is taken again on ``at`` (the length as the load proved
    it), its placement and figure the release's where it was leaner, decided back into the
    config. (that check's Fit, why) where it did; else None.

    ``here`` plans on the model's files as the load reads them (_the_loads_files); ``granted``
    is the placement the gate or the load's re-decision granted (one the re-decision has taken
    back since is still checked, so its withdrawal is said)."""
    from poros.core import compute
    from poros.plan.make import rows_reach
    from poros.preflight.fit import _measured_shape, coverage_config, measured_placements

    if granted is None:
        granted = getattr(cfg, "_measured_placement", None)
    if granted is None or not compute._trains_here():
        return None  # no measured placement granted: nothing rests on coverage
    mc = getattr(here, "model_config", None)
    shape = coverage_config(here)  # the loader's config.json, or None where it is not known
    if not rows_reach(at):
        # the loader's tokenizer does not prove the length the gate's proof said: no witness
        why = COVERAGE_WITNESS
    elif not _measured_shape(shape):
        # the snapshot the load takes is not the measured shape (a newer one than the cache the
        # gate read, or none read): the coverage granted on the older read is gone
        why = COVERAGE_SHAPE
    else:
        at_length = _at_the_length(cfg, at)  # the live config at the length the load planned
        runs = _as_it_runs_for(at_length)(at_length)
        p = here(runs)
        took = (p.path, cfg.block_size or 4, bool(cfg.offload_embeddings_and_head),
                bool(cfg.offload_suffix_inputs_to_cpu))
        if took not in measured_placements(runs, p, shape):
            # a field the run resolved after the gate (the allocator a driver refused) is no
            # longer the measured runs': the coverage granted is gone
            why = COVERAGE_FIELDS
        else:
            why = _not_the_measured_compute(cfg, mc)
            if why is None:
                return None  # the measured runs' compute: the placement stands
            compute._PEFT_IMPORTS, compute.PEFT_PROBE_REASON = False, why
    from poros.preflight.fit import check

    again = _undecided(cfg, at)  # the live settings, as the run resolved them
    fit = check(again, here, as_runs=_as_it_runs_for(again))
    decided_back(cfg, again)
    return fit, why


def _undecided(cfg: "PorosConfig", at: "PorosConfig") -> "PorosConfig":
    """The check's input at the run's own load: ``cfg`` as the run holds it now (every setting it
    resolved after the gate: the allocator a driver refused, a grant), its placement undecided
    again as ``at`` asked it (PLACEMENT_FIELDS, their reasons and set-ness, _path_decided), no
    measured placement granted, its rows reaching the length as ``at``'s do."""
    again = _at_the_length(cfg, at)
    for name in PLACEMENT_FIELDS:
        setattr(again, name, getattr(at, name))
    placed = set(PLACEMENT_FIELDS)
    again.__pydantic_fields_set__ = ((set(again.model_fields_set) - placed)
                                     | (set(at.model_fields_set) & placed))
    again._path_decided = at._path_decided
    again._measured_placement = None
    return again


def _at_the_length(cfg: "PorosConfig", at: "PorosConfig") -> "PorosConfig":
    """A copy of ``cfg`` (the live config) at the length ``at`` planned: its max_seq_length and
    whether the config set one (_at_data_length plans an unset limit at the data's longest row,
    a copy still reading as unset), with ``at``'s reached length. The live config's own limit
    is never touched."""
    copy = cfg.model_copy(deep=True)
    copy.max_seq_length = at.max_seq_length
    if "max_seq_length" in at.model_fields_set:
        copy.model_fields_set.add("max_seq_length")
    else:
        copy.model_fields_set.discard("max_seq_length")
    copy._reached_length = at._reached_length
    return copy


def _not_the_measured_compute(cfg: "PorosConfig",
                              model_config: Optional[dict] = None) -> Optional[str]:
    """Why the compute this process will load is not the fused PEFT compute over NF4 the
    measured runs took, or None: the functions the installer itself calls (the loader's adapter
    choice, fused.available, bitsandbytes' Linear4bit and PEFT's LoraLayer that fused._static_ok
    imports, and fused.fit.reason, the kernels launched at the padded rank, the compute dtype
    and the rotary head size, as fused._keep_unfit_ranks calls it), never a parallel table."""
    try:
        from poros.train.model import _resolve_adapter_backend

        adapters = _resolve_adapter_backend(cfg.adapter_backend)
    except Exception as exc:  # noqa: BLE001 -- the load meets it itself, as it did
        adapters = f"no adapters ({type(exc).__name__})"
    if adapters != "peft":
        return f"the loader takes {adapters} adapters"
    try:
        import torch

        from poros.core import fused

        if not torch.cuda.is_available():
            return "no CUDA device"
        why = fused.available(torch.device("cuda"))
        if why is not None:
            return why
        from bitsandbytes.nn import Linear4bit  # noqa: F401  -- fused._static_ok's NF4 linear
        from peft.tuners.lora import LoraLayer  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        return f"the fused linears cannot be built here: {type(exc).__name__}"
    try:  # the installer's own fit check, cached per device, as _keep_unfit_ranks calls it
        from poros.core.fused import fit, pad
        from poros.plan.receipts import rope_head_dim

        dtype = getattr(torch, str(cfg.torch_dtype))
        return fit.reason(pad(int(cfg.lora_rank)), dtype,
                          rope_head_dim(model_config, (model_config or {}).get("model_type")))
    except Exception as exc:  # noqa: BLE001
        return f"the fused kernels could not be launched here: {type(exc).__name__}"


@dataclasses.dataclass
class _LoadFiles:
    """The files one load attempt reads, as poros train's decisions at the load see them."""

    snapshot: Optional[str]  # the folder the loader reads (None: not known here)
    plan: Any  # the planner on its config.json, its family from that file
    tokenizer: Optional[str]  # its tokenizer files' digest (core.tokenizer.tokenizer_files)


def _the_loads_files(asked: "PorosConfig", here, model_type: Optional[str], *,
                     needed: bool) -> _LoadFiles:
    """The files this load attempt reads, where a decision at the load can grant, keep or retry
    a measured placement (``needed``) and the load is a dense one this process trains: the
    snapshot the loader fetches (_loaders_snapshot: a local folder, or the streamed loader's own
    fetch, kept for this attempt's load), the planner on its config.json, the family it names
    (registry_type, as the trainer routes it), and its tokenizer files. Otherwise no file of the
    load is known, and the gate's planner plans with no measured run covering it."""
    from poros.core import compute  # noqa: I001

    from poros.cli.ui import simulate

    snapshot = None
    if (needed and compute._trains_here() and not simulate.enabled()
            and here(asked).entry == "dense"):  # a simulated run loads no model: fetches none
        snapshot = _loaders_snapshot(asked)
    if snapshot is None:
        return _LoadFiles(None, _uncovered(here), None)
    from poros.core.arch_registry import registry_type
    from poros.plan.configs import read_config
    from poros.preflight.fit import planner_here

    read = read_config(Path(snapshot) / "config.json")
    family = registry_type(read) if read else model_type
    same = read is not None and read == getattr(here, "model_config", None) and family == model_type
    # a looped decoder's decided attention passes through unchanged (decided nothing here)
    plan = here if same else planner_here(family, read, attention=getattr(here, "attention", None))
    return _LoadFiles(snapshot, plan, _tokenizer_files(snapshot, None))


def _uncovered(here):
    """``here``, planning as it does, with no measured run covering what it plans
    (poros.preflight.fit.coverage_config): a planner made without the files its load reads."""

    def plan(c):
        return here(c)

    plan.__dict__.update(getattr(here, "__dict__", {}))
    plan.measured_config = None
    return plan


def _tokenizer_files(name: str, revision: Optional[str]) -> Optional[str]:
    """The digest of the tokenizer files this machine holds for ``name`` (poros.core.tokenizer.
    tokenizer_files), or None: none there, or no transformers to read them with."""
    try:
        from poros.core.tokenizer import tokenizer_files

        return tokenizer_files(name, revision)
    except ImportError:
        return None


def _loaders_snapshot(cfg: "PorosConfig") -> Optional[str]:
    """The folder the run's own load reads the model from: a local folder as given, or a Hub
    id's snapshot as the streamed loader fetches it for this load attempt (prefetch: the
    attempt's one snapshot, which its load takes; streamed_load.load_attempt). None for a load
    that fetches its own way (nothing is fetched early for it)."""
    name = str(cfg.model_name_or_path)
    if Path(name).expanduser().is_dir():
        return str(Path(name).expanduser())
    if (cfg.quantization != "nf4"
            or getattr(cfg, "nf4_load_strategy", "auto") not in ("auto", "block_streamed")):
        return None
    from poros.train import streamed_load

    return streamed_load.prefetch(name, cfg.model_revision)

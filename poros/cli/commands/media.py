"""Train and sample speech, sound, music, image and video models. Alone, in a terminal: pick the
kind, the model and the data, train, then render a sample."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Optional

import typer

from poros.cli import contract
from poros.cli.root import _JSON_OPTION
from poros.cli.schemas import MediaOutput
from poros.core.errors import PorosConfigError

media_app = typer.Typer(help=__doc__, invoke_without_command=True)
_YES = typer.Option(False, "--yes", "-y",
                    help="Install what the first run needs, and download the model, without "
                         "asking.")


@media_app.callback()
def media(ctx: typer.Context) -> None:
    """The picker, when no subcommand is given."""
    if ctx.invoked_subcommand is not None:
        return
    from poros.cli.context import Context

    context = Context()
    if context.interactive and not contract.json_mode():
        from poros.cli import media as picker

        raise typer.Exit(picker.pick(context))
    typer.echo(ctx.get_help())
    raise typer.Exit(0)


def _finish(result, as_json):
    if as_json or contract.json_mode():
        contract.emit(result)
    elif result.runs:
        for run in result.runs:
            m = run["metrics"]
            typer.echo(f"train finished: {run['output']} · loss {m['loss']:.5g} · "
                       f"{m['steps_per_second']:.3g} steps/s")
    else:
        typer.echo(f"{result.action} finished: {result.output}")
        if all(result.metrics.get(key) is not None for key in ("loss", "steps_per_second")):
            typer.echo(
                f"Loss {result.metrics['loss']:.5g} · "
                f"{result.metrics['steps_per_second']:.3g} steps/s"
            )


def _steps_shown(total: Optional[int]):
    """A media run's steps in a terminal, on stderr: the first with where its live events.jsonl
    is, then one at most each 10% of ``total`` (where it is given) or each 10 s."""
    last: dict = {}

    def show(path, event) -> None:
        done = (event.step or 0) + 1
        if event.event_type != "step" or (last and event.timestamp - last["t"] < 10 and not (
                total and done * 10 // total > last["n"] * 10 // total)):
            return
        pace = (f" · {(event.timestamp - last['t']) / (done - last['n']):.2f} s/step"
                if last else f" · live events: {path}")
        typer.echo(f"step {done}{f'/{total}' if total else ''} · loss "
                   f"{event.data.get('loss', float('nan')):.4g}{pace}", err=True)
        last.update(t=event.timestamp, n=done)
    return show


def _call(func, *args, **kwargs):
    from poros.core.refusal import Refusal
    from poros.media import MediaDependencyError

    try:
        return func(*args, **kwargs)
    except MediaDependencyError as exc:
        contract.refused(Refusal("E_DEPS", "Media dependencies missing", str(exc)))


def _ready(yes: bool, what: str, family: Optional[str] = None, interpreter=None,
           device=None, download=None) -> None:
    """Before anything runs, in one question: the media packages, VoxCPM2's environment for a
    VoxCPM2 run, and the model's weights (``download``: its id and settings). Neither of the last
    two on a Mac's GPU, where VoxCPM2 is refused once its data checks pass."""
    from poros.cli.media_setup import ensure

    vox = family == "voxcpm2" and interpreter is None
    if family == "voxcpm2" and device:
        from poros.diffusion import accel

        try:
            accel.mac_only(device, "VoxCPM2")
        except PorosConfigError:
            vox, download = False, None
    ensure(yes, what, voxcpm=vox, download=download)


def _new(output) -> None:
    if output is not None and (Path(output).expanduser().exists() or Path(output).is_symlink()):
        raise PorosConfigError(f"Output already exists: {output}")


def _manifest(data) -> None:
    """The inputs a run reads are refused before anything is installed for it."""
    from poros.core.errors import PorosDatasetNotFoundError

    if data is not None and not Path(data).expanduser().is_file():
        raise PorosDatasetNotFoundError(f"Manifest does not exist: {data}")


def _a_run(run: Path) -> None:
    if not Path(run).expanduser().is_dir():
        raise PorosConfigError(f"No media run in {run}")


def _run_family(run: Path) -> Optional[str]:
    try:
        return json.loads((Path(run).expanduser() / "poros-media.json").read_bytes())["family"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


_PLACEMENT = {"auto": "auto", "resident": "resident", "stream": "streamed", "ssd": "ssd"}


def _run_files(paths):
    """Each run file's settings (YAML or JSON), its paths relative to the file."""
    import yaml

    runs = []
    for path in paths:
        try:
            run = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise PorosConfigError(f"Cannot read run file {path}: {exc}") from exc
        if not isinstance(run, dict):
            raise PorosConfigError(f"{path} must hold a mapping of run settings")
        runs.append(_relative(run, Path(path).parent))
    return runs


def _relative(run, folder):
    return {k: str((folder / v).resolve()) if k in ("data", "output", "validation_data")
            and v is not None else v for k, v in run.items()}


@media_app.command(context_settings={"allow_extra_args": True})
def train(
    ctx: typer.Context,
    recipe: str,
    data: Path | None = typer.Option(None, "--data"),
    output: Path | None = typer.Option(None, "--output", "-o"),
    steps: int | None = typer.Option(None, min=1),
    device: Literal["cpu", "cuda"] | None = None,
    local_model: Path | None = typer.Option(None, help="Local base checkpoint or snapshot."),
    placement: Literal["auto", "resident", "stream", "ssd"] | None = typer.Option(
        None, help="Where the base weights live. auto: the memory plan picks."),
    execution: Literal["auto", "resident", "streamed"] | None = typer.Option(None, hidden=True),
    keep_blocks: str | None = typer.Option(
        None, help="Streamed: blocks kept on the GPU, a count or auto (the plan's choice)."),
    prefetch: int | None = typer.Option(None, min=0, max=8,
                                        help="Streamed: blocks copied ahead (default 1)."),
    vram_budget: float | None = typer.Option(
        None, min=0.5, help="GiB of GPU memory Poros may use, to share the card."),
    runs: list[Path] | None = typer.Option(
        None, "--runs", help="Run files (YAML) that share one copy of the base."),
    check: bool = typer.Option(False, "--check", help="Print the memory plan; train nothing."),
    settings: Path | None = typer.Option(None, help="JSON object of family training settings."),
    yes: bool = _YES,
    as_json: bool = _JSON_OPTION,
):
    """Train a media adapter with --data and --output, or pass a YAML recipe."""
    from poros import media as sdk
    from poros.diffusion.recipe import BASES, Recipe

    options = {}
    if settings is not None:
        try:
            options = json.loads(settings.read_bytes())
        except (OSError, ValueError) as exc:
            raise PorosConfigError(f"Cannot read media settings: {settings}") from exc
        if not isinstance(options, dict) or set(options) & {"model_id", "media", "data", "output"}:
            raise PorosConfigError("Settings must be a JSON object of family training options")
        if isinstance(options.get("runs"), list):
            options["runs"] = [_relative(r, settings.parent) if isinstance(r, dict) else r
                               for r in options["runs"]]
    if ctx.args:  # --runs A.yaml B.yaml: the files after the first one
        if not runs or any(a.startswith("-") for a in ctx.args):
            raise PorosConfigError(f"Unexpected arguments: {' '.join(ctx.args)}")
        runs = [*runs, *map(Path, ctx.args)]
    if runs:
        options["runs"] = _run_files(runs)
    if placement is not None:
        execution = _PLACEMENT[placement]
    if keep_blocks is not None:
        if keep_blocks != "auto" and not keep_blocks.isdigit():
            raise PorosConfigError("--keep-blocks takes a count or auto")
        options["keep_blocks"] = keep_blocks if keep_blocks == "auto" else int(keep_blocks)
    for key, value in (("local_model", local_model), ("execution", execution),
                       ("steps", steps), ("device", device), ("prefetch", prefetch),
                       ("vram_budget", vram_budget)):
        if value is not None:
            options[key] = value
    if check:
        options["check"] = True
    family = next((m for m in sdk.models() if m.id == recipe and m.backend), None)
    if family:
        many = options.get("runs")
        if not many:
            if data is None or output is None:
                raise PorosConfigError("Give --data MANIFEST.jsonl and --output NEW_DIRECTORY")
            _manifest(data)
            if not check:
                _new(output)
        sdk._refusals(family.id, options)
        _ready(yes, "Training", family.id, options.get("interpreter"),
               options.get("device", "cuda"), None if check else (recipe, options))
        from poros.core.events import EventWriter

        if not (check or many or as_json or contract.json_mode()):  # a person's terminal
            steps = str(options.get("steps"))
            EventWriter.watch = _steps_shown(int(steps) if steps.isdigit() else None)
        try:
            result = _call(sdk.train, recipe, data=data, output=output, **options)
        finally:
            EventWriter.watch = None
        if check:
            out = MediaOutput(action="check", media=family.output_kind, output="", plan=result)
            if as_json or contract.json_mode():
                contract.emit(out)
            else:
                plan = result["plan"]
                if plan is None:  # the probe needs the weights, which a check never fetches
                    typer.echo(f"No plan yet: {result['reason']}. Training first downloads "
                               f"{result['download_bytes'] / 1e9:.1f} GB.")
                else:
                    typer.echo(f"Placement {plan['placement']}, {plan['keep']} blocks kept: "
                               f"{plan['reason']}")
            return
        if many:
            _finish(MediaOutput(action="train", media=family.output_kind,
                                output=str(Path(many[0]["output"])), runs=[
                                    {"output": r["output"], "metrics": m}
                                    for r, m in zip(many, result["runs"], strict=True)]),
                    as_json)
            return
        _finish(MediaOutput(action="train", media=family.output_kind,
                            output=str(output.resolve()), metrics=metrics_of(result)), as_json)
        return
    if {"keep_blocks", "prefetch", "vram_budget", "runs", "check"} & options.keys():
        raise PorosConfigError("--keep-blocks, --prefetch, --vram-budget, --runs and --check "
                               "apply to the image and video models (poros media models visual)")

    recipe = next((m.recipe for m in sdk.models() if m.id == recipe and m.recipe), recipe)
    if recipe in BASES:
        if data is None or output is None:
            raise PorosConfigError("Give --data MANIFEST.jsonl and --output NEW_DIRECTORY")
        cfg = Recipe(media=recipe, data=data.resolve(), output=output.resolve())
    else:
        if not Path(recipe).exists() and Path(recipe).suffix not in (".yaml", ".yml"):
            from poros.core.env import under_agent

            raise PorosConfigError(
                f"Unknown model {recipe}",
                remediation="List the models with "
                + ("poros agents media models" if under_agent() else "poros media models")
                + ", or give a recipe YAML file.")
        cfg = Recipe.read(Path(recipe))
        if data is not None:
            cfg.data = data.resolve()
        if output is not None:
            cfg.output = output.resolve()
    cfg = Recipe.of(**{**cfg.model_dump(), **options})
    _manifest(cfg.data)
    model_id = next(m.id for m in sdk.models() if m.recipe == cfg.media)
    sdk._gpu_gate(model_id, cfg.device)
    _ready(yes, "Training", download=(model_id, {"local_model": cfg.local_model}))
    metrics = _call(sdk.train, cfg)
    _finish(
        MediaOutput(action="train", media=cfg.media, output=str(cfg.output), metrics=metrics),
        as_json,
    )


def metrics_of(result):
    """The numbers of a run's metrics (MediaOutput.metrics)."""
    return {k: v for k, v in result.items() if v is None or isinstance(v, (int, float))}


@media_app.command()
def sample(
    run: Path,
    prompt: str = typer.Option(..., "--prompt"),
    output: Path = typer.Option(..., "--output", "-o"),
    seed: int = typer.Option(42, min=0, max=2**32 - 1),
    steps: int = typer.Option(25, min=1),
    device: Literal["cpu", "cuda"] | None = None,
    base: bool = typer.Option(False, "--base"),
    reference_audio: Path | None = None,
    reference_text: str | None = None,
    first_frame: Path | None = typer.Option(None, help="Initial image for Wan TI2V."),
    direction: str | None = typer.Option(None, help="Delivery direction for VoxCPM2."),
    yes: bool = _YES,
    as_json: bool = _JSON_OPTION,
):
    """Reload a trained adapter and render a WAV, PNG or MP4."""
    from poros import media as sdk

    _a_run(run)
    _new(output)
    _ready(yes, "Sampling", _run_family(run), device=device)
    media = _call(sdk.sample, run, prompt=prompt, output=output, seed=seed, steps=steps,
                  device=device, base=base, reference_audio=reference_audio,
                  reference_text=reference_text, first_frame=first_frame, direction=direction)
    _finish(MediaOutput(action="sample", media=media, output=str(output)), as_json)


@media_app.command()
def repair(
    sample: Path,
    criteria: Path = typer.Option(..., help="JSON rule for label text, speech, or camera motion."),
    retry: Path | None = typer.Option(None, help="JSON sampling recipe to try once on failure."),
    output: Path | None = typer.Option(None, "--output", "-o", help="New file for the retry."),
    yes: bool = _YES,
    as_json: bool = _JSON_OPTION,
):
    """Check a generated sample and optionally render and check one revision."""
    from poros import media
    from poros.cli.schemas import MediaRepairOutput

    for given in (sample, criteria, retry):
        if given is not None and not given.expanduser().is_file():
            raise PorosConfigError(f"File does not exist: {given}")
    _new(output)
    _ready(yes, "Checking a sample")
    result = _call(media.repair, sample, criteria=criteria, retry=retry, output=output)
    if as_json or contract.json_mode():
        contract.emit(MediaRepairOutput.model_validate(result))
    else:
        typer.echo(f"{result['status']} · {(result['after'] or result['before'])['file']}")
        for hint in result["next"]:
            typer.echo(hint)


@media_app.command()
def transcribe(
    run: Path,
    audio: Path = typer.Argument(..., help="A recording, or a JSONL of audio and text to score."),
    output: Path | None = typer.Option(None, "--output", "-o", help="New file for the words."),
    base: bool = typer.Option(False, "--base", help="Without the adapter (one recording)."),
    device: Literal["cpu", "cuda"] | None = None,
    yes: bool = _YES,
    as_json: bool = _JSON_OPTION,
):
    """Transcribe with a speech-recognition run, or score its word error rate on a manifest."""
    from poros import media

    _a_run(run)
    _new(output)
    _ready(yes, "Transcribing")
    result = _call(media.transcribe, run, audio, output=output, base=base, device=device)
    text = result.pop("text", None)
    out = MediaOutput(action="transcribe", media="text", output=str(output or ""),
                      metrics=result, text=text)
    if as_json or contract.json_mode():
        contract.emit(out)
    elif text is not None:
        typer.echo(text)
    else:
        typer.echo(f"WER {result['wer_base']:.4f} base · {result['wer_adapter']:.4f} adapter · "
                   f"{result['rows']} recordings")


@media_app.command()
def models(
    kind: Optional[str] = typer.Argument(None, help="audio, visual, or a model's ID."),
    model: Optional[str] = typer.Argument(None, help="One model's ID: its details."),
    as_json: bool = _JSON_OPTION,
):
    """List the media models, or show one: what it trains on and how to run it."""
    from poros.cli import media as catalog
    from poros.core.refusal import Refusal

    try:
        if kind not in (None, "audio", "visual"):
            if model is not None:
                raise Refusal("E_USAGE", "Unexpected arguments",
                              "Give audio or visual, then a model", fix="poros media models")
            kind, model = catalog.kind_of(kind), kind
        raise typer.Exit(catalog.show(kind, model))
    except Refusal as r:
        contract.refused(r)


lab_app = typer.Typer(no_args_is_help=True, help="Run and compare experimental media models.")
media_app.add_typer(lab_app, name="lab")


@lab_app.command(name="list")
def lab_list(as_json: bool = _JSON_OPTION):
    """List each model and its executable stages."""
    from poros import media as sdk
    from poros.cli.schemas import MediaLabOutput
    from poros.diffusion.qualification import RECIPES

    recipes = {name: list(stages) for name, stages in sorted(RECIPES.items())}
    recipes.update({m.id: list(m.stages) for m in sdk.models() if m.extension_stages})
    if as_json or contract.json_mode():
        contract.emit(MediaLabOutput(action="list", recipes=recipes))
    else:
        for name, stages in recipes.items():
            typer.echo(f"{name:<12} {'  '.join(stages)}")


@lab_app.command(
    name="run", context_settings={"allow_extra_args": True, "ignore_unknown_options": True}
)
def lab_run(
    ctx: typer.Context,
    family: str,
    stage: str,
    interpreter: Path | None = typer.Option(None, "--python", exists=True, dir_okay=False),
    yes: bool = _YES,
    as_json: bool = _JSON_OPTION,
):
    """Run one model stage. Pass its arguments after --, including --help for stage usage."""
    import sys

    from poros import media as sdk
    from poros.cli.schemas import MediaLabOutput
    from poros.diffusion.qualification import RECIPES, runner
    from poros.media import run_stage

    if family in RECIPES:
        runner(family, stage)  # a stage it does not have is refused before any install
        if interpreter is None and "--help" not in ctx.args:
            _ready(yes, f"The {family} {stage} stage")
    elif stage not in sdk.model(family).extension_stages:  # an installed extension: its own
        raise PorosConfigError(f"{family} has no installed stage {stage!r}")
    structured = as_json or contract.json_mode()
    code = run_stage(family, stage, ctx.args, interpreter=interpreter,
                     stdout=sys.stderr if structured else None)
    if structured:
        contract.emit(MediaLabOutput(action="run", family=family, stage=stage, exit_code=code))
    raise typer.Exit(code)

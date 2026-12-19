"""`poros media` in a terminal, and the media catalog: kind, model, data, train, then a sample."""

from __future__ import annotations

import shlex
from pathlib import Path

from poros.cli import contract
from poros.core.refusal import Refusal

MEDIA_TYPES = ("audio", "visual")


def outer_args(argv):
    """Child arguments after -- belong to the stage, even --help and --json."""
    return argv[:argv.index("--")] if "--" in argv else argv


def kind_of(family):
    """audio or visual: the kind a model ID is, refused when it is no media model's."""
    from poros import media as sdk

    found = next((m for m in sdk.models() if m.id == family), None)
    if found is None:
        raise Refusal("E_USAGE", "Unknown media model", f"No media model {family!r}",
                      fix="poros media models")
    return found.modality


def catalog(kind, family=None):
    from poros import media as sdk
    from poros.cli.schemas import MediaModelsOutput

    items = [m for m in sdk.models(kind) if family is None or m.id == family]
    adapters = {m.id: m.base for m in items if m.workflow == "adapter"}
    labs = {m.id: list(m.stages) for m in items if m.stages}
    return MediaModelsOutput(modality=kind, adapters=adapters, lab=labs)


def show(kind, family=None):
    result = catalog(kind, family)
    if family is not None and not (result.adapters or result.lab):
        raise Refusal("E_USAGE", "Unknown media model", f"No {kind} model {family!r}",
                      fix=f"poros media models {kind}")
    if contract.json_mode():
        contract.emit(result)
    else:
        from poros.cli.media_cards import catalog_view
        from poros.cli.ui import term

        term.get().show(lambda w: catalog_view(result, w))
    return 0


def _choose(listing):
    from poros.cli.media_cards import ModelPicker
    from poros.cli.ui import sheet

    return sheet.pick(listing, lister=ModelPicker)


def _run(argv):
    """Runs one `poros media` command the picker settled on, said first as the command it is."""
    from poros.cli import views
    from poros.cli.main import run_typer
    from poros.cli.ui import components as c
    from poros.cli.ui import term

    term.get().print(views.note(c.command(shlex.join(["poros", *argv])), "the same, next time"))
    return run_typer(argv, False)


def pick(ctx):
    """`poros media` in a terminal. Returns the exit code."""
    from poros import media as sdk
    from poros.cli.media_cards import adapter_form, model_list, sample_form, stage_list, type_list
    from poros.cli.ui import sheet
    from poros.core.errors import EXIT_CODES

    stop = EXIT_CODES["E_INTERRUPTED"]
    chosen = _choose(type_list())
    if chosen is None:
        return stop
    kind = chosen[-1]
    chosen = _choose(model_list(catalog(kind)))
    if chosen is None:
        return stop
    family = chosen[-1]
    model = sdk.model(family)
    if model.workflow != "adapter":
        chosen = sheet.pick(stage_list(kind, family, catalog(kind, family).lab[family]))
        return _run(chosen) if chosen else stop
    values = sheet.run(adapter_form(ctx, kind, family, model.recipe or family))
    if values is None:
        return stop
    run = str(Path(values["-o"]).expanduser())
    code = _run(["media", "train", family, "--data", str(Path(values["--data"]).expanduser()),
                 "-o", run])
    if code:
        return code
    values = sheet.run(sample_form(ctx, family, run))
    if values is None:  # trained: the sample can wait
        return 0
    if model.output_kind == "text":
        return _run(["media", "transcribe", run, str(Path(values["audio"]).expanduser())])
    argv = ["media", "sample", run, "--prompt", values["--prompt"], "-o",
            str(Path(values["-o"]).expanduser())]
    for key in ("--reference-audio", "--reference-text", "--first-frame"):
        if values.get(key):  # the files as typed, ~ included; the text as it is
            argv += [key, values[key] if key == "--reference-text"
                     else str(Path(values[key]).expanduser())]
    return _run(argv)

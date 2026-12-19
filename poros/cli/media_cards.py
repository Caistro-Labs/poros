"""Human media screens, drawn with the same lists and settings sheet as LLM training."""

from __future__ import annotations

import shlex
from copy import copy
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from poros import media
from poros.cli.ui import components as c
from poros.cli.ui import sheet as sh
from poros.cli.ui.text import S, ln
from poros.cli.views.parts import rail_text, table
from poros.diffusion.families import FAMILIES

FIELDS = {
    "voice": "audio + text",
    "music": "audio + caption",
    "audio": "audio + caption",
    "image": "image + caption",
    "video": "video + caption",
    "flux": "image + caption",
    "wan": "video + caption",
    "voxcpm2": "audio + text",
    "ltx-2": "video with audio + caption",
    "whisper": "audio + text",
    "wav2vec2": "audio + text",
    "dia": "audio + text",
    **{key: f"{family.media} + caption" for key, family in FAMILIES.items()},
}


class ModelPicker(sh.Lister):
    """Keep numbered shortcuts from the original picker until a search starts."""

    def render(self, w):
        if self.listing.tag != "media-model" or w >= 58:
            return super().render(w)
        # Keep the model name whole. The workflow moves into the focused detail on a narrow TTY.
        compact = copy(self)
        items = [
            replace(
                item,
                cells=item.cells[:1],
                panel=[
                    ln(S(item.cells[1][0].strip()), S(" · " + item.cells[2][0], "dm")),
                    *item.panel,
                ],
            )
            for item in self.listing.items
        ]
        compact.listing = replace(self.listing, items=items, head=[], panel=3)
        return sh.Lister.render(compact, w)

    def key(self, kind, ch=""):
        if kind == "char" and not self.buf and ch in "123456789" and len(ch) == 1:
            index = int(ch) - 1
            if index < len(self.shown()):
                self.sel = index
                return super().key("enter")
        return super().key(kind, ch)


def type_list():
    rows = [
        ("audio", "Audio", "Speech, sound and music"),
        ("visual", "Visual", "Image and video"),
    ]
    items = [
        sh.Item(
            ln(S(name.ljust(12), "hi"), S(note)),
            f"{key} {note}",
            [("enter", "browse", ["media", key])],
        )
        for key, name, note in rows
    ]
    return sh.Listing("model-type", "Train a media model", [], items, aside="↑↓ move")


def model_list(result):
    kind = result.modality
    items = []
    for key in dict.fromkeys((*result.adapters, *result.lab)):
        model = media.model(key)
        name, task = model.name, model.task
        adapter = key in result.adapters
        mode = (
            "Dataset adapter"
            if adapter
            else ("Installed stages" if model.extension_stages else "Experimental lab")
        )
        panel = (
            [
                ln(S("Base   ", "dm"), S(model.base)),
                ln(S("Input  ", "dm"), S(FIELDS[model.recipe or key]),
                   S("  →  LoRA adapter", "dm")),
            ]
            if adapter
            else [
                ln(S("Run one stage with its own inputs.", "tx")),
                ln(S("Stages  ", "dm"), S(" · ".join(model.stages))),
            ]
        )
        action = "configure" if adapter else "stages"
        items.append(
            sh.Item(
                ln(S(name.ljust(23), "hi"), S(task.ljust(20)), S(mode, "dm")),
                f"{key} {name} {task} {mode}",
                [("enter", action, ["media", kind, key])],
                panel=panel,
            )
        )
    head = ln(S("Model".ljust(23), "dm"), S("Task".ljust(20), "dm"), S("Workflow", "dm"))
    return sh.Listing(
        "media-model", f"{kind.title()} models", head, items, aside="↑↓ move", panel=2
    )


def stage_list(kind, family, stages):
    items = [
        sh.Item(
            ln(S(stage, "hi")),
            stage,
            [("enter", "view options", ["media", "lab", "run", family, stage, "--", "--help"])],
        )
        for stage in stages
    ]
    return sh.Listing(
        "media-stage",
        media.model(family).name,
        [],
        items,
        aside="Installed stages" if media.model(family).extension_stages else "Experimental stages",
    )


def catalog_view(result, w):
    ids = list(dict.fromkeys((*result.adapters, *result.lab)))
    kind = f"{result.modality.title()} models" if result.modality else "Media models"
    title = media.model(ids[0]).name if len(ids) == 1 else kind
    out = [c.titled(c.event(title)), c.rail()]
    if len(ids) != 1:
        rows = [
            (key, media.model(key).task, media.model(key).workflow.capitalize())
            for key in ids
        ]
        return (
            out
            + table(["Model", "Task", "Workflow"], rows, w=w)
            + [[]]
            + c.continue_with(f"media models {ids[0]}", w)
        )
    key = ids[0]
    if key in result.adapters:
        out += rail_text(result.adapters[key], w)
        fields = FIELDS[media.model(key).recipe or key]
        out += rail_text(f"Manifest: {fields} per JSONL row", w, "tx")
        if key in result.lab:
            out += rail_text("Stages  " + " · ".join(result.lab[key]), w, "dm")
        return out + [[]] + c.continue_with(f"media train {key} --data FILE -o DIR", w)
    stages = result.lab[key]
    out += rail_text(
        "Installed stages" if media.model(key).extension_stages else "Experimental stages", w
    )
    out += rail_text(" · ".join(stages), w, "tx")
    return out + [[]] + c.continue_with(f"media lab run {key} {stages[0]} -- --help", w)


def adapter_form(ctx, kind, family, recipe):
    from poros.cli.verbs.train_data import local_files

    def options():
        return [sh.Option(p, p) for p in local_files(ctx.cwd) if p.lower().endswith(".jsonl")]

    def build(values):
        data = values.get("--data") or ""
        output = values.get("-o") or ""
        error = ""
        if data and not (ctx.cwd / Path(data).expanduser()).is_file():
            error = "Choose an existing manifest file."
        elif output and (ctx.cwd / Path(output).expanduser()).exists():
            error = "Choose a new output folder."
        fields = [
            sh.Field(
                "--data",
                "Manifest",
                value=data,
                options=options,
                free=True,
                files=True,
                required=True,
                hint=f"JSONL · {FIELDS[recipe]}",
            ),
            sh.Field(
                "-o", "Save to", kind="text", value=output, required=True, hint="New adapter folder"
            ),
        ]
        cmd = shlex.join(["media", "train", family, "--data", data or "FILE", "-o",
                          output or "DIR"])
        return sh.View(
            f"Train {media.model(family).name}",
            fields,
            go="Start training",
            ready=bool(data and output and not error),
            error=error,
            command=c.command(cmd),
            facts=[("Input", FIELDS[recipe], "per JSONL row")],
        )

    return sh.Form("media-train", build, values={"-o": f"{family}-{uuid4().hex[:8]}"})


# The file a sample of each kind is written to, by its suffix.
SUFFIX = {"voice": ".wav", "music": ".wav", "audio": ".wav", "image": ".png", "video": ".mp4"}


def sample_form(ctx, family, run):
    """After training: a prompt and a new file to render, or a recording to transcribe."""
    model = media.model(family)
    kind = model.output_kind or model.recipe
    words = kind == "text"
    voice = model.recipe == "voice"  # F5-TTS continues a reference recording and its words

    def build(values):
        fields, error = [], ""
        if words:
            audio = values.get("audio") or ""
            if audio and not (ctx.cwd / Path(audio).expanduser()).is_file():
                error = "Choose an existing recording."
            fields.append(sh.Field("audio", "Recording", kind="text", value=audio, files=True,
                                   required=True, hint="WAV to transcribe"))
            cmd = ["media", "transcribe", run, audio or "FILE"]
            ready = bool(audio and not error)
        else:
            prompt, output = values.get("--prompt") or "", values.get("-o") or ""
            if output and (ctx.cwd / Path(output).expanduser()).exists():
                error = "Choose a new file."
            fields += [sh.Field("--prompt", "Prompt", kind="text", value=prompt, required=True,
                                hint="What to render"),
                       sh.Field("-o", "Save to", kind="text", value=output, required=True,
                                hint=f"New {SUFFIX[kind]} file")]
            cmd = ["media", "sample", run, "--prompt", prompt or "TEXT", "-o", output or "FILE"]
            ready = bool(prompt and output and not error)
            if voice:
                ref = values.get("--reference-audio") or ""
                said = values.get("--reference-text") or ""
                fields += [sh.Field("--reference-audio", "Reference", kind="text", value=ref,
                                    files=True, required=True, hint="A WAV of the voice"),
                           sh.Field("--reference-text", "Its words", kind="text", value=said,
                                    required=True, hint="What the reference says")]
                cmd += ["--reference-audio", ref or "WAV", "--reference-text", said or "TEXT"]
                ready = ready and bool(ref and said)
            if family == "wan":  # TI2V samples from a first frame
                frame = values.get("--first-frame") or ""
                fields.append(sh.Field("--first-frame", "First frame", kind="text", value=frame,
                                       files=True, required=True, hint="The image it starts from"))
                cmd += ["--first-frame", frame or "IMAGE"]
                ready = ready and bool(frame)
        return sh.View(f"Try {model.name}", fields, go="Transcribe" if words else "Render",
                       ready=ready, error=error, command=c.command(shlex.join(cmd)))

    values = {} if words else {"-o": f"{family}-sample{SUFFIX[kind]}"}
    return sh.Form("media-sample", build, values=values)

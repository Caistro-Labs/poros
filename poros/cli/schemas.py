"""Pydantic models for every ``--json`` result (the ``poros.<name>.v1`` contract).

Each output's JSON Schema is generated from the class that produces it, so the
published schema (``poros schema <name>``) cannot drift from the output.
Versioning: adding a field keeps ``v1``; removing, renaming or retyping one
is ``v2``. Torch-free.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, computed_field, model_serializer

# The plan's models are the library's (poros.core.schemas): published here with every result's.
from poros.core.schemas import (  # noqa: F401
    Figure,
    Output,
    PlanBound,
    PlanGpu,
    PlanNearest,
    PlanOutput,
    PlanStore,
)
from poros.diffusion.repair import Criterion, Retry


class ErrorBody(BaseModel):
    """An error: its stable code, the exit code, and what happened. The three below are said
    only where there is something to say: an empty one is left out."""

    code: str
    exit_code: int
    message: str
    # The next step in one line: a command to copy where one does it, else a sentence.
    hint: str = ""
    # Machine-applicable fix: config field -> suggested value.
    remediation: dict[str, Any] = {}
    # Where the docs say more: `poros docs <page> [<section words>]`, offline from any install.
    docs: str = ""

    @model_serializer(mode="wrap")
    def _said(self, handler):  # no return type: one would replace the fields in its JSON Schema
        return {k: v for k, v in handler(self).items()
                if k not in ("hint", "remediation", "docs") or v not in ("", {})}


class ErrorOutput(Output):
    schema_: Literal["poros.error.v1"] = Field("poros.error.v1", alias="schema")
    error: ErrorBody


class DoctorCheck(BaseModel):
    name: str
    value: str
    status: Literal["ok", "warn", "error", "info"]


class CheckOutput(Output):
    schema_: Literal["poros.check.v1"] = Field("poros.check.v1", alias="schema")
    model: str
    model_type: Optional[str]
    status: Literal[
        "validated",
        "user_asserted",
        "target",
        "unsupported",
        "not-in-registry",
        "could-not-resolve",
        "not-on-this-device",
    ]
    entry: Optional[Literal["dense", "moe"]] = None
    reason: str = ""
    next: list[str] = []  # what to run next, where there is a step: [] where there is none


class InitOutput(Output):
    schema_: Literal["poros.init.v1"] = Field("poros.init.v1", alias="schema")
    path: str
    model: str
    dataset: str
    output_dir: str


class TrainOutput(Output):
    schema_: Literal["poros.train.v1"] = Field("poros.train.v1", alias="schema")
    learned: Optional[str] = Field(None, description="its held-out loss in words, to tell the "
                                   "person")
    output_dir: str = Field(description="the adapter, its checkpoints and events.jsonl")
    events: str = Field(description="events.jsonl: one event per line (schema events)")
    metrics: dict[str, Any] = Field(description="the run's last figures: loss, time, memory")
    run: Optional[str] = Field(None, description="the run id")
    command: Optional[str] = Field(None, description="the command that trains it again")
    next: list[str] = Field([], description="the commands to run next, in order")
    plan: Optional[dict[str, Any]] = Field(None, description="what it trained at")
    from_: Optional[str] = Field(None, alias="from", description="--from: the run it started "
                                 "from")
    # --unvalidated: user_asserted, and the model_type: a family Poros has not validated
    support: Optional[str] = None
    model_type: Optional[str] = None


class MediaOutput(Output):
    schema_: Literal["poros.media.v1"] = Field("poros.media.v1", alias="schema")
    action: Literal["train", "sample", "transcribe", "check"]
    media: Literal["audio", "image", "video", "voice", "music", "text"]
    output: str
    metrics: dict[str, float | int | None] = {}
    text: Optional[str] = None  # transcribe: one recording's words
    # train --check: the memory plan it would run (placement, kept blocks, predicted peaks)
    plan: Optional[dict[str, Any]] = None
    # several runs on one base: each run's output and metrics, in order
    runs: Optional[list[dict[str, Any]]] = None


class MediaReviewSample(BaseModel):
    file: str
    sha256: str
    passed: bool
    measurements: dict[str, Any]


class MediaRepairOutput(Output):
    schema_: Literal["poros.media-repair.v1"] = Field("poros.media-repair.v1", alias="schema")
    status: Literal["accepted", "needs_retry"]
    criteria: Criterion
    before: MediaReviewSample
    after: Optional[MediaReviewSample]
    retry: Optional[Retry]
    next: list[str]


class MediaModelsOutput(Output):
    schema_: Literal["poros.media-models.v1"] = Field("poros.media-models.v1", alias="schema")
    modality: Optional[Literal["audio", "visual"]] = None  # None: both
    adapters: dict[str, str]
    lab: dict[str, list[str]]


class MediaLabOutput(Output):
    schema_: Literal["poros.media-lab.v1"] = Field("poros.media-lab.v1", alias="schema")
    action: Literal["list", "run"]
    recipes: dict[str, list[str]] = {}
    family: Optional[str] = None
    stage: Optional[str] = None
    exit_code: Optional[int] = None


class EvalSide(BaseModel):
    """One pass of `poros eval <run>` over its rows: the base (the adapter off) or the run's."""

    loss: Optional[float] = None  # chats, text: the mean loss; pairs: DPO's, on the run's reference
    ends: Optional[int] = None  # chats: rows where the end-of-turn token is the top choice at
    end_p: Optional[float] = None  # the end of every answer, and its mean probability there
    prefers: Optional[int] = None  # pairs: the chosen answer scores over the rejected one
    margin: Optional[float] = None  # pairs: mean log-probability of chosen less rejected


class EvalOutput(Output):
    schema_: Literal["poros.eval.v1"] = Field("poros.eval.v1", alias="schema")
    adapter: str
    dataset: str
    metrics: dict[str, Any]
    # `poros eval <run>`: the run's own rows through its own streamed forward, adapter off and on
    run: Optional[str] = None
    checkpoint: Optional[str] = None  # poros://<run>/weights/<step|final>
    shape: Optional[str] = None  # chats, text or pairs
    rows_from: Optional[Literal["held_out", "eval_file", "trained", "file"]] = None
    rows: Optional[int] = None  # how many it scored
    of: Optional[int] = None  # how many there were, before --rows
    base: Optional[EvalSide] = None
    trained: Optional[EvalSide] = None
    change: Optional[float] = None  # trained loss against the base's: -0.3 is 30% lower
    improved: Optional[int] = None  # rows whose loss fell; pairs whose margin grew over the base's
    turn_end: Optional[int] = None  # the end-of-turn token's id, when the template has one
    answer_rows: Optional[int] = None  # rows with an answer end inside the length: what ends counts
    verdict: Optional[str] = None
    warning: Optional[str] = None  # it does not end its answers
    next: list[str] = []
    simulated: bool = False
    support: Optional[str] = None
    model_type: Optional[str] = None
    # an Inkling 2 eval scored in another attention than its checkpoint trained in (the setting
    # POROS_INKLING_ATTENTION honoured), in words; left out where there is none
    attention: Optional[str] = None
    # --show: rows' words, for the terminal alone (EvalSample); never in --json, as nothing a file
    # says may reach an agent
    samples: list[Any] = Field([], exclude=True)

    @model_serializer(mode="wrap")
    def _said(self, handler):  # no return type: one would replace the fields in its JSON Schema
        out = handler(self)
        if out.get("attention") is None:
            out.pop("attention", None)  # an eval's JSON as before the field existed
        return out


@dataclass
class EvalSample:
    """One row's prompt, the answer its file gives, and what the base and the run answer, each
    plain text: no control or format character, one line."""

    prompt: str
    expected: str
    base: Optional[str] = None  # None: no model ran (a preview)
    trained: Optional[str] = None


class ExportOutput(Output):
    schema_: Literal["poros.export.v1"] = Field("poros.export.v1", alias="schema")
    adapter: str
    output: str
    format: str
    kept: Optional[float] = None  # the share of the adapter's change the merge kept once rounded
    random_rounding: Optional[bool] = None  # a small change was kept by rounding at random
    warning: Optional[str] = None  # outside 0.9 to 1.1: what to do instead


class ReportOutput(Output):
    schema_: Literal["poros.report.v1"] = Field("poros.report.v1", alias="schema")
    source: str
    artifacts: int
    written: list[str]


class LeaderboardRow(BaseModel):
    method: str
    model: str
    precision: str
    vram_peak_mb: float
    s_per_step: Optional[float]
    parity: Optional[float]
    bitwise: Optional[bool]


class LeaderboardOutput(Output):
    schema_: Literal["poros.leaderboard.v1"] = Field("poros.leaderboard.v1", alias="schema")
    rows: list[LeaderboardRow]


class JobOutput(Output):
    """A background training job (`poros train --detach`, `poros jobs ...`)."""

    schema_: Literal["poros.job.v1"] = Field("poros.job.v1", alias="schema")
    job_id: str = Field(description="run id (same as run)")
    state: Literal["queued", "running", "cancelling", "succeeded", "failed", "cancelled"]
    model: str
    name: Optional[str] = Field(None, description="the run's name, which finds it too")
    job_dir: str
    config: str  # the job's copy, with output_dir pointed at output_dir below
    output_dir: str = Field(description="checkpoints, the final adapter and events.jsonl")
    log: str
    gpu: str = Field(description="the CUDA_VISIBLE_DEVICES entry it runs on (PCI bus order); "
                     "apple-<hash> on a Mac")
    attempt: int
    queued_at: str = Field(description="this attempt's place in the queue: a continue goes to "
                           "its back")
    created_at: Optional[str] = Field(None, description="when it was first queued")
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    result: Optional[dict[str, Any]] = Field(None, description="poros.train.v1, once it "
                                             "succeeded")
    error: Optional[ErrorBody] = None
    next: list[str] = Field([], description="the command that watches it")
    plan: Optional[dict[str, Any]] = Field(None, description="what it will train at: steps, "
                                           "length, rows, learning rate, eta_s")
    queued_behind: Optional[str] = Field(None, description="queued: the run it waits for")
    from_: Optional[str] = Field(None, alias="from", description="--from: the run it started "
                                 "from")
    # --unvalidated: user_asserted, and the model_type: a family Poros has not validated
    support: Optional[str] = None
    model_type: Optional[str] = None

    @computed_field(description="run id (matches other commands)")
    @property
    def run(self) -> str:
        return self.job_id


class JobsOutput(Output):
    schema_: Literal["poros.jobs.v1"] = Field("poros.jobs.v1", alias="schema")
    jobs: list[JobOutput]


# name -> model, for `poros schema <name>` (config/events/artifact are the
# pre-existing data models, registered lazily in the CLI).
class Choice(BaseModel):
    """One answer to a Question. ``command`` is the full command that picks it."""

    value: str
    label: str
    note: str = ""
    command: str = ""


class Question(BaseModel):
    """Something Poros needs to know (the CLI interface design, section 6).

    ``id`` is the field it sets (``model``, ``data``...), or what a confirmation
    confirms (``unvalidated``, ``download``...): unique among a result's questions.
    ``default`` is the choice a person gets on enter; a confirmation has none.
    ``flag`` is how an answer is written in a command (``--data``), or
    ``subject`` when the answer replaces the subject words.
    """

    id: str
    prompt: str
    choices: list[Choice]
    default: Optional[str] = None
    remember: Optional[str] = None  # the preference a terminal answer can be saved as
    # How an answer is written into the command; internal, the choices carry it.
    flag: str = Field("subject", exclude=True)
    # A confirmation: one choice, an override flag, no default (questions.confirmation). Internal.
    confirm: bool = Field(False, exclude=True)


class NeedsInputOutput(Output):
    """A command that cannot go on without an answer. Exit 2, E_NEEDS_INPUT.

    Run one choice's ``command`` to answer. No command adds an override flag
    (--yes, --force...) the original command did not have.
    """

    schema_: Literal["poros.needs_input.v1"] = Field("poros.needs_input.v1", alias="schema")
    verb: str
    questions: list[Question]


class TrainCheckOutput(Output):
    """`poros agents train ... --check`: start checks without starting a run."""

    schema_: Literal["poros.train_check.v1"] = Field("poros.train_check.v1", alias="schema")
    model: str
    fits: Optional[bool] = Field(description="GPU memory and host RAM check: false when "
                                 "starting triggers wont_fit, null when unmeasured")
    fit_basis: str = Field(description="evidence behind fits")
    download_gib: Optional[float] = Field(description="GiB to download before starting; 0 "
                                          "if cached")
    plan: dict[str, Any] = Field(description="planned settings, matching train's plan")
    questions: list[Question] = Field([], description="questions a start asks; each choice's "
                                      "command starts it")
    next: list[str] = Field([], description="start command when questions is empty")


class SkillOutput(Output):
    """`poros agents skill install`: the agent skill, written where agents read skills."""

    schema_: Literal["poros.skill.v1"] = Field("poros.skill.v1", alias="schema")
    wrote: list[str] = Field(description="SKILL.md paths written")
    agents_md: str = Field(description="AGENTS.md block pointing coding agents to Poros")


class VersionOutput(Output):
    schema_: Literal["poros.version.v1"] = Field("poros.version.v1", alias="schema")
    version: str
    latest: Optional[str] = Field(None, description="the newest release on PyPI at the last daily "
                                  "check; left out when unknown")
    update_available: Optional[bool] = Field(None, description="latest is newer than version")

    @model_serializer(mode="wrap")
    def _said(self, handler):  # no return type: one would replace the fields in its JSON Schema
        return {k: v for k, v in handler(self).items() if v is not None}  # unknown: left out


class UpdateOutput(Output):
    """`poros update`: the upgrade it ran, or with --check the one it would run."""

    schema_: Literal["poros.update.v1"] = Field("poros.update.v1", alias="schema")
    from_: str = Field(alias="from", description="the version installed")
    to: str = Field(description="the newest release on PyPI")
    command: str = Field(description="the upgrade command, for how Poros was installed")
    ok: Optional[bool] = Field(None, description="true: Poros is at `to` (updated, or already "
                               "there) or newer; null with --check, which changes nothing")
    note: Optional[str] = Field(None, description="set where the installed Poros is newer than "
                                "`to`: nothing is updated, and `command` is empty")


class CheckpointRow(BaseModel):
    path: str  # poros://<run-id>/weights/<step>, or .../final
    run: str
    model: str
    type: Literal["train", "adapter"]  # a run continues from train; adapter is its finished weights
    step: Optional[int]
    loss: Optional[float]
    size_bytes: int
    created: str  # ISO 8601, UTC
    files: list[str] = []  # info: what it holds
    # a finished run's last step and its final adapter are one moment: each names the other's path
    same_as: Optional[str] = None
    # its held-out score, as the run wrote it then: the loss (a pairs run's, DPO's) on eval_rows
    # rows; on chats the rows whose answers all end on the end-of-turn token, of the rows with an
    # end to read; on pairs the pairs whose chosen answer scores over the rejected one
    eval_loss: Optional[float] = None
    eval_rows: Optional[int] = None
    eval_ends: Optional[int] = None
    eval_answer_rows: Optional[int] = None
    eval_prefers: Optional[int] = None
    best: bool = False  # the lowest held-out loss the run keeps; .../weights/best names it


class CheckpointRunSize(BaseModel):
    run: str
    checkpoints: int
    size_bytes: int


class CheckpointsOutput(Output):
    schema_: Literal["poros.checkpoints.v1"] = Field("poros.checkpoints.v1", alias="schema")
    do: Literal["list", "info", "download", "delete", "storage"]
    checkpoints: list[CheckpointRow] = []
    more: int = 0  # list: how many are past --limit
    output: Optional[str] = None  # download: the folder it is in
    runs: list[CheckpointRunSize] = []  # storage: a row per run
    total_bytes: Optional[int] = None  # storage, and what a delete freed
    warnings: list[str] = []  # delete: a stopped run's newest checkpoint gone


OUTPUTS: dict[str, type[Output]] = {
    "error": ErrorOutput,
    "media": MediaOutput,
    "media-repair": MediaRepairOutput,
    "media-lab": MediaLabOutput,
    "media-models": MediaModelsOutput,
    "check": CheckOutput,
    "init": InitOutput,
    "train": TrainOutput,
    "eval": EvalOutput,
    "export": ExportOutput,
    "report": ReportOutput,
    "leaderboard": LeaderboardOutput,
    "job": JobOutput,
    "jobs": JobsOutput,
    "needs_input": NeedsInputOutput,
    "train_check": TrainCheckOutput,
    "skill": SkillOutput,
    "version": VersionOutput,
    "update": UpdateOutput,
    "checkpoints": CheckpointsOutput,
}

# A verb's ``--json`` result model by schema name, where it is defined (``poros.cli.verbs.<module>:
# <class>``), imported only when asked for. ``poros schema`` and ``poros agents schema`` read
# this one table with OUTPUTS. A name in both is the verb's model, the fuller one (export: the
# folder form's fields, and the run's).
RESULTS: dict[str, str] = {
    "runs": "runs:RunsOutput", "run_live": "runs_live:RunLiveOutput",
    "machine": "machine:MachineOutput", "models": "models:ModelsOutput",
    "data": "data:DataOutput", "export": "export:ExportOut", "recipes": "recipes:RecipesOutput",
    "arch": "arch:ArchOutput", "prove": "prove:ProveOutput",
    "prove_gates": "prove_gates:GatesOutput", "docs": "docs:DocsOutput", "chat": "chat:ChatOutput",
}


def schema_names() -> list[str]:
    """Every name ``poros schema`` and ``poros agents schema`` print a schema for."""
    return ["config", "events", "artifact",
            *sorted(OUTPUTS.keys() | RESULTS.keys())]


def result_schema(name: str) -> Optional[dict]:
    """The JSON Schema of the ``--json`` result ``name`` (``$id`` ``poros.<name>.v1``); None for
    a name that is no result's. Its ``required`` is what every result carries: a field outside
    it is one `poros agents` leaves out when it is not set (poros.cli.contract.published)."""
    import importlib

    from poros.cli.contract import published

    if name in RESULTS:
        module, cls = RESULTS[name].split(":")
        model = getattr(importlib.import_module(f"poros.cli.verbs.{module}"), cls)
    elif name in OUTPUTS:
        model = OUTPUTS[name]
    else:
        return None
    return published({"$id": f"poros.{name}.v1",
                      **model.model_json_schema(mode="serialization", by_alias=True)})

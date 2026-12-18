"""chat: talk to a run's model, and with --compare to the model it started from.

    poros chat
    poros chat 7f3a --compare
    poros chat last --prompt "what are your hours?"

Flags:
    --prompt TEXT     one prompt, answered, then back: for a script or an agent
    --compare         the base answers each prompt too, before the run

With no --prompt it reads a prompt a line at a time until an empty line or Ctrl-D. Each prompt
stands alone: no answer remembers the one before. The answers are greedy, through the run's own
streamed forward as `poros eval --show` writes them, up to 256 tokens, on CUDA or a Mac.
poros://<run>/weights/<step> talks to one of its checkpoints.
"""

from __future__ import annotations

import sys
from typing import Any, ClassVar, Literal, Optional

from pydantic import BaseModel, Field

from poros.cli.action import Action, Draft
from poros.cli.context import Context
from poros.cli.schemas import Output, Question
from poros.cli.ui.text import Line
from poros.cli.verbs import evaluate, shared
from poros.cli.words.grammar import Sentence
from poros.core.refusal import Refusal

MOST_NEW = 256  # tokens an answer gets, a forward a token


class ChatAction(Action):
    verb: ClassVar[str] = "chat"
    run: str
    step: Optional[str] = None  # a checkpoint's step; None: the finished adapter
    prompt: Optional[str] = None
    compare: bool = False

    def canonical(self) -> list[str]:
        out = ["chat", f"poros://{self.run}/weights/{self.step}" if self.step else self.run]
        out += ["--prompt", self.prompt] if self.prompt is not None else []
        return out + (["--compare"] if self.compare else [])


class Turn(BaseModel):
    prompt: str
    answer: str  # the run's, plain text
    base: Optional[str] = None  # --compare: the base's


class ChatOutput(Output):
    schema_: Literal["poros.chat.v1"] = Field("poros.chat.v1", alias="schema")
    run: str
    checkpoint: str
    turns: list[Turn] = []


def resolve(s: Sentence, ctx: Context) -> Draft[ChatAction]:
    prompt = s.value("prompt")
    if prompt is True or (prompt is not None and not str(prompt).strip()):
        raise Refusal("E_USAGE", "Empty prompt", "--prompt requires text")
    flags = {k: v for k, v in s.flags.items() if k not in ("--prompt", "--compare")}
    e = evaluate.resolve(Sentence(s.verb, subject=s.subject, flags=flags), ctx).action
    a = ChatAction(run=e.run, step=e.step, prompt=None if prompt is None else str(prompt),
                   compare=bool(s.value("compare")))
    a.provenance = e.provenance
    return Draft(a)


def confirmations(a: ChatAction, ctx: Context) -> list[Question]:
    evaluate._adapter(evaluate._run(a.run), a.step)
    return []


def _asked() -> Any:
    """Prompts a line at a time, to an empty line or the end of input."""
    while True:
        try:
            line = input("› ") if sys.stdin.isatty() else sys.stdin.readline()
        except EOFError:
            return
        if not line.strip():
            return
        yield line.strip()


def _weights(trainer: Any) -> list:
    """The adapter's tensors as they are now: what a checkpoint loads."""
    return [p.detach().to("cpu", copy=True) for p in trainer.model.parameters() if p.requires_grad]


def _put(trainer: Any, weights: list) -> None:
    import torch

    with torch.no_grad():  # a tracked write: the layer adapters' bf16 copies refresh from it
        for p, w in zip((p for p in trainer.model.parameters() if p.requires_grad), weights):
            p.copy_(w)


def run(a: ChatAction, ctx: Context) -> ChatOutput:
    from poros.cli import contract
    from poros.cli.ui import components as c
    from poros.cli.ui import simulate, term
    from poros.cli.verbs import evaluate_pass as ep
    from poros.core.env import under_agent
    from poros.core.template_guard import template_bound
    from poros.ends import turn_end

    r = evaluate._run(a.run)
    adapter = evaluate._adapter(r, a.step)
    if simulate.enabled():
        raise Refusal("E_USAGE", "No weights", "preview runs train no weights")
    if a.prompt is None and under_agent():  # an agent's stdin stays open: never read it
        raise Refusal("E_USAGE", "No prompt", "--prompt requires text")
    if c.in_session and a.prompt is None:
        raise Refusal("E_USAGE", "Chat in a shell", "this session cannot read chat input",
                      fix=f"poros chat {r.id}", note="in a shell")
    held = shared.hold_gpu("chat")  # noqa: F841
    shared.refuse_planted(r.model)
    if r.unvalidated:
        from poros.core.arch_registry import assert_this_command

        assert_this_command(r.unvalidated)
    cfg, _ = ep.settings(r, adapter)
    t, w = term.get(), term.get().width()
    out = ChatOutput(run=r.id, checkpoint=evaluate._checkpoint(a))
    with ep.scratch() as folder:
        cfg.output_dir = folder
        evaluate._ready(cfg, ctx)
        tok = ep.tokenizer(cfg)
        end = turn_end(tok)
        with t.activity(f"Loading {cfg.model_name_or_path.rstrip('/').split('/')[-1]}") as act:
            trainer = ep.engine(cfg, r.output_dir)
            ep.as_trained(trainer, adapter)
            act.done([])
        ep.attention_of(trainer, adapter)
        base = _weights(trainer) if a.compare else None
        ep.trained(trainer, adapter)
        ours = _weights(trainer) if a.compare else None

        def answer(ids: list, weights: Optional[list]) -> str:
            if weights is not None:
                _put(trainer, weights)
            said = ep.answers(trainer, [ep.Ask(ids, None, "", tok.pad_token_id)], end,
                              tok.eos_token_id, most=MOST_NEW)[0]
            return ep.plain(tok.decode(said, skip_special_tokens=True), most=10 * MOST_NEW)

        for text in [a.prompt] if a.prompt is not None else _asked():
            with template_bound():  # the model's template: time and memory bound, as everywhere
                ids = (tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True,
                                               add_generation_prompt=True, return_dict=False)
                       if getattr(tok, "chat_template", None) else tok.encode(text))
            with t.activity("Answering") as act:
                turn = Turn(prompt=text, base=answer(ids, base) if a.compare else None,
                            answer=answer(ids, ours))
                act.done([])
            out.turns.append(turn)
            if not contract.json_mode():
                t.print(_turn(turn, w))
    return out


def _turn(turn: Turn, w: int) -> list[Line]:
    from poros.cli.ui import components as c
    from poros.cli.ui.text import S

    room, out = max(20, w - len(c.RAIL) - 10), []
    for label, text, style in (("base", turn.base, "tx"), ("run", turn.answer, "a")):
        if text is None:
            continue
        for j, line in enumerate(c.wrap(text or "(empty)", room)):
            out.append(c.rail(S((label if j == 0 else "").ljust(10), "dm"), S(line, style)))
    return out


def view(r: ChatOutput, w: int) -> list[Line]:
    return []  # each turn is shown as it is answered

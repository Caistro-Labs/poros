"""Every answer of a chat is scored, also where the template writes the last one differently."""

import pytest

from poros.data import _render_chat


class Letters:
    """A tokenizer of letters whose template is Qwen3's in short: an empty think block before the
    answer after the last question, none before the earlier ones."""

    chat_template = "yes"
    think = "<think></think>"  # and tool results do not count as questions, as in Qwen3

    def apply_chat_template(self, turns, tokenize=True, add_generation_prompt=False, **_):
        last = max((i for i, t in enumerate(turns) if t["role"] == "user"), default=-1)
        out = ""
        for i, t in enumerate(turns):
            think = self.think if t["role"] == "assistant" and i > last else ""
            out += f"[{t['role']}]{think}{t['content']}|\n"
        return [ord(c) for c in out + ("[assistant]" if add_generation_prompt else "")]


class Plain(Letters):
    think = ""


def chat(*contents):
    return [{"role": ("user", "assistant")[i % 2], "content": c} for i, c in enumerate(contents)]


def scored(tok, turns, train_on):
    ids, weights = _render_chat(tok, turns, train_on)
    return "".join(chr(t) if w else "·" for t, w in zip(ids, weights)).strip("·").split("·")


def answers(tok, turns, train_on="answers"):
    return [s for s in scored(tok, turns, train_on) if s]


@pytest.mark.parametrize("tok, think", [(Letters(), "<think></think>"), (Plain(), "")])
def test_every_answer_is_scored(tok, think):
    turns = chat("a?", "First.", "b?", "Second.", "c?", "Third.")
    assert answers(tok, turns) == ["First.|\n", "Second.|\n", f"{think}Third.|\n"]
    assert answers(tok, turns, "last") == [f"{think}Third.|\n"]


@pytest.mark.parametrize("tok", [Letters(), Plain()])
def test_alike_answers_and_a_chat_that_ends_on_a_question(tok):
    assert len(answers(tok, chat("a?", "Yes.", "b?", "Yes.", "c?", "Yes."))) == 3
    assert answers(tok, chat("Yes. Yes.|", "Yes. Yes.", "b?")) == ["Yes. Yes.|\n"]
    assert answers(tok, chat("a?", "First.", "b?", "Second.", "c?"), "last") == ["Second.|\n"]


@pytest.mark.parametrize("tok, think", [(Letters(), "<think></think>"), (Plain(), "")])
def test_answers_around_a_tool_result(tok, think):
    turns = [{"role": r, "content": c} for r, c in (
        ("user", "w?"), ("assistant", "call"), ("tool", "22C"), ("assistant", "It is 22C."),
        ("user", "thanks"), ("assistant", "np"))]
    assert answers(tok, turns) == ["call|\n", "It is 22C.|\n", f"{think}np|\n"]
    assert answers(tok, turns[:5], "last") == ["It is 22C.|\n"]


def test_a_question_that_repeats_an_answer_is_not_scored():
    turns = chat("next", "Yes.", "next", "Yes.", "next", "Yes.")
    assert answers(Letters(), turns) == ["Yes.|\n", "Yes.|\n", "<think></think>Yes.|\n"]


def test_last_does_not_cut_a_chat_before_its_first_question():
    class Asks(Letters):  # as Qwen3.5's template does
        def apply_chat_template(self, turns, **kw):
            if not any(t["role"] == "user" for t in turns):
                raise ValueError("No user query found in messages.")
            return super().apply_chat_template(turns, **kw)

    turns = [{"role": "assistant", "content": "Hello."}] + chat("2+2?", "4")
    assert answers(Asks(), turns, "last") == ["<think></think>4|\n"]


class Thinks(Letters):
    """As Qwen3 writes thoughts: kept after the last question alone, an empty block where the last
    answer has none, nothing where an earlier one after that question has none."""

    def apply_chat_template(self, turns, tokenize=True, add_generation_prompt=False, **_):
        last = max((i for i, t in enumerate(turns) if t["role"] == "user"), default=-1)
        out = ""
        for i, t in enumerate(turns):
            thought, _, said = t["content"].rpartition("</think>")
            think = ""
            if t["role"] == "assistant" and i > last and (thought or i == len(turns) - 1):
                think = (thought or "<think>") + "</think>"
            out += f"[{t['role']}]{think}{said}|\n"
        return [ord(c) for c in out + ("[assistant]" if add_generation_prompt else "")]


def test_a_thought_before_the_first_of_two_calls():
    turns = [{"role": r, "content": c} for r, c in (
        ("user", "w?"), ("assistant", "<think>find it</think>locate"), ("tool", "Paris"),
        ("assistant", "weather"), ("tool", "22C"), ("assistant", "It is 22C."), ("user", "thanks"))]
    assert answers(Thinks(), turns) == ["locate|\n", "weather|\n", "It is 22C.|\n"]
    assert answers(Thinks(), turns, "last") == ["It is 22C.|\n"]

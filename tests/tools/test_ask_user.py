"""Tests for the built-in ``ask_user`` tool."""

from __future__ import annotations

import sys

import pytest

from kader.agent.base import BaseAgent
from kader.providers.base import BaseLLMProvider, LLMResponse, Usage
from kader.tools import AskUserTool
from kader.tools.ask_user import OTHER_LABEL
from kader.tools.base import ToolCall


class FakeUI:
    """A scripted UI. ``picks`` answers menus, ``lines`` answers prompts."""

    def __init__(self, lines=(), picks=()):
        self.lines = list(lines)
        self.picks = list(picks)
        self.menus = []
        self.prompts = []
        self.events = []

    def stop_spinner(self):
        self.events.append("stop")

    def start_spinner(self):
        self.events.append("start")

    def can_ask(self):
        return True

    async def choice(self, message, options):
        self.menus.append((message, list(options)))
        pick = self.picks.pop(0) if self.picks else None
        if isinstance(pick, BaseException):
            raise pick
        return pick

    async def prompt(self, text):
        self.prompts.append(text)
        line = self.lines.pop(0) if self.lines else ""
        if isinstance(line, BaseException):
            raise line
        return line


async def _ask(ui, questions=("Which?",), choices=None):
    return await AskUserTool(ui).aexecute(
        questions=list(questions),
        choices=choices,
    )


async def test_free_text_questions_in_order():
    ui = FakeUI(lines=["blue", "two"])
    result = await _ask(ui, ["Colour?", "Count?"])
    assert result == "Q: Colour?\nA: blue\n\nQ: Count?\nA: two"
    assert ui.events == ["stop", "start"]


async def test_menu_pick_returns_option_and_offers_other():
    ui = FakeUI(picks=["1"])
    result = await _ask(ui, choices=[["red", "green"]])
    assert result == "Q: Which?\nA: green"
    assert ui.menus[0][1][-1][1] == OTHER_LABEL


async def test_menu_other_returns_text_verbatim():
    ui = FakeUI(picks=["__other__"], lines=["neither, use teal"])
    result = await _ask(ui, choices=[["red", "green"]])
    assert result.endswith("A: neither, use teal")


@pytest.mark.parametrize(
    "reply,expected",
    [
        ("2", "green"),
        ("GREEN", "green"),
        ("greenish blue", "greenish blue"),
        ("-1", "-1"),
    ],
)
async def test_text_fallback_when_ui_has_no_menu(reply, expected):
    ui = FakeUI(lines=[reply])
    result = await _ask(ui, choices=[["red", "green"]])
    assert result == f"Q: Which?\nA: {expected}"
    assert len(ui.prompts) == 1


async def test_text_fallback_other_number_reads_free_text():
    ui = FakeUI(lines=["3", "teal"])
    result = await _ask(ui, choices=[["red", "green"]])
    assert result.endswith("A: teal")


async def test_out_of_range_number_retries_a_bounded_number_of_times():
    ui = FakeUI(lines=["9", "9", "9", "1"])
    result = await _ask(ui, choices=[["red", "green"]])
    assert "A: (unanswered)" in result
    assert len(ui.prompts) == 3


@pytest.mark.parametrize("error", [EOFError(), KeyboardInterrupt()])
async def test_abort_leaves_remaining_questions_unanswered(error):
    ui = FakeUI(lines=["first", error])
    result = await _ask(ui, ["A?", "B?", "C?"])
    assert "A: first" in result
    assert result.count("A: (unanswered)") == 2
    assert "2 of 3" in result
    assert ui.events == ["stop", "start"]


async def test_cancelled_menu_is_unanswered():
    ui = FakeUI(picks=[KeyboardInterrupt()])
    result = await _ask(ui, choices=[["red"]])
    assert "(unanswered)" in result


async def test_ui_that_cannot_ask_returns_without_prompting():
    ui = FakeUI(lines=["ignored"])
    ui.can_ask = lambda: False
    result = await _ask(ui, choices=[["red"]])
    assert "(unanswered)" in result
    assert ui.prompts == [] and ui.menus == []


def test_built_in_uis_implement_the_whole_protocol():
    from cli.app import KaderApp
    from kader.cli.app import ChatUI
    from kader.harness.ui import HarnessUI
    from kader.harness.yaml_harness import PlainUI

    for ui in (KaderApp, ChatUI, PlainUI):
        assert issubclass(ui, HarnessUI), ui.__name__


def test_no_ui_and_no_terminal_is_unanswered(monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    result = AskUserTool().execute(questions=["Which?"])
    assert "(unanswered)" in result


def test_sync_execute_with_no_ui_reads_stdin(monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda prompt="": "yes")
    assert AskUserTool().execute(questions=["Sure?"]) == "Q: Sure?\nA: yes"


async def test_sync_execute_inside_a_running_loop():
    result = AskUserTool(FakeUI(lines=["ok"])).execute(questions=["Sure?"])
    assert result == "Q: Sure?\nA: ok"


def test_choices_schema_describes_nested_arrays():
    schema = AskUserTool().schema.to_json_schema()
    assert schema["properties"]["choices"]["items"] == {
        "type": "array",
        "items": {"type": "string"},
    }
    assert schema["required"] == ["questions"]


class _OneQuestionProvider(BaseLLMProvider):
    """Calls ``ask_user`` once, then answers."""

    def __init__(self):
        super().__init__(model="mock-model")
        self.turn = 0

    def invoke(self, messages, config=None):
        self.turn += 1
        calls = None
        if self.turn == 1:
            calls = [
                {
                    "id": "call_1",
                    "function": {
                        "name": "ask_user",
                        "arguments": {"questions": ["Details?"]},
                    },
                }
            ]
        return LLMResponse(
            content="" if calls else "done",
            model="mock-model",
            usage=Usage(10, 10),
            tool_calls=calls,
        )

    async def ainvoke(self, messages, config=None):
        return self.invoke(messages, config)

    def stream(self, messages, config=None):
        raise NotImplementedError

    async def astream(self, messages, config=None):
        raise NotImplementedError

    def count_tokens(self, text):
        return 0

    def estimate_cost(self, usage):
        return 0


async def test_long_answer_reaches_the_model_intact_without_confirmation():
    answer = "\n".join(f"line {i}: keep every word of this" for i in range(500))

    def _no_confirmation(message):
        raise AssertionError("ask_user must not ask for y/n confirmation")

    agent = BaseAgent(
        name="asker",
        system_prompt="Sys",
        tools=[AskUserTool(FakeUI(lines=[answer]))],
        provider=_OneQuestionProvider(),
        interrupt_before_tool=True,
        tool_confirmation_callback=_no_confirmation,
        direct_execution_callback=lambda *args: None,
    )

    await agent.ainvoke("Go")

    stored = [
        m.message for m in agent.memory.get_messages() if m.message["role"] == "tool"
    ]
    assert stored[0]["content"] == f"Q: Details?\nA: {answer}"


def test_tool_call_validates_argument_types():
    tool = AskUserTool(FakeUI())
    result = tool.run(ToolCall(id="1", name="ask_user", arguments={"questions": "x"}))
    assert result.status == "error"

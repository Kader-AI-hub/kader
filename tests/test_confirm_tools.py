"""Tests for ``confirm_tools``: tools that ask although they normally run directly."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from kader.agent import BaseAgent
from kader.harness.settings import KaderSettings
from kader.harness.yaml_harness import HarnessConfigError, load_harness_config
from kader.providers.base import LLMResponse, Usage
from kader.tools.filesys import EditFileTool, ReadFileTool
from kader.workflows.planner_executor import PlannerExecutorWorkflow

ASK = ["edit_file", "write_file"]


def _response(content: str, tool: str | None = None, **arguments) -> LLMResponse:
    """A model response, with one call to *tool* when it is given."""
    calls = None
    if tool:
        function = {"name": tool, "arguments": arguments}
        calls = [{"id": "call_1", "type": "function", "function": function}]
    return LLMResponse(content=content, model="mock", usage=Usage(), tool_calls=calls)


def _run(folder: Path, is_async: bool, call: LLMResponse, approve: bool, **kwargs):
    """Let the model make one call; return the questions the user was asked."""
    responses = [call, _response("done"), _response("done")]
    provider = MagicMock()
    provider.invoke.side_effect = responses
    provider.ainvoke = AsyncMock(side_effect=responses)
    asked: list[str] = []

    def confirm(message: str):
        asked.append(message)
        return approve, None

    agent = BaseAgent(
        name="test",
        system_prompt="You are a test agent.",
        tools=[EditFileTool(base_path=folder), ReadFileTool(base_path=folder)],
        provider=provider,
        tool_confirmation_callback=confirm,
        **kwargs,
    )
    try:
        if is_async:
            asyncio.run(agent.ainvoke("go"))
        else:
            agent.invoke("go")
    except Exception as exc:  # a refusal ends the run
        assert type(exc).__name__ == "ToolExecutionRejected"
    return asked


@pytest.fixture
def notes(tmp_path: Path) -> Path:
    path = tmp_path / "notes.txt"
    path.write_text("old", encoding="utf-8")
    return path


EDIT = {"path": "notes.txt", "old_string": "old", "new_string": "new"}


@pytest.mark.parametrize("is_async", [False, True])
def test_edits_run_directly_by_default(notes, is_async):
    """Nothing changes for users who do not set confirm_tools."""
    asked = _run(notes.parent, is_async, _response("", "edit_file", **EDIT), False)

    assert asked == []
    assert notes.read_text(encoding="utf-8") == "new"


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("approve, content", [(True, "new"), (False, "old")])
def test_a_listed_tool_asks_and_the_answer_counts(notes, is_async, approve, content):
    """The user is asked once, and a no leaves the file as it was."""
    call = _response("", "edit_file", **EDIT)

    asked = _run(notes.parent, is_async, call, approve, confirm_tools=ASK)

    assert len(asked) == 1
    assert notes.read_text(encoding="utf-8") == content


def test_tools_that_are_not_listed_still_run_directly(notes):
    """Listing the edit tools does not make reading ask."""
    call = _response("", "read_file", path="notes.txt")

    assert _run(notes.parent, False, call, False, confirm_tools=ASK) == []


def test_nothing_asks_when_interruptions_are_off(notes):
    """interrupt_before_tool stays the main switch."""
    call = _response("", "edit_file", **EDIT)

    asked = _run(
        notes.parent, False, call, False, confirm_tools=ASK, interrupt_before_tool=False
    )

    assert asked == []
    assert notes.read_text(encoding="utf-8") == "new"


def test_workflow_gives_the_list_to_the_planner_and_its_sub_agents(tmp_path):
    """Every agent that can touch files gets the list."""
    folder = tmp_path / "subagents"
    folder.mkdir()
    (folder / "writer.yaml").write_text(
        "name: writer\nobjective: write\nsystem_prompt: Write.\ntools: [edit_file]\n",
        encoding="utf-8",
    )

    workflow = PlannerExecutorWorkflow(
        name="test",
        provider=MagicMock(),
        subagents_dirs=[folder],
        confirm_tools=ASK,
    )

    registry = workflow.planner._tool_registry
    assert workflow.planner.confirm_tools == set(ASK)
    for name in ("executor", "writer"):
        assert registry.get(name)._confirm_tools == ASK
    worker = registry.get("writer")._build_agent(MagicMock(tools=[]), "prompt", None)
    assert worker.confirm_tools == set(ASK)


@pytest.mark.parametrize(
    "value, expected",
    [
        (ASK, ASK),
        ("edit_file", ["edit_file"]),
        (["edit_file", 3, ""], ["edit_file"]),
        (True, []),
        (None, []),
    ],
)
def test_settings_value_is_cleaned(value, expected):
    """A bad value never breaks startup."""
    assert KaderSettings.from_dict({"confirm_tools": value}).confirm_tools == expected


def test_settings_round_trip():
    """The list is written back as it was read."""
    settings = KaderSettings(confirm_tools=ASK)

    assert KaderSettings.from_dict(settings.to_dict()).confirm_tools == ASK
    assert KaderSettings().confirm_tools == []


def test_harness_yaml_accepts_the_list(tmp_path):
    """The key works in a harness file, and a wrong type is reported."""
    path = tmp_path / "harness.yaml"
    path.write_text("confirm_tools: [edit_file]\n", encoding="utf-8")
    assert load_harness_config(path).confirm_tools == ["edit_file"]

    path.write_text("confirm_tools: edit_file\n", encoding="utf-8")
    with pytest.raises(HarnessConfigError, match="confirm_tools"):
        load_harness_config(path)

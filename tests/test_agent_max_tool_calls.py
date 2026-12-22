"""Tests for the tool-call budget of an agent run (issue #151).

``max_tool_calls`` bounds how many tool calls one ``invoke``/``ainvoke`` may
execute. A call over the budget must not run, must still get a tool result, and
must end the run with a summary. The value is resolved like ``max_turns``.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml

from kader.agent import DEFAULT_MAX_TOOL_CALLS, BaseAgent, PlanningAgent, ReActAgent
from kader.harness.settings import KaderSettings
from kader.harness.yaml_harness import HarnessConfigError, load_harness_config
from kader.providers.base import LLMResponse, Usage
from kader.tools import BaseTool, ParameterSchema
from kader.tools.agent import AgentTool
from kader.workflows.planner_executor import PlannerExecutorWorkflow
from kader.workflows.subagents import SubagentLoader


class CountTool(BaseTool):
    """Tool that counts its executions."""

    def __init__(self) -> None:
        super().__init__(
            name="count_tool",
            description="Counts",
            parameters=[ParameterSchema(name="n", type="string", description="n")],
        )
        self.runs = 0

    def execute(self, n: str) -> str:
        self.runs += 1
        return n

    async def aexecute(self, n: str) -> str:
        return self.execute(n)

    def get_interruption_message(self, **kwargs: Any) -> str:
        return "execute count_tool"


def _calls(count: int, turn: str = "a") -> LLMResponse:
    """A model response asking for *count* tool calls."""
    calls = [
        {
            "id": f"{turn}{i}",
            "type": "function",
            "function": {"name": "count_tool", "arguments": {"n": str(i)}},
        }
        for i in range(count)
    ]
    return LLMResponse(content="", model="mock", usage=Usage(), tool_calls=calls)


def _text(content: str) -> LLMResponse:
    return LLMResponse(content=content, model="mock", usage=Usage())


def _agent(responses: list, **kwargs) -> tuple[BaseAgent, CountTool, MagicMock]:
    """An agent whose provider gives *responses*, whichever way it is called."""
    provider = MagicMock()
    provider.invoke.side_effect = responses
    provider.ainvoke = AsyncMock(side_effect=responses)
    provider.estimate_cost.return_value = MagicMock(total_cost=0.0)
    tool = CountTool()
    kwargs.setdefault("interrupt_before_tool", False)
    agent = BaseAgent(
        name="test",
        system_prompt="You are a test agent.",
        tools=[tool],
        provider=provider,
        **kwargs,
    )
    return agent, tool, provider


def _invoke(agent: BaseAgent, is_async: bool) -> LLMResponse:
    return asyncio.run(agent.ainvoke("go")) if is_async else agent.invoke("go")


def _history(agent: BaseAgent) -> list[dict[str, Any]]:
    return [m.message for m in agent.memory.get_messages()]


both_ways = pytest.mark.parametrize("is_async", [False, True])


@both_ways
def test_calls_over_the_budget_do_not_run(is_async):
    """The batch is cut at the budget and the run ends with the summary."""
    agent, tool, provider = _agent(
        [_calls(2, "a"), _calls(3, "b"), _text("summary")], max_tool_calls=3
    )

    answer = _invoke(agent, is_async)

    assert tool.runs == 3
    assert answer.content == "summary"
    results = {
        m["tool_call_id"]: m["content"] for m in _history(agent) if m["role"] == "tool"
    }
    refusal = (
        "Tool budget exhausted (3 of 3 used) — summarize current progress and finish."
    )
    # Every call has a result, or providers reject the conversation on resume
    assert results == {"a0": "0", "a1": "1", "b0": "0", "b1": refusal, "b2": refusal}
    calls = provider.ainvoke if is_async else provider.invoke
    assert calls.call_count == 3


@both_ways
def test_the_summary_request_names_the_tool_call_limit(is_async):
    """The model is told which limit was reached."""
    agent, _, _ = _agent([_calls(2), _text("summary")], max_tool_calls=1)

    _invoke(agent, is_async)

    last_user = [m for m in _history(agent) if m["role"] == "user"][-1]["content"]
    assert "maximum number of tool calls allowed for this run (1)" in last_user


@both_ways
def test_using_exactly_the_budget_is_not_a_breach(is_async):
    """The model may still answer by itself after its last allowed call."""
    agent, tool, _ = _agent([_calls(2), _text("my answer")], max_tool_calls=2)

    answer = _invoke(agent, is_async)

    assert (tool.runs, answer.content) == (2, "my answer")
    assert len([m for m in _history(agent) if m["role"] == "user"]) == 1


@both_ways
def test_every_run_starts_with_a_full_budget(is_async):
    """The count belongs to a run, not to the agent."""
    agent, tool, _ = _agent(
        [_calls(3), _text("s1"), _calls(2), _text("answer")], max_tool_calls=2
    )

    assert _invoke(agent, is_async).content == "s1"
    assert _invoke(agent, is_async).content == "answer"
    assert tool.runs == 4


def test_agents_do_not_share_the_count():
    """Two agents each have their own budget."""
    first, _, _ = _agent([_calls(2), _text("s")], max_tool_calls=1)
    second, tool, _ = _agent([_calls(1), _text("answer")], max_tool_calls=1)

    first.invoke("go")

    assert second.invoke("go").content == "answer"
    assert tool.runs == 1


def test_the_user_is_not_asked_about_a_call_that_cannot_run():
    """The budget is checked before the confirmation."""
    asked = []

    def confirm(message):
        asked.append(message)
        return True, None

    agent, _, _ = _agent(
        [_calls(3), _text("summary")],
        max_tool_calls=1,
        interrupt_before_tool=True,
        tool_confirmation_callback=confirm,
    )
    agent.invoke("go")

    assert len(asked) == 1


@both_ways
def test_a_failed_summary_request_still_gives_an_answer(is_async):
    """The fallback text names the tool-call limit."""
    agent, _, _ = _agent(
        [_calls(2), RuntimeError("down")], max_tool_calls=1, retry_attempts=1
    )

    answer = _invoke(agent, is_async)

    assert "maximum number of tool calls (1)" in answer.content


@both_ways
def test_the_session_can_be_resumed_after_a_breach(is_async, tmp_path, monkeypatch):
    """A stopped run is saved whole and a new agent continues from it."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    agent, _, _ = _agent(
        [_calls(2), _text("summary")], max_tool_calls=1, use_persistence=True
    )
    _invoke(agent, is_async)

    resumed, _, _ = _agent([_text("continued")], session_id=agent.session_id)

    assert _history(resumed)[-1]["content"] == "summary"
    assert resumed.invoke("continue").content == "continued"


@pytest.mark.parametrize("bad", [0, -1, True, 2.5, "many", None])
def test_bad_values_are_rejected_in_code(bad):
    """The error names the setting."""
    with pytest.raises(ValueError, match="max_tool_calls"):
        _agent([], max_tool_calls=bad)


def test_the_default_reaches_every_agent_type():
    """Agents built in code get the default, or the value they are given."""
    for cls in (ReActAgent, PlanningAgent):
        common = {"name": "a", "system_prompt": "p", "provider": MagicMock()}
        agent = cls(tools=[CountTool()], **common)
        assert agent.max_tool_calls == DEFAULT_MAX_TOOL_CALLS == 50
        agent = cls(tools=[CountTool()], max_tool_calls=7, **common)
        assert agent.max_tool_calls == 7


def _worker_budget(tool: AgentTool) -> int:
    return tool._build_agent(MagicMock(tools=[]), "prompt", None).max_tool_calls


@pytest.mark.parametrize("harness_value, inherited", [(30, 30), (None, 50)])
def test_sub_agent_yaml_wins_over_the_workflow(tmp_path, harness_value, inherited):
    """Sub-agent YAML, then the workflow value, then the default."""
    for name, extra in (("own", {"max_tool_calls": 5}), ("plain", {})):
        config = {"name": name, "objective": "o", "system_prompt": "p", **extra}
        (tmp_path / f"{name}.yaml").write_text(yaml.dump(config), encoding="utf-8")

    workflow = PlannerExecutorWorkflow(
        name="test",
        provider=MagicMock(),
        subagents_dirs=[tmp_path],
        max_tool_calls=harness_value,
    )

    registry = workflow.planner._tool_registry
    assert workflow.planner.max_tool_calls == inherited
    assert _worker_budget(registry.get("executor")) == inherited
    assert _worker_budget(registry.get("plain")) == inherited
    assert _worker_budget(registry.get("own")) == 5


def test_a_bad_sub_agent_value_is_ignored(tmp_path):
    """One bad budget does not drop the other."""
    config = {
        "name": "s",
        "objective": "o",
        "system_prompt": "p",
        "max_turns": 4,
        "max_tool_calls": "lots",
    }
    (tmp_path / "s.yaml").write_text(yaml.dump(config), encoding="utf-8")

    loaded = SubagentLoader([tmp_path]).list_subagents()[0]

    assert (loaded.max_turns, loaded.max_tool_calls) == (4, None)


@pytest.mark.parametrize("value, expected", [(80, 80), ("80", 80), (0, 50), (True, 50)])
def test_settings_value(value, expected):
    """settings.json is coerced like max_turns, and written back."""
    settings = KaderSettings.from_dict({"max_tool_calls": value})

    assert settings.max_tool_calls == expected
    assert settings.to_dict()["max_tool_calls"] == expected


def test_harness_yaml_value(tmp_path):
    """The key works in a harness file, and a bad value is reported."""
    path = tmp_path / "harness.yaml"
    path.write_text("max_tool_calls: 12\n", encoding="utf-8")
    assert load_harness_config(path).max_tool_calls == 12

    path.write_text("max_tool_calls: 0\n", encoding="utf-8")
    with pytest.raises(HarnessConfigError, match="max_tool_calls"):
        load_harness_config(path)

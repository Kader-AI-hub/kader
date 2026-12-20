"""Tests for the agent turn budget and its exhaustion behaviour (issue #150).

The tool loop in ``BaseAgent.invoke``/``ainvoke`` is bounded by ``max_turns``.
Running out of turns must never return ``None``: the agent injects a wrap-up
request, gets a summary of the work done and persists it. The budget itself
must be configurable through the constructor chain, sub-agent YAML,
settings.json and harness YAML — harness YAML wins over settings.json, and a
sub-agent's own YAML wins for that sub-agent only.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, AsyncIterator, Iterator, List

import pytest
import yaml
from loguru import logger as loguru_logger

# Add project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from kader.agent import DEFAULT_MAX_TURNS, BaseAgent, PlanningAgent, ReActAgent
from kader.providers.base import (
    BaseLLMProvider,
    CostInfo,
    LLMResponse,
    Message,
    ModelConfig,
    StreamChunk,
    Usage,
)
from kader.tools import BaseTool, ParameterSchema
from kader.tools.agent import AgentTool
from kader.workflows.planner_executor import PlannerExecutorWorkflow
from kader.workflows.subagents import SubagentConfig, SubagentLoader

# A scripted tool call and a scripted final answer.
TOOL_CALL = 'TOOL_CALL:echo_tool:{"text": "again"}'
SUMMARY = (
    "Summary: two tool calls done. Maximum turn limit reached; "
    "continue the task if the plan is not complete."
)

#: The instruction the agent injects when the budget runs out.
INSTRUCTION_MARKER = "maximum number of turns"


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class EchoTool(BaseTool):
    """Minimal tool that records how often it ran."""

    def __init__(self) -> None:
        super().__init__(
            name="echo_tool",
            description="Echoes back the input",
            parameters=[
                ParameterSchema(name="text", type="string", description="Text to echo")
            ],
        )
        self.executions = 0

    def execute(self, text: str) -> str:
        self.executions += 1
        return f"Echo: {text}"

    async def aexecute(self, text: str) -> str:
        self.executions += 1
        return f"Echo: {text}"

    def get_interruption_message(self, **kwargs: Any) -> str:
        return "execute echo_tool"


class ScriptedProvider(BaseLLMProvider):
    """Provider returning scripted responses, repeating the last one.

    ``TOOL_CALL:tool:json`` scripts a tool call (the same convention as the
    mock in ``test_base_agent``). ``fail_from`` makes every call from that
    index raise, so the wrap-up request can be made to fail.
    """

    def __init__(self, responses: List[str], fail_from: int | None = None) -> None:
        super().__init__(model="mock-model")
        self.responses = list(responses)
        self.fail_from = fail_from
        self.calls: list[list[Message]] = []
        self.configs: list[ModelConfig | None] = []
        self._index = 0

    def _next_content(self) -> str:
        index = self._index
        self._index += 1
        if self.fail_from is not None and index >= self.fail_from:
            raise RuntimeError("provider unavailable")
        if index < len(self.responses):
            return self.responses[index]
        return self.responses[-1]

    def invoke(
        self, messages: list[Message], config: ModelConfig | None = None
    ) -> LLMResponse:
        self.calls.append(messages)
        self.configs.append(config)
        content = self._next_content()

        tool_calls = None
        if content.startswith("TOOL_CALL:"):
            _, tool_name, json_args = content.split(":", 2)
            tool_calls = [
                {
                    "id": f"call_{len(self.calls)}",
                    "function": {
                        "name": tool_name.strip(),
                        "arguments": json.loads(json_args),
                    },
                }
            ]
            content = ""

        return LLMResponse(
            content=content,
            model="mock-model",
            usage=Usage(10, 10),
            tool_calls=tool_calls,
        )

    async def ainvoke(
        self, messages: list[Message], config: ModelConfig | None = None
    ) -> LLMResponse:
        return self.invoke(messages, config)

    def stream(
        self, messages: list[Message], config: ModelConfig | None = None
    ) -> Iterator[StreamChunk]:
        self.calls.append(messages)
        self.configs.append(config)
        content = self._next_content()
        yield StreamChunk(
            content=content, delta=content, finish_reason="stop", usage=Usage(10, 10)
        )

    async def astream(
        self, messages: list[Message], config: ModelConfig | None = None
    ) -> AsyncIterator[StreamChunk]:
        self.calls.append(messages)
        self.configs.append(config)
        content = self._next_content()
        yield StreamChunk(
            content=content, delta=content, finish_reason="stop", usage=Usage(10, 10)
        )

    def count_tokens(self, text: str) -> int:
        return 0

    def estimate_cost(self, usage: Usage) -> CostInfo:
        return CostInfo()


def _build_agent(provider: ScriptedProvider, **kwargs: Any) -> BaseAgent:
    """Build a BaseAgent that never asks for tool confirmation."""
    kwargs.setdefault("system_prompt", "Sys")
    kwargs.setdefault("retry_attempts", 1)
    kwargs.setdefault("interrupt_before_tool", False)
    return BaseAgent(name="turns", provider=provider, **kwargs)


def _capture_warnings() -> tuple[list[str], Any]:
    """Collect loguru WARNING records; returns (records, sink id)."""
    records: list[str] = []
    sink_id = loguru_logger.add(
        lambda message: records.append(str(message)), level="WARNING"
    )
    return records, sink_id


# ---------------------------------------------------------------------------
# Constructor: default, validation, propagation
# ---------------------------------------------------------------------------


def test_default_max_turns_is_ten() -> None:
    provider = ScriptedProvider(["hi"])

    assert BaseAgent(name="a", system_prompt="Sys", provider=provider).max_turns == 10
    assert DEFAULT_MAX_TURNS == 10
    assert (
        ReActAgent(name="r", tools=[], system_prompt="Sys", provider=provider).max_turns
        == DEFAULT_MAX_TURNS
    )
    assert (
        PlanningAgent(
            name="p", tools=[], system_prompt="Sys", provider=provider
        ).max_turns
        == DEFAULT_MAX_TURNS
    )


@pytest.mark.parametrize("bad", [0, -3, "abc", None, 2.5])
def test_invalid_max_turns_is_rejected(bad: Any) -> None:
    provider = ScriptedProvider(["hi"])
    with pytest.raises(ValueError, match="max_turns"):
        BaseAgent(name="a", system_prompt="Sys", provider=provider, max_turns=bad)


def test_custom_max_turns_is_kept() -> None:
    provider = ScriptedProvider(["hi"])
    agent = BaseAgent(
        name="a", system_prompt="Sys", provider=provider, max_turns=3, tools=[]
    )
    assert agent.max_turns == 3


def test_subclass_agents_pass_max_turns_through() -> None:
    provider = ScriptedProvider(["hi"])
    react = ReActAgent(
        name="r", tools=[], system_prompt="Sys", provider=provider, max_turns=7
    )
    planner = PlanningAgent(
        name="p", tools=[], system_prompt="Sys", provider=provider, max_turns=9
    )

    assert react.max_turns == 7
    assert planner.max_turns == 9


# ---------------------------------------------------------------------------
# Exhaustion: sync
# ---------------------------------------------------------------------------


def test_invoke_exhaustion_returns_summary_not_none() -> None:
    provider = ScriptedProvider([TOOL_CALL, TOOL_CALL, SUMMARY])
    tool = EchoTool()
    agent = _build_agent(provider, tools=[tool], max_turns=2)

    response = agent.invoke("Do the work")

    assert response is not None
    assert response.content == SUMMARY
    # Two loop turns plus exactly one tool-free wrap-up request.
    assert len(provider.calls) == 3
    assert tool.executions == 2


def test_invoke_default_budget_is_ten() -> None:
    provider = ScriptedProvider([TOOL_CALL] * 10 + [SUMMARY])
    agent = _build_agent(provider, tools=[EchoTool()])

    response = agent.invoke("Keep going")

    assert response is not None
    assert response.content == SUMMARY
    # Ten loop turns plus the wrap-up request.
    assert len(provider.calls) == DEFAULT_MAX_TURNS + 1


def test_invoke_stops_at_small_budget() -> None:
    provider = ScriptedProvider([TOOL_CALL, "final answer"])
    agent = _build_agent(provider, tools=[EchoTool()], max_turns=1)

    response = agent.invoke("One turn only")

    assert response is not None
    assert response.content == "final answer"
    assert len(provider.calls) == 2


def test_wrap_up_request_withholds_tools() -> None:
    provider = ScriptedProvider([TOOL_CALL, TOOL_CALL, SUMMARY])
    agent = _build_agent(provider, tools=[EchoTool()], max_turns=2)

    agent.invoke("Do the work")

    loop_config = provider.configs[0]
    wrap_up_config = provider.configs[-1]
    assert loop_config is not None and loop_config.tools
    assert wrap_up_config is not None
    assert wrap_up_config.tools is None
    assert wrap_up_config.tool_choice is None


def test_injected_instruction_and_closing_message_are_persisted() -> None:
    provider = ScriptedProvider([TOOL_CALL, TOOL_CALL, SUMMARY])
    agent = _build_agent(provider, tools=[EchoTool()], max_turns=2)

    agent.invoke("Do the work")

    messages = agent.memory.get_messages()
    contents = [str(getattr(m, "content", "")) for m in messages]
    # The instruction is injected, and the run ends with an assistant answer.
    assert any(INSTRUCTION_MARKER in c for c in contents)
    assert any("Do not call any tools" in c for c in contents)
    assert messages[-1].role == "assistant"
    assert messages[-1].content == SUMMARY

    # The wrap-up request itself carries the instruction to the model.
    last_call = provider.calls[-1]
    assert any(INSTRUCTION_MARKER in str(getattr(m, "content", "")) for m in last_call)


def test_exhaustion_logs_a_warning() -> None:
    provider = ScriptedProvider([TOOL_CALL, TOOL_CALL, SUMMARY])
    agent = _build_agent(provider, tools=[EchoTool()], max_turns=2)

    records, sink_id = _capture_warnings()
    try:
        agent.invoke("Do the work")
    finally:
        loguru_logger.remove(sink_id)

    assert any("maximum number of turns" in record for record in records)
    assert any("turns (2)" in record for record in records)


def test_wrap_up_response_with_only_tool_calls_is_neutralised() -> None:
    # The model ignores "no tools" and returns a third tool call.
    provider = ScriptedProvider([TOOL_CALL, TOOL_CALL, TOOL_CALL])
    tool = EchoTool()
    agent = _build_agent(provider, tools=[tool], max_turns=2)

    response = agent.invoke("Do the work")

    assert response is not None
    # Never handed to the caller as a pending tool call, and never executed.
    assert response.tool_calls is None
    assert response.content  # still a usable answer for the caller
    assert tool.executions == 2

    # The session stays resumable: every tool call has a tool result.
    messages = agent.memory.get_messages()
    assert messages[-1].role == "tool"
    assert "turn limit" in messages[-1].content


def test_wrap_up_failure_still_returns_a_response() -> None:
    provider = ScriptedProvider([TOOL_CALL, TOOL_CALL], fail_from=2)
    agent = _build_agent(provider, tools=[EchoTool()], max_turns=2)

    response = agent.invoke("Do the work")

    assert response is not None
    assert "maximum number of turns" in response.content
    assert "continue the task" in response.content
    # The failure message is persisted as a closing assistant message too.
    messages = agent.memory.get_messages()
    assert messages[-1].role == "assistant"
    assert messages[-1].content == response.content


# ---------------------------------------------------------------------------
# Exhaustion: async
# ---------------------------------------------------------------------------


async def test_ainvoke_exhaustion_returns_summary_not_none() -> None:
    provider = ScriptedProvider([TOOL_CALL, TOOL_CALL, SUMMARY])
    tool = EchoTool()
    agent = _build_agent(provider, tools=[tool], max_turns=2)

    response = await agent.ainvoke("Do the work")

    assert response is not None
    assert response.content == SUMMARY
    assert len(provider.calls) == 3
    assert tool.executions == 2


async def test_ainvoke_wrap_up_failure_returns_fallback() -> None:
    provider = ScriptedProvider([TOOL_CALL, TOOL_CALL], fail_from=2)
    agent = _build_agent(provider, tools=[EchoTool()], max_turns=2)

    response = await agent.ainvoke("Do the work")

    assert response is not None
    assert "maximum number of turns" in response.content


async def test_ainvoke_normal_completion_is_unchanged() -> None:
    provider = ScriptedProvider([TOOL_CALL, "all done"])
    agent = _build_agent(provider, tools=[EchoTool()], max_turns=5)

    response = await agent.ainvoke("Quick task")

    assert response is not None
    assert response.content == "all done"
    assert len(provider.calls) == 2


# ---------------------------------------------------------------------------
# Persistence on exhaustion
# ---------------------------------------------------------------------------


def test_exhaustion_saves_a_resumable_session() -> None:
    provider = ScriptedProvider([TOOL_CALL, TOOL_CALL, SUMMARY])
    agent = _build_agent(
        provider,
        tools=[EchoTool()],
        max_turns=2,
        use_persistence=True,
    )
    agent.invoke("Do the work")

    saved = agent.session_manager.load_conversation(agent.session_id)
    assert saved, "exhausted run must be persisted"
    # Ends on a final assistant answer, not on dangling tool results.
    assert saved[-1]["role"] == "assistant"
    assert saved[-1]["content"] == SUMMARY
    # The injected instruction is part of the persisted state.
    assert any(
        INSTRUCTION_MARKER in str(message.get("content", "")) for message in saved
    )
    # Every tool call is paired with a tool result (providers reject
    # assistant messages with unanswered tool calls on resume).
    pending: list[str] = []
    answered: set[str] = set()
    for message in saved:
        if message.get("role") == "assistant":
            pending = [call.get("id", "") for call in (message.get("tool_calls") or [])]
        elif message.get("role") == "tool":
            answered.add(message.get("tool_call_id", ""))
    assert set(pending) <= answered


# ---------------------------------------------------------------------------
# AgentTool: the sub-agent worker inherits the budget
# ---------------------------------------------------------------------------


def test_agent_tool_builds_worker_with_max_turns() -> None:
    from kader.tools import ToolRegistry

    provider = ScriptedProvider(["hi"])
    tool = AgentTool(name="worker", provider=provider, max_turns=4)

    agent = tool._build_agent(ToolRegistry(), "prompt")
    assert agent.max_turns == 4


def test_agent_tool_worker_defaults_to_default_max_turns() -> None:
    from kader.tools import ToolRegistry

    provider = ScriptedProvider(["hi"])
    tool = AgentTool(name="worker", provider=provider)

    agent = tool._build_agent(ToolRegistry(), "prompt")
    assert agent.max_turns == DEFAULT_MAX_TURNS


def test_from_subagent_config_passes_max_turns() -> None:
    provider = ScriptedProvider(["hi"])
    tool = AgentTool.from_subagent_config(
        name="reviewer",
        objective="Review code",
        system_prompt="You review code.",
        tool_names=[],
        provider=provider,
        max_turns=6,
    )
    assert tool._max_turns == 6

    default_tool = AgentTool.from_subagent_config(
        name="reviewer",
        objective="Review code",
        system_prompt="You review code.",
        tool_names=[],
        provider=provider,
    )
    assert default_tool._max_turns is None


def test_agent_tool_execute_surfaces_exhaustion_summary(tmp_path: Path) -> None:
    """The checkpoint returned to the planner carries the exhaustion answer."""
    from unittest.mock import patch

    provider = ScriptedProvider([TOOL_CALL, TOOL_CALL, SUMMARY])
    checkpoint = tmp_path / "checkpoint.md"
    checkpoint.write_text("checkpoint text", encoding="utf-8")

    tool = AgentTool(
        name="worker",
        provider=provider,
        interrupt_before_tool=False,
        max_turns=2,
        custom_tools=[EchoTool()],
        restrict_tools=True,
    )

    with (
        patch("kader.tools.agent.Checkpointer") as checkpointer,
        patch("kader.tools.agent.ContextAggregator"),
    ):
        checkpointer.return_value.generate_checkpoint.return_value = str(checkpoint)
        result = tool.execute(task="Do the work", context="context")

    assert SUMMARY in result
    assert result.strip().endswith(SUMMARY)


# ---------------------------------------------------------------------------
# Sub-agent YAML
# ---------------------------------------------------------------------------


def test_subagent_yaml_max_turns(tmp_path: Path) -> None:
    (tmp_path / "reviewer.yaml").write_text(
        yaml.dump(
            {
                "name": "reviewer",
                "objective": "Review code",
                "system_prompt": "You review code.",
                "max_turns": 4,
            }
        ),
        encoding="utf-8",
    )
    loader = SubagentLoader(subagents_dirs=[tmp_path])

    config = loader.load_subagent("reviewer")
    assert config is not None
    assert config.max_turns == 4


def test_subagent_yaml_without_max_turns_inherits(tmp_path: Path) -> None:
    (tmp_path / "reviewer.yaml").write_text(
        yaml.dump(
            {
                "name": "reviewer",
                "objective": "Review code",
                "system_prompt": "You review code.",
            }
        ),
        encoding="utf-8",
    )
    loader = SubagentLoader(subagents_dirs=[tmp_path])

    config = loader.load_subagent("reviewer")
    assert config is not None
    assert config.max_turns is None


@pytest.mark.parametrize("bad", [0, -1, "many", True, 2.5])
def test_subagent_yaml_invalid_max_turns_is_ignored(tmp_path: Path, bad: Any) -> None:
    (tmp_path / "reviewer.yaml").write_text(
        yaml.dump(
            {
                "name": "reviewer",
                "objective": "Review code",
                "system_prompt": "You review code.",
                "max_turns": bad,
            }
        ),
        encoding="utf-8",
    )
    loader = SubagentLoader(subagents_dirs=[tmp_path])

    config = loader.load_subagent("reviewer")
    assert config is not None
    assert config.max_turns is None


# ---------------------------------------------------------------------------
# Workflow: planner + sub-agent resolution
# ---------------------------------------------------------------------------


def test_workflow_max_turns_reaches_planner_and_subagents() -> None:
    configs = [
        SubagentConfig(
            name="reviewer",
            objective="Review code",
            system_prompt="You review code.",
            max_turns=7,
        ),
        SubagentConfig(
            name="builder",
            objective="Build things",
            system_prompt="You build things.",
        ),
    ]

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            "kader.workflows.planner_executor.load_subagents_from_settings",
            lambda **kwargs: configs,
        )
        workflow = PlannerExecutorWorkflow(
            name="budget",
            interrupt_before_tool=False,
            use_persistence=False,
            max_turns=5,
        )

    assert workflow.planner.max_turns == 5

    tools = workflow.planner.tools_map
    # The built-in executor follows the workflow budget.
    assert tools["executor"]._max_turns == 5
    # A sub-agent's own YAML wins for that sub-agent only...
    assert tools["reviewer"]._max_turns == 7
    # ...while one without it inherits the workflow budget.
    assert tools["builder"]._max_turns == 5


def test_workflow_defaults_to_agent_default_when_unset() -> None:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            "kader.workflows.planner_executor.load_subagents_from_settings",
            lambda **kwargs: [],
        )
        workflow = PlannerExecutorWorkflow(
            name="budget_default",
            interrupt_before_tool=False,
            use_persistence=False,
        )

    assert workflow.max_turns is None
    assert workflow.planner.max_turns == DEFAULT_MAX_TURNS
    assert workflow.planner.tools_map["executor"]._max_turns is None


class _StubPlanner:
    """Planner stand-in whose invoke returns None (a regression guard)."""

    provider = None

    def invoke(self, task: Any) -> None:
        return None

    async def ainvoke(self, task: Any) -> None:
        return None


def test_workflow_run_never_returns_literal_none() -> None:
    workflow = PlannerExecutorWorkflow(
        name="no_answer", interrupt_before_tool=False, use_persistence=False
    )
    workflow._planner = _StubPlanner()

    result = workflow.run("Do something")

    assert result != "None"
    assert "no response" in result


async def test_workflow_arun_never_returns_literal_none() -> None:
    workflow = PlannerExecutorWorkflow(
        name="no_answer_async", interrupt_before_tool=False, use_persistence=False
    )
    workflow._planner = _StubPlanner()

    result = await workflow.arun("Do something")

    assert result != "None"
    assert "no response" in result


def test_workflow_run_returns_exhaustion_summary() -> None:
    """End to end: an exhausted planner yields the summary, never None."""
    provider = ScriptedProvider([TOOL_CALL, TOOL_CALL, SUMMARY])
    workflow = PlannerExecutorWorkflow(
        name="exhausted",
        provider=provider,
        interrupt_before_tool=False,
        use_persistence=False,
        max_turns=2,
    )

    # The scripted tool calls name a tool the planner does not have; stand in
    # for the registry so the loop keeps running.
    def _fake_process(response: LLMResponse) -> list[Message]:
        return [
            Message.tool(tool_call_id=call.get("id", ""), content="ok")
            for call in (response.tool_calls or [])
        ]

    workflow._planner._process_tool_calls = _fake_process

    result = workflow.run("Do the work")

    assert result == SUMMARY
    assert len(provider.calls) == 3


# ---------------------------------------------------------------------------
# settings.json
# ---------------------------------------------------------------------------


def test_settings_max_turns_defaults_and_roundtrip() -> None:
    from kader.harness.settings import KaderSettings

    assert KaderSettings().max_turns == 10

    settings = KaderSettings(max_turns=25)
    data = settings.to_dict()
    assert data["max_turns"] == 25

    restored = KaderSettings.from_dict(data)
    assert restored.max_turns == 25


def test_settings_invalid_max_turns_keeps_default() -> None:
    from kader.harness.settings import KaderSettings

    for bad in [0, -1, "many", True, None, 2.5]:
        restored = KaderSettings.from_dict({"max_turns": bad})
        assert restored.max_turns == 10, bad


def test_settings_rejects_invalid_max_turns_in_code() -> None:
    from kader.harness.settings import KaderSettings

    with pytest.raises(ValueError, match="max_turns"):
        KaderSettings(max_turns=0)


def test_settings_file_roundtrip(tmp_path: Path) -> None:
    from kader.harness.settings import KaderSettings, load_settings, save_settings

    path = tmp_path / "settings.json"
    save_settings(KaderSettings(max_turns=17), path)

    loaded = load_settings(path)
    assert loaded.max_turns == 17


# ---------------------------------------------------------------------------
# Harness: harness value wins over settings.json
# ---------------------------------------------------------------------------


class _FakeWorkflow:
    session_id = "test-session"


def _fake_create_workflow(self: Any, model: str, session_id=None):
    return _FakeWorkflow()


def _write_settings_max_turns(value: int) -> None:
    from kader.harness.settings import load_settings, save_settings

    settings = load_settings()
    settings.max_turns = value
    save_settings(settings)


def test_harness_takes_max_turns_from_settings(monkeypatch) -> None:
    from kader.harness import BaseHarness

    class PlainHarness(BaseHarness):
        name = "plain_turns"
        valid_agent_ids: set[str] = set()

    monkeypatch.setattr(BaseHarness, "_create_workflow", _fake_create_workflow)
    _write_settings_max_turns(8)

    assert PlainHarness().max_turns == 8


def test_harness_max_turns_beats_settings(monkeypatch) -> None:
    from kader.harness import BaseHarness

    class DeclaredHarness(BaseHarness):
        name = "declared_turns"
        valid_agent_ids: set[str] = set()
        max_turns = 3

    monkeypatch.setattr(BaseHarness, "_create_workflow", _fake_create_workflow)
    _write_settings_max_turns(8)

    assert DeclaredHarness().max_turns == 3


# ---------------------------------------------------------------------------
# Harness YAML: wins over settings.json
# ---------------------------------------------------------------------------


def _write_harness_yaml(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "harness.yaml"
    path.write_text(body, encoding="utf-8")
    return path


def test_yaml_harness_loads_max_turns(tmp_path: Path) -> None:
    from kader.harness import load_harness_config

    path = _write_harness_yaml(tmp_path, "name: turns\nmax_turns: 6\n")
    config = load_harness_config(path)

    assert config.max_turns == 6


@pytest.mark.parametrize("bad", ["0", "-1", "many", "true"])
def test_yaml_harness_rejects_invalid_max_turns(tmp_path: Path, bad: str) -> None:
    from kader.harness import HarnessConfigError, load_harness_config

    path = _write_harness_yaml(tmp_path, f"name: turns\nmax_turns: {bad}\n")
    with pytest.raises(HarnessConfigError, match="max_turns"):
        load_harness_config(path)


def test_yaml_harness_max_turns_wins_over_settings(tmp_path: Path, monkeypatch) -> None:
    from kader.harness import YamlHarness, load_harness_config
    from kader.harness.base import BaseHarness

    class _StubWorkflow:
        session_id = "stub-session"

    monkeypatch.setattr(
        BaseHarness,
        "_create_workflow",
        lambda self, model_name, session_id=None: _StubWorkflow(),
    )
    _write_settings_max_turns(8)

    config = load_harness_config(
        _write_harness_yaml(tmp_path, "name: turns\nmax_turns: 3\n")
    )
    harness = YamlHarness(config)

    assert harness.max_turns == 3

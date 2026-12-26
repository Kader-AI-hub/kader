"""Tests for the datetime custom tool and its sub-agent (example harness)."""

from __future__ import annotations

import sys
import textwrap
from datetime import timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfoNotFoundError

from kader.harness.settings import load_settings
from kader.harness.tools import load_tools_from_settings
from kader.tools.agent import AgentTool
from kader.workflows.subagents import SubagentLoader, load_subagents_from_settings

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "harness_yaml"
PROJECT_KADER = EXAMPLE / ".kader"


def _skip_if_missing() -> None:
    if not (PROJECT_KADER / "subagents").exists():
        import pytest

        pytest.skip("example not present")


def _example_tool():
    """Load the project tools of the example the way a harness does.

    Returns ``(datetime_tool, planner, executor, subagent_only)``.
    """
    planner, executor, subagent_only = load_tools_from_settings(
        load_settings(), project_kader_dir=PROJECT_KADER
    )
    tool = next((t for t in subagent_only if t.name == "datetime_tool"), None)
    assert tool is not None, "datetime_tool not loaded from the example project"
    return tool, planner, executor, subagent_only


# ── The tool itself ───────────────────────────────────────────────────


def test_datetime_tool_is_subagent_only() -> None:
    """agent.json targets the datetime sub-agent: planner/executors don't get it."""
    _skip_if_missing()
    _, planner, executor, subagent_only = _example_tool()

    assert "datetime_tool" not in [t.name for t in planner]
    assert "datetime_tool" not in [t.name for t in executor]
    assert "datetime_tool" in [t.name for t in subagent_only]


def test_datetime_tool_executes(monkeypatch) -> None:
    _skip_if_missing()
    tool, _, _, _ = _example_tool()

    # Keep this a pure unit test of the tool's formatting/error handling:
    # Windows has no system IANA database, and tzdata comes from the custom-tool
    # dependency mechanism (#165), not from the OS or Kader's dependencies.
    tz_module = sys.modules[type(tool).__module__]

    def fake_zone_info(key: str):
        if key == "UTC":
            return timezone.utc
        if key == "Asia/Tokyo":
            return timezone(timedelta(hours=9), "Asia/Tokyo")
        raise ZoneInfoNotFoundError(f"No time zone found with key {key}")

    monkeypatch.setattr(tz_module, "ZoneInfo", fake_zone_info)

    utc = tool.execute()
    assert "UTC" in utc
    assert "iso" in utc

    tokyo = tool.execute("Asia/Tokyo")
    assert "Asia/Tokyo" in tokyo
    assert "+0900" in tokyo.replace("+09:00", "+0900")

    bad = tool.execute("Mars/Olympus")
    assert "Unknown timezone" in bad
    assert "Asia/Tokyo" in bad  # suggests a valid name


def test_datetime_tool_interruption_message() -> None:
    _skip_if_missing()
    tool, _, _, _ = _example_tool()

    assert tool.get_interruption_message("Europe/Berlin") == (
        "execute datetime_tool: Europe/Berlin"
    )


# ── The sub-agent ─────────────────────────────────────────────────────


def test_datetime_subagent_discovered_with_its_tool() -> None:
    _skip_if_missing()

    loader = SubagentLoader(subagents_dirs=[PROJECT_KADER / "subagents"])
    configs = {c.name: c for c in loader.list_subagents()}

    expected = {p.stem for p in (PROJECT_KADER / "subagents").glob("*.yaml")}
    assert set(configs) == expected
    assert configs["datetime"].tools == ["datetime_tool"]
    assert "date" in configs["datetime"].objective.lower()


def test_datetime_subagent_is_always_enabled() -> None:
    _skip_if_missing()

    loader = SubagentLoader(subagents_dirs=[PROJECT_KADER / "subagents"])
    enabled = load_subagents_from_settings(loader, [])

    expected = {p.stem for p in (PROJECT_KADER / "subagents").glob("*.yaml")}
    assert {c.name for c in enabled} == expected


def test_subagent_tool_resolves_from_project_tools() -> None:
    """`tools: [datetime_tool]` attaches the custom tool to the sub-agent."""
    _skip_if_missing()
    tool, _, _, _ = _example_tool()

    attached = AgentTool.from_subagent_config(
        name="datetime",
        objective="Answer date/time questions",
        system_prompt="You are a date assistant.",
        tool_names=["datetime_tool"],
        available_tools=[tool],
    )

    assert [t.name for t in attached._custom_tools] == ["datetime_tool"]


def test_subagent_tool_not_resolvable_without_available_tools() -> None:
    """Documents the gap the workflow fills by passing available_tools."""
    _skip_if_missing()
    _example_tool()

    attached = AgentTool.from_subagent_config(
        name="datetime",
        objective="Answer date/time questions",
        system_prompt="You are a date assistant.",
        tool_names=["datetime_tool"],
    )

    assert attached._custom_tools == []


def test_unknown_subagent_tool_is_skipped() -> None:
    attached = AgentTool.from_subagent_config(
        name="datetime",
        objective="x",
        system_prompt="",
        tool_names=["no_such_tool_xyz"],
        available_tools=[],
    )

    assert attached._custom_tools == []


# ── Wiring through the workflow ───────────────────────────────────────


def test_workflow_hands_project_tools_to_subagents(monkeypatch) -> None:
    """The workflow's sub-agents receive the project custom tools by name."""
    _skip_if_missing()
    import kader.workflows.planner_executor as wf_mod

    planner_kwargs: dict[str, object] = {}

    class _StubPlanningAgent:
        session_id = "stub-session"

        def __init__(self, **kwargs) -> None:
            planner_kwargs.update(kwargs)

    monkeypatch.setattr(wf_mod, "PlanningAgent", _StubPlanningAgent)
    monkeypatch.setattr(
        wf_mod, "HierarchicalConversationManager", lambda **kwargs: object()
    )
    monkeypatch.setattr(
        wf_mod, "SlidingWindowConversationManager", lambda **kwargs: object()
    )
    monkeypatch.setattr(wf_mod, "KaderPlannerPrompt", lambda **kwargs: object())

    _, planner_tools, executor_tools, subagent_tools = _example_tool()

    wf_mod.PlannerExecutorWorkflow(
        name="example",
        provider=object(),
        model_name="test:model",
        planner_tools=planner_tools,
        executor_tools=executor_tools,
        subagent_tools=subagent_tools,
        subagents_dirs=[PROJECT_KADER / "subagents"],
    )

    registry = planner_kwargs["tools"]

    # The datetime sub-agent carries the project custom tool...
    datetime_agent = registry.get("datetime")
    assert datetime_agent is not None, "datetime sub-agent not registered"
    assert "datetime_tool" in [t.name for t in datetime_agent._custom_tools]

    # ...while the planner and the executors never see it (agent: "subagent")
    assert registry.get("datetime_tool") is None
    assert "datetime_tool" not in [t.name for t in planner_tools]
    assert "datetime_tool" not in [t.name for t in executor_tools]

    # ...and docs-writer keeps its read/write tool set from the default registry
    docs_agent = registry.get("docs-writer")
    assert docs_agent is not None
    assert [t.name for t in docs_agent._custom_tools] == [
        "read_file",
        "read_directory",
        "grep",
        "glob",
        "write_file",
        "edit_file",
    ]


def test_workflow_custom_tools_property_is_deduped() -> None:
    _, planner, executor, subagent_only = _example_tool()

    class _WorkflowStub:
        # The same tool instance can show up in several lists
        planner_tools = planner
        executor_tools = [*executor, *planner]
        subagent_tools = subagent_only

    from kader.workflows.planner_executor import PlannerExecutorWorkflow

    names = [t.name for t in PlannerExecutorWorkflow.custom_tools.fget(_WorkflowStub())]

    # Every custom tool of the example appears exactly once, whatever list it
    # came from (the datetime tool is sub-agent-only, file stats is "both").
    assert sorted(names) == ["datetime_tool", "file_stats_tool"]


# ── agent.json targeting ──────────────────────────────────────────────


_PROJECT_TOOL_SOURCE = textwrap.dedent(
    """
    from kader.tools.base import BaseTool


    class MyTool(BaseTool[str]):
        def __init__(self):
            super().__init__(name="my_tool", description="test tool")

        def execute(self, **kwargs):
            return "ok"

        async def aexecute(self, **kwargs):
            return "ok"

        def get_interruption_message(self, **kwargs):
            return "my_tool"
    """
)


def test_project_tool_agent_json_is_honoured(tmp_path: Path) -> None:
    """agent.json in the tool package must actually target the agent."""
    tool_dir = tmp_path / ".kader" / "custom" / "tools" / "my_tool"
    tool_dir.mkdir(parents=True)
    (tool_dir / "__init__.py").write_text(
        _PROJECT_TOOL_SOURCE.lstrip(), encoding="utf-8"
    )
    (tool_dir / "agent.json").write_text('{"agent": "executor"}', encoding="utf-8")

    planner, executor, subagent_only = load_tools_from_settings(
        load_settings(), project_kader_dir=tmp_path / ".kader"
    )

    assert "my_tool" not in [t.name for t in planner]
    assert "my_tool" in [t.name for t in executor]
    assert "my_tool" not in [t.name for t in subagent_only]

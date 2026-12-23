"""Tests for disabling the built-in `executor` agent (`use_default_executor`)."""

from __future__ import annotations

import textwrap
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pytest
from loguru import logger

from kader.harness import BaseHarness, build_yaml_harness, load_harness_config
from kader.harness.settings import load_settings
from kader.workflows.planner_executor import PlannerExecutorWorkflow

SUBAGENT_YAML = """
name: {name}
objective: "Test worker for {name}"
system_prompt: "You are {name}."
tools: []
"""

#: Variables the workflow handed to ``KaderPlannerPrompt`` (see _build_registry).
_PROMPT_VARS: dict[str, object] = {}


def _write_subagent(directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.yaml"
    path.write_text(
        textwrap.dedent(SUBAGENT_YAML.format(name=name)).lstrip(),
        encoding="utf-8",
    )
    return path


@contextmanager
def _warnings_sink() -> Iterator[list[str]]:
    """Collect loguru WARNING records emitted inside the block."""
    records: list[str] = []
    handler_id = logger.add(lambda m: records.append(str(m)), level="WARNING")
    try:
        yield records
    finally:
        logger.remove(handler_id)


def _build_registry(monkeypatch, **kwargs):
    """Build a real workflow (planner construction stubbed) and return its registry.

    The variables handed to ``KaderPlannerPrompt`` are recorded in
    :data:`_PROMPT_VARS`.
    """
    import kader.workflows.planner_executor as wf_mod

    captured: dict[str, object] = {}

    class _StubPlanningAgent:
        session_id = "stub-session"

        def __init__(self, **kw) -> None:
            captured.update(kw)

    class _StubPrompt:
        def __init__(self, **kw) -> None:
            _PROMPT_VARS.clear()
            _PROMPT_VARS.update(kw)

    monkeypatch.setattr(wf_mod, "PlanningAgent", _StubPlanningAgent)
    monkeypatch.setattr(
        wf_mod, "HierarchicalConversationManager", lambda **kw: object()
    )
    monkeypatch.setattr(
        wf_mod, "SlidingWindowConversationManager", lambda **kw: object()
    )
    monkeypatch.setattr(wf_mod, "KaderPlannerPrompt", _StubPrompt)

    kwargs.setdefault("name", "test_workflow")
    kwargs.setdefault("provider", object())
    kwargs.setdefault("model_name", "test:model")
    PlannerExecutorWorkflow(**kwargs)

    return captured["tools"]


def _capture_warnings(monkeypatch) -> list[str]:
    """Collect loguru WARNING records emitted while the block runs."""
    records: list[str] = []

    def _sink(message: str) -> None:
        records.append(str(message))

    handler_id = logger.add(_sink, level="WARNING")
    monkeypatch.setattr(logger, "_test_handler", handler_id, raising=False)
    monkeypatch.do_and_undo(lambda: None, lambda: logger.remove(handler_id))
    return records


# ── Default behaviour (unchanged) ─────────────────────────────────────


def test_default_executor_is_registered_by_default(monkeypatch, tmp_path: Path) -> None:
    _write_subagent(tmp_path, "worker")

    registry = _build_registry(
        monkeypatch, subagents_dirs=[tmp_path], use_default_executor=True
    )

    assert registry.get("executor") is not None
    assert registry.get("worker") is not None


def test_user_subagent_named_executor_is_skipped_when_default_enabled(
    monkeypatch, tmp_path: Path
) -> None:
    _write_subagent(tmp_path, "executor")

    registry = _build_registry(monkeypatch, subagents_dirs=[tmp_path])

    # The built-in one wins; the user sub-agent with the same name is dropped
    executor = registry.get("executor")
    assert executor is not None
    assert executor.description.startswith("Delegate a sub-task to the 'executor'")


# ── Disabled ──────────────────────────────────────────────────────────


def test_flag_off_hides_default_executor(monkeypatch, tmp_path: Path) -> None:
    _write_subagent(tmp_path, "worker")

    registry = _build_registry(
        monkeypatch,
        subagents_dirs=[tmp_path],
        use_default_executor=False,
    )

    assert registry.get("executor") is None
    assert registry.get("worker") is not None


def test_user_subagent_named_executor_registers_when_disabled(
    monkeypatch, tmp_path: Path
) -> None:
    _write_subagent(tmp_path, "executor")

    registry = _build_registry(
        monkeypatch,
        subagents_dirs=[tmp_path],
        use_default_executor=False,
    )

    executor = registry.get("executor")
    assert executor is not None
    # It is the user's sub-agent (from its YAML), not the built-in one
    assert not executor.description.startswith("Delegate a sub-task to the 'executor'")


# ── Fallback (no workers) ─────────────────────────────────────────────


def test_flag_off_without_subagents_falls_back_with_warning(
    monkeypatch, tmp_path: Path
) -> None:
    with _warnings_sink() as records:
        registry = _build_registry(
            monkeypatch,
            subagents_dirs=[tmp_path / "empty"],
            use_default_executor=False,
        )

    assert registry.get("executor") is not None
    warnings = [r for r in records if "use_default_executor=False" in r]
    assert warnings, records
    assert "falling back to the default executor" in warnings[0]


def test_flag_off_with_only_disabled_user_subagent_falls_back(
    monkeypatch, tmp_path: Path
) -> None:
    """Only *enabled* sub-agents satisfy the requirement."""
    home_subagents = Path.home() / ".kader" / "subagents"
    _write_subagent(home_subagents, "ghost")

    with _warnings_sink() as records:
        registry = _build_registry(
            monkeypatch,
            subagents_dirs=[home_subagents],
            enabled_subagents=[{"name": "ghost", "enabled": "false"}],
            use_default_executor=False,
        )

    assert registry.get("ghost") is None  # filtered out by settings
    assert registry.get("executor") is not None  # ...so the fallback kicks in
    assert any("use_default_executor=False" in r for r in records)


# ── Harness / YAML plumbing ───────────────────────────────────────────


class _StubWorkflow:
    session_id = "stub-session"


class _DummyUI:
    """Minimal UI: _create_workflow wires these callbacks."""

    def command_output(self, output: str) -> None: ...
    def command_input(self) -> str | None:
        return None

    def subagent_start(self, agent_name: str) -> None: ...
    def subagent_end(self, agent_name: str) -> None: ...
    def confirm_tool(self, message) -> tuple[bool, str | None]:
        return (True, None)

    def direct_execution(self, *args, **kwargs) -> None: ...
    def tool_execution_result(self, *args, **kwargs) -> None: ...


def test_harness_attribute_reaches_workflow(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class _Recorder:
        def __init__(self, **kw) -> None:
            captured.update(kw)
            self.session_id = "rec"

    import kader.harness.base as base_mod

    monkeypatch.setattr(base_mod, "PlannerExecutorWorkflow", _Recorder)
    monkeypatch.setattr(
        base_mod.LLMProviderFactory,
        "create_provider",
        lambda model, **kwargs: object(),
        raising=False,
    )

    class _NoDefaultExecutor(BaseHarness):
        name = "no_default_executor"
        valid_agent_ids: set[str] = set()
        use_default_executor = False

        def __init__(self) -> None:
            self.ui = _DummyUI()
            super().__init__()

    harness = _NoDefaultExecutor()

    assert harness.use_default_executor is False
    assert captured["use_default_executor"] is False


def test_harness_default_is_true() -> None:
    assert BaseHarness.use_default_executor is True


def test_yaml_config_parses_flag(tmp_path: Path) -> None:
    path = tmp_path / "harness.yaml"
    path.write_text("name: no_exec\nuse_default_executor: false\n", encoding="utf-8")

    config = load_harness_config(path)

    assert config.use_default_executor is False


def test_yaml_config_flag_defaults_to_none(tmp_path: Path) -> None:
    path = tmp_path / "harness.yaml"
    path.write_text("name: plain\n", encoding="utf-8")

    assert load_harness_config(path).use_default_executor is None


def test_yaml_config_rejects_non_boolean_flag(tmp_path: Path) -> None:
    path = tmp_path / "harness.yaml"
    path.write_text('use_default_executor: "no"\n', encoding="utf-8")

    with pytest.raises(Exception) as exc:
        load_harness_config(path)

    assert "use_default_executor" in str(exc.value)


def test_yaml_harness_maps_flag(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        BaseHarness,
        "_create_workflow",
        lambda self, model_name, session_id=None: _StubWorkflow(),
    )
    path = tmp_path / "harness.yaml"
    path.write_text("name: no_exec\nuse_default_executor: false\n", encoding="utf-8")

    harness = build_yaml_harness(path)

    assert harness.use_default_executor is False


def test_yaml_harness_default_keeps_executor(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        BaseHarness,
        "_create_workflow",
        lambda self, model_name, session_id=None: _StubWorkflow(),
    )
    path = tmp_path / "harness.yaml"
    path.write_text("name: plain\n", encoding="utf-8")

    harness = build_yaml_harness(path)

    assert harness.use_default_executor is True


def test_settings_file_is_not_touched(tmp_path: Path) -> None:
    """`use_default_executor` is programmatic only — never written to settings."""
    data = load_settings().to_dict()
    assert "use_default_executor" not in data


# ── Planner prompt ────────────────────────────────────────────────────


def test_workflow_passes_default_executor_to_prompt(
    monkeypatch, tmp_path: Path
) -> None:
    _write_subagent(tmp_path, "worker")

    _build_registry(monkeypatch, subagents_dirs=[tmp_path], use_default_executor=False)
    assert _PROMPT_VARS["default_executor"] is False

    _build_registry(monkeypatch, subagents_dirs=[tmp_path], use_default_executor=True)
    assert _PROMPT_VARS["default_executor"] is True


def test_workflow_prompt_reflects_fallback(monkeypatch, tmp_path: Path) -> None:
    """No sub-agents + flag off -> the executor is created, so the prompt says so."""
    _build_registry(
        monkeypatch, subagents_dirs=[tmp_path / "none"], use_default_executor=False
    )
    assert _PROMPT_VARS["default_executor"] is True


def _render(**kwargs) -> str:
    from kader.prompts import KaderPlannerPrompt

    kwargs.setdefault("tools", [])
    return KaderPlannerPrompt(**kwargs).resolve_prompt()


def test_prompt_mentions_executor_with_subagents() -> None:
    rendered = _render(
        subagents=[{"name": "reviewer", "objective": "Review code"}],
        default_executor=True,
    )

    assert 'Use the general "executor" sub-agent' in rendered
    assert "no general-purpose" not in rendered


def test_prompt_omits_executor_when_disabled() -> None:
    rendered = _render(
        subagents=[{"name": "reviewer", "objective": "Review code"}],
        default_executor=False,
    )

    assert 'Use the general "executor" sub-agent' not in rendered
    assert "no general-purpose" in rendered
    assert "reviewer" in rendered  # the sub-agents are still listed


def test_prompt_mentions_executor_without_subagents() -> None:
    rendered = _render(subagents=[], default_executor=True)

    assert "general-purpose" in rendered
    assert "Available Sub-Agents" not in rendered


def test_prompt_defaults_to_executor_enabled() -> None:
    """Not passing the flag keeps the historical wording."""
    rendered = _render(subagents=[{"name": "worker", "objective": "w"}])

    assert 'Use the general "executor" sub-agent' in rendered


@pytest.mark.parametrize("has_custom", [False, True])
def test_planner_gets_ask_user_unless_the_project_has_one(monkeypatch, has_custom):
    import kader.harness.base as base_mod
    from kader.tools import AskUserTool

    captured: dict[str, object] = {}

    class _Recorder:
        def __init__(self, **kw) -> None:
            captured.update(kw)
            self.session_id = "rec"

    custom = AskUserTool()
    monkeypatch.setattr(base_mod, "PlannerExecutorWorkflow", _Recorder)
    monkeypatch.setattr(
        base_mod,
        "load_tools_from_settings",
        lambda *args, **kwargs: ([custom] if has_custom else [], [], []),
    )
    monkeypatch.setattr(
        base_mod.LLMProviderFactory,
        "create_provider",
        lambda model, **kwargs: object(),
        raising=False,
    )

    class _Harness(BaseHarness):
        name = "ask_user_wiring"
        valid_agent_ids: set[str] = set()

        def __init__(self) -> None:
            self.ui = _DummyUI()
            super().__init__()

    _Harness()

    tools = [t for t in captured["planner_tools"] if t.name == "ask_user"]
    assert len(tools) == 1
    assert (tools[0] is custom) is has_custom
    assert not any(t.name == "ask_user" for t in captured["executor_tools"])

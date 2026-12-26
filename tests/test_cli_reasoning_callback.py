"""Tests for the CLI reasoning/thinking logger callback."""

from __future__ import annotations

from io import StringIO
from typing import Any

from rich.console import Console

from cli.app import KaderApp
from cli.callbacks import ReasoningLoggerCallback
from kader.callbacks.base import CallbackContext, CallbackEvent
from kader.providers.base import LLMResponse, ModelConfig, Usage


def _context(agent_name: str = "planner") -> CallbackContext:
    return CallbackContext(event=CallbackEvent.LLM_END, agent_name=agent_name, extra={})


def _response(reasoning: str | None = None, model: str = "test-model") -> LLMResponse:
    return LLMResponse(
        content="answer", model=model, usage=Usage(), reasoning_content=reasoning
    )


# ── Effort capture (on_llm_start) + emission (on_llm_end) ─────────────


def test_emits_reasoning_with_model_and_effort() -> None:
    emitted: list[tuple[str, str]] = []
    cb = ReasoningLoggerCallback(on_reasoning=lambda h, b: emitted.append((h, b)))

    response = _response(reasoning="thinking hard", model="gpt-6")
    cb.on_llm_start(_context("executor"), [], ModelConfig(reasoning_effort="high"))
    returned = cb.on_llm_end(_context("executor"), [], response)

    assert returned is response  # response is never mutated
    assert len(emitted) == 1
    header, body = emitted[0]
    # Model and effort only: the agent name is not part of the label
    assert "[reasoning] gpt-6 · thinking: high" == header
    assert body == "thinking hard"


def test_effort_defaults_to_default_when_config_missing() -> None:
    emitted: list[tuple[str, str]] = []
    cb = ReasoningLoggerCallback(on_reasoning=lambda h, b: emitted.append((h, b)))

    cb.on_llm_start(_context(), [], None)
    cb.on_llm_end(_context(), [], _response(reasoning="r"))

    assert "thinking: default" in emitted[0][0]


def test_thinking_budget_is_included_in_header() -> None:
    emitted: list[tuple[str, str]] = []
    cb = ReasoningLoggerCallback(on_reasoning=lambda h, b: emitted.append((h, b)))

    cb.on_llm_start(_context(), [], ModelConfig(thinking_budget=4096))
    cb.on_llm_end(_context(), [], _response(reasoning="r"))

    assert "thinking: default · budget: 4096" in emitted[0][0]


def test_no_reasoning_emits_nothing_by_default() -> None:
    emitted: list[tuple[str, str]] = []
    cb = ReasoningLoggerCallback(on_reasoning=lambda h, b: emitted.append((h, b)))

    response = _response(reasoning=None)
    cb.on_llm_start(_context(), [], ModelConfig(reasoning_effort="low"))
    returned = cb.on_llm_end(_context(), [], response)

    assert returned is response
    assert emitted == []


def test_only_when_reasoning_false_emits_empty_body() -> None:
    emitted: list[tuple[str, str]] = []
    cb = ReasoningLoggerCallback(
        on_reasoning=lambda h, b: emitted.append((h, b)),
        only_when_reasoning=False,
    )

    cb.on_llm_start(_context("planner"), [], ModelConfig(reasoning_effort="minimal"))
    cb.on_llm_end(_context("planner"), [], _response(reasoning=None))

    header, body = emitted[0]
    assert "thinking: minimal" in header
    assert body == ""


def test_effort_is_per_agent_and_falls_back_when_missing() -> None:
    emitted: list[tuple[str, str]] = []
    cb = ReasoningLoggerCallback(on_reasoning=lambda h, b: emitted.append((h, b)))

    # Each agent's effort is paired with its own response (agent names
    # differ) even though the label itself carries no agent name.
    cb.on_llm_start(_context("planner"), [], ModelConfig(reasoning_effort="high"))
    cb.on_llm_start(_context("executor"), [], ModelConfig(reasoning_effort="low"))
    cb.on_llm_end(_context("planner"), [], _response(reasoning="p", model="model-a"))
    cb.on_llm_end(_context("executor"), [], _response(reasoning="e", model="model-b"))

    assert emitted[0][0] == "[reasoning] model-a · thinking: high"
    assert emitted[1][0] == "[reasoning] model-b · thinking: low"


def test_returns_response_without_reasoning_content_untouched() -> None:
    """A response without reasoning must come back identical."""
    cb = ReasoningLoggerCallback(on_reasoning=lambda h, b: None)
    response = _response(reasoning=None)

    cb.on_llm_start(_context(), [], None)
    returned = cb.on_llm_end(_context(), [], response)

    assert returned is response
    assert returned.reasoning_content is None


# ── KaderApp wiring ───────────────────────────────────────────────────


class _StubAgent:
    def __init__(self, callbacks: list[Any]) -> None:
        self.callbacks = callbacks


class _StubWorkflow:
    """Mimics the shared-list contract of PlannerExecutorWorkflow."""

    def __init__(self) -> None:
        # Non-empty like the real one (it always holds the subagent tracker),
        # so BaseAgent/AgentTool would keep this exact list object.
        self.callbacks = [object()]
        self.planner = _StubAgent(self.callbacks)


def _bare_app() -> KaderApp:
    """A KaderApp with just the state _create_workflow/_emit_reasoning need."""
    app = KaderApp.__new__(KaderApp)
    app._reasoning_logger = None
    app._spinner_live = None
    app.console = Console(file=StringIO(), force_terminal=False, width=200)
    return app


def test_kader_app_workflow_gets_reasoning_callback(monkeypatch) -> None:
    import kader.harness.base as base_mod

    stub = _StubWorkflow()
    monkeypatch.setattr(
        base_mod.BaseHarness,
        "_create_workflow",
        lambda self, model_name, session_id=None: stub,
    )

    app = _bare_app()
    workflow = KaderApp._create_workflow(app, "some-model")

    assert workflow is stub
    assert isinstance(app._reasoning_logger, ReasoningLoggerCallback)
    assert app._reasoning_logger in workflow.callbacks
    # The planner sees the same callback (shared list, or explicit append)
    assert app._reasoning_logger in workflow.planner.callbacks
    # Wired to this app's emitter
    assert app._reasoning_logger._on_reasoning == app._emit_reasoning


def test_emit_reasoning_prints_literally_and_restores_spinner() -> None:
    app = _bare_app()
    output = app.console.file
    assert isinstance(output, StringIO)

    calls: list[str] = []
    app.stop_spinner = lambda: calls.append("stop")  # type: ignore[method-assign]
    app.start_spinner = lambda: calls.append("start")  # type: ignore[method-assign]
    app._spinner_live = object()  # type: ignore[assignment]

    app._emit_reasoning(
        "[reasoning] gpt-6 · thinking: high",
        "watch out for [brackets] and [not markup]",
    )

    text = output.getvalue()
    # Prefixed title with the raw "[reasoning]" prefix replaced
    assert "reasoning · gpt-6 · thinking: high" in text
    assert "[reasoning]" not in text
    # Rich markup must not be parsed: the body shows up literally
    assert "watch out for [brackets] and [not markup]" in text
    # Rendered as a bordered panel, like the other TUI blocks
    assert "╭" in text and "╰" in text
    # Spinner paused around the print, then resumed
    assert calls == ["stop", "start"]


def test_emit_reasoning_keeps_rounded_box_on_legacy_windows() -> None:
    """Legacy Windows consoles substitute ROUNDED -> SQUARE unless safe_box=False."""
    app = _bare_app()
    # Simulate Windows console outside Windows Terminal (Rich's legacy path)
    app.console.legacy_windows = True
    output = app.console.file
    assert isinstance(output, StringIO)

    app._spinner_live = None
    app._emit_reasoning("[reasoning] gpt-6 · thinking: high", "thinking")

    text = output.getvalue()
    assert "╭" in text and "╰" in text
    assert "┌" not in text and "└" not in text


def test_emit_reasoning_empty_body_prints_label_only() -> None:
    app = _bare_app()
    output = app.console.file
    assert isinstance(output, StringIO)

    app._spinner_live = None
    app._emit_reasoning("[reasoning] gpt-6 · thinking: default", "")

    text = output.getvalue()
    assert "reasoning · gpt-6 · thinking: default" in text
    # No panel border when there is no reasoning text to show
    assert "╭" not in text


def test_emit_reasoning_does_not_restart_stopped_spinner() -> None:
    app = _bare_app()

    calls: list[str] = []
    app.stop_spinner = lambda: calls.append("stop")  # type: ignore[method-assign]
    app.start_spinner = lambda: calls.append("start")  # type: ignore[method-assign]
    app._spinner_live = None

    app._emit_reasoning("[reasoning] gpt-6 · thinking: default", "body")

    assert calls == ["stop"]

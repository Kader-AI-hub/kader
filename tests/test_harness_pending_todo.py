"""Tests for handing unfinished TODO items to the planner.

The planner's ``todo_tool`` remembers the last list it created, and that list
can outlive the request that created it. The harness reads it back and hands
the unfinished items to the planner instead of leaving a stale plan to derail
later, unrelated requests.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from kader.harness import BaseHarness
from kader.tools import TodoTool

SESSION_ID = "sess-todo"

# ── Test doubles ──────────────────────────────────────────────────────


class _QuietUI:
    """No-op HarnessUI so nothing is printed during these tests."""

    def start_spinner(self) -> None:
        pass

    def stop_spinner(self) -> None:
        pass

    def print_raw(self, *args, **kwargs) -> None:
        pass


class _FakeMemory:
    """Memory that already holds one assistant reply."""

    def get_messages(self):
        return [SimpleNamespace(role="assistant", content="all done")]


class _FakeWorkflow:
    """Stands in for PlannerExecutorWorkflow and records what it is given."""

    session_id = SESSION_ID

    def __init__(self, todo_tool: TodoTool | None = None) -> None:
        tools = {"todo_tool": todo_tool} if todo_tool is not None else {}
        self.planner = SimpleNamespace(tools_map=tools, memory=_FakeMemory())
        self.received: list[str] = []

    async def arun(self, message: str) -> str:
        self.received.append(message)
        return "ok"


class _Harness(BaseHarness):
    """Minimal harness: no declared overrides, fake workflow."""

    name = "pending_todo"
    valid_agent_ids: set[str] = set()


# ── Helpers ───────────────────────────────────────────────────────────


def _write_todo(items: list[dict], todo_id: str = "plan-1") -> None:
    """Write a todo list where TodoTool looks for it (mocked ``~/.kader``)."""
    todo_dir = Path.home() / ".kader" / "memory" / "sessions" / SESSION_ID / "todos"
    todo_dir.mkdir(parents=True, exist_ok=True)
    (todo_dir / f"{todo_id}.json").write_text(json.dumps(items), encoding="utf-8")


def _todo_tool(items: list[dict], todo_id: str = "plan-1") -> TodoTool:
    """A real TodoTool whose current list is *items* on disk."""
    _write_todo(items, todo_id)
    tool = TodoTool()
    tool._current_todo_id = todo_id
    return tool


@pytest.fixture
def make_harness(monkeypatch):
    """Build a harness wired to a fake workflow that records its messages."""

    def _create_workflow(self, model: str, session_id=None):
        return _FakeWorkflow()

    monkeypatch.setattr(BaseHarness, "_create_workflow", _create_workflow)

    def _make(todo_tool: TodoTool | None = None):
        harness = _Harness()
        harness.ui = _QuietUI()
        harness._workflow = _FakeWorkflow(todo_tool)
        return harness, harness._workflow

    return _make


# ── Reading the current list ──────────────────────────────────────────


def test_pending_items_are_the_unfinished_ones(make_harness) -> None:
    harness, _ = make_harness(
        _todo_tool(
            [
                {"task": "write module", "status": "completed"},
                {"task": "add tests", "status": "in-progress"},
                {"task": "update docs", "status": "not-started"},
            ]
        )
    )

    assert [item["task"] for item in harness._pending_todo_items()] == [
        "add tests",
        "update docs",
    ]


def test_nothing_pending_when_the_plan_is_complete(make_harness) -> None:
    harness, _ = make_harness(
        _todo_tool(
            [
                {"task": "write module", "status": "completed"},
                {"task": "add tests", "status": "completed"},
            ]
        )
    )

    assert harness._pending_todo_items() == []
    assert harness._pending_todo_note() == ""


def test_nothing_pending_without_a_todo_tool(make_harness) -> None:
    harness, _ = make_harness()

    assert harness._pending_todo_items() == []


def test_nothing_pending_without_a_current_list(make_harness) -> None:
    # A todo file exists, but the tool has no current list (fresh process).
    _write_todo([{"task": "add tests", "status": "not-started"}])
    tool = TodoTool()

    harness, _ = make_harness(tool)

    assert harness._pending_todo_items() == []


def test_nothing_pending_without_a_session(make_harness) -> None:
    harness, workflow = make_harness(
        _todo_tool([{"task": "add tests", "status": "not-started"}])
    )
    workflow.session_id = None

    assert harness._pending_todo_items() == []


def test_nothing_pending_when_the_list_cannot_be_read(make_harness) -> None:
    tool = TodoTool()
    tool._current_todo_id = "missing-list"  # no file on disk

    harness, _ = make_harness(tool)

    assert harness._pending_todo_items() == []


# ── The note handed to the planner ────────────────────────────────────


def test_note_lists_the_items_and_how_to_resolve_them(make_harness) -> None:
    harness, _ = make_harness(
        _todo_tool(
            [
                {"task": "write module", "status": "completed"},
                {"task": "add tests", "status": "in-progress"},
                {"task": "update docs", "status": "not-started"},
            ]
        )
    )

    note = harness._pending_todo_note()

    assert note.startswith("[PENDING TODO")
    assert "1. [in-progress] add tests" in note
    assert "2. [not-started] update docs" in note
    assert "write module" not in note  # completed items are not re-opened
    assert "Never mark work 'completed' that was not actually done" in note


def test_message_is_passed_through_when_nothing_is_pending(make_harness) -> None:
    harness, _ = make_harness()

    assert harness._with_pending_todo("what time is it?") == "what time is it?"


def test_note_disappears_once_the_plan_is_resolved(make_harness) -> None:
    harness, _ = make_harness(
        _todo_tool([{"task": "add tests", "status": "not-started"}])
    )
    assert harness._with_pending_todo("continue").startswith("[PENDING TODO")

    _write_todo([{"task": "add tests", "status": "completed"}])

    assert harness._with_pending_todo("continue") == "continue"


# ── Reaching the planner ──────────────────────────────────────────────


async def test_arun_hands_pending_items_to_the_workflow(
    make_harness, monkeypatch
) -> None:
    async def _plan_is_complete(self) -> bool:
        # Continuation is covered separately; here the message is what matters.
        return True

    monkeypatch.setattr(BaseHarness, "_should_send_continuation", _plan_is_complete)
    harness, workflow = make_harness(
        _todo_tool([{"task": "add tests", "status": "in-progress"}])
    )

    await harness.arun("what time is it?")

    sent = workflow.received[0]
    assert sent.startswith("[PENDING TODO")
    assert "1. [in-progress] add tests" in sent
    assert sent.endswith("what time is it?")


async def test_arun_is_untouched_when_nothing_is_pending(
    make_harness, monkeypatch
) -> None:
    async def _plan_is_complete(self) -> bool:
        return True

    monkeypatch.setattr(BaseHarness, "_should_send_continuation", _plan_is_complete)
    harness, workflow = make_harness()

    await harness.arun("what time is it?")

    assert workflow.received == ["what time is it?"]


async def test_continuation_carries_the_still_open_items(
    make_harness, monkeypatch
) -> None:
    async def _plan_is_complete(self) -> bool:
        # Stands in for the metadata mirror of the todo list.
        todo_dir = Path.home() / ".kader" / "memory" / "sessions" / SESSION_ID / "todos"
        items = json.loads((todo_dir / "plan-1.json").read_text(encoding="utf-8"))
        return all(item["status"] == "completed" for item in items)

    monkeypatch.setattr(BaseHarness, "_should_send_continuation", _plan_is_complete)
    harness, workflow = make_harness(
        _todo_tool([{"task": "add tests", "status": "in-progress"}])
    )

    async def arun_and_finish(message: str) -> str:
        workflow.received.append(message)
        # The planner finishes the list on the first continuation.
        _write_todo([{"task": "add tests", "status": "completed"}])
        return "ok"

    workflow.arun = arun_and_finish

    await harness._send_continuation(max_attempts=3)

    sent = workflow.received[0]
    assert sent.startswith("[PENDING TODO")
    assert "1. [in-progress] add tests" in sent
    assert sent.endswith("continue")


# ── Deciding whether to continue ───────────────────────────────────────


async def test_deleted_list_means_the_plan_is_complete(make_harness) -> None:
    """Regression: after a delete the harness must not keep continuing."""
    tool = _todo_tool([{"task": "add tests", "status": "completed"}])
    harness, _ = make_harness(tool)

    tool.execute(action="delete", todo_id="plan-1", session_id=SESSION_ID)

    assert tool.current_todo_id is None
    assert await harness._should_send_continuation() is True


async def test_completeness_is_read_from_the_file_not_the_metadata_cache(
    make_harness,
) -> None:
    """The metadata write is still a background task when the check runs."""
    tool = TodoTool()
    tool.set_session_id(SESSION_ID)
    harness, _ = make_harness(tool)

    tool.execute(
        action="create",
        todo_id="plan-race",
        items=[{"task": "add tests", "status": "completed"}],
        session_id=SESSION_ID,
    )
    metadata_path = tool._metadata_handler._get_metadata_path(SESSION_ID)

    # Nothing has awaited since the write was scheduled, so it has not landed.
    assert not metadata_path.exists()

    assert await harness._should_send_continuation() is True


async def test_unfinished_items_still_request_continuation(make_harness) -> None:
    """Guard against overcorrecting: an open plan must still be reported."""
    tool = _todo_tool([{"task": "add tests", "status": "not-started"}])
    harness, _ = make_harness(tool)

    assert await harness._should_send_continuation() is False


async def test_empty_list_means_the_plan_is_complete(make_harness) -> None:
    tool = _todo_tool([])
    harness, _ = make_harness(tool)

    assert await harness._should_send_continuation() is True


async def test_arun_does_not_continue_after_the_list_is_deleted(make_harness) -> None:
    """End to end: no continuation roundtrips once the plan is gone."""
    tool = _todo_tool([{"task": "add tests", "status": "completed"}])
    harness, workflow = make_harness(tool)

    tool.execute(action="delete", todo_id="plan-1", session_id=SESSION_ID)

    await harness.arun("what time is it?")

    # The only message is the user's own; no "continue" was sent.
    assert workflow.received == ["what time is it?"]


# ── Defensive access ──────────────────────────────────────────────────


async def test_plan_bookkeeping_is_safe_without_a_workflow(make_harness) -> None:
    """A harness with no workflow must not raise out of either check."""
    harness, _ = make_harness()
    harness._workflow = None

    assert await harness._should_send_continuation() is True
    assert harness._pending_todo_items() == []
    assert harness._with_pending_todo("what time is it?") == "what time is it?"


async def test_plan_bookkeeping_is_safe_without_a_planner(make_harness) -> None:
    harness, workflow = make_harness(
        _todo_tool([{"task": "add tests", "status": "not-started"}])
    )
    workflow.planner = None

    assert await harness._should_send_continuation() is True
    assert harness._pending_todo_items() == []


async def test_plan_bookkeeping_is_safe_without_a_tools_map(make_harness) -> None:
    harness, workflow = make_harness(
        _todo_tool([{"task": "add tests", "status": "not-started"}])
    )
    workflow.planner.tools_map = None

    assert await harness._should_send_continuation() is True
    assert harness._pending_todo_items() == []


async def test_plan_bookkeeping_is_safe_without_a_completeness_check(
    make_harness,
) -> None:
    """A todo tool that predates is_todo_complete must not break the turn."""

    class _ToolWithoutCheck:
        current_todo_id = "plan-1"

    harness, _ = make_harness(_ToolWithoutCheck())

    assert await harness._should_send_continuation() is True
    assert harness._pending_todo_items() == []


async def test_plan_bookkeeping_is_safe_when_the_check_raises(make_harness) -> None:
    """A failing check ends the turn instead of looping continuations."""

    class _ExplodingTool:
        current_todo_id = "plan-1"

        def is_todo_complete(self, session_id: str, todo_id: str) -> bool:
            raise RuntimeError("boom")

    harness, _ = make_harness(_ExplodingTool())

    assert await harness._should_send_continuation() is True

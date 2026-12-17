import json
from pathlib import Path

import pytest

from kader.tools.todo import TodoTool


@pytest.fixture
def todo_tool(tmp_path):
    """Fixture to create TodoTool with a temporary home directory."""
    # We need to mock Path.home() or change where get_todo_path points to.
    # Since _get_todo_path uses Path.home(), we should monkeypatch it or
    # make the base path configurable.
    # For this test, let's subclass TodoTool to override _get_todo_path for testing

    class TestTodoTool(TodoTool):
        def _get_todo_path(self, session_id: str, todo_id: str) -> Path:
            base_dir = tmp_path / ".kader" / "memory" / "sessions"
            todo_dir = base_dir / session_id / "todos"
            todo_dir.mkdir(parents=True, exist_ok=True)
            return todo_dir / f"{todo_id}.json"

    tool = TestTodoTool()
    tool.set_session_id("test-session")
    return tool


def test_create_todo(todo_tool):
    """Test creating a todo list."""
    todo_id = "list-1"
    items = [
        {"task": "Task 1", "status": "not-started"},
        {"task": "Task 2", "status": "in-progress"},
    ]

    result = todo_tool.execute(action="create", todo_id=todo_id, items=items)

    data = json.loads(result)
    assert len(data) == 2
    assert data[0]["task"] == "Task 1"
    assert data[0]["status"] == "not-started"


def test_read_todo_not_found(todo_tool):
    """Test reading a non-existent todo list."""
    result = todo_tool.execute(action="read", todo_id="non-existent")
    assert "Error: Todo list 'non-existent' not found" in result


def test_update_todo_status_only(todo_tool):
    """Test updating a todo list with status changes only (valid update)."""
    todo_id = "list-2"
    items = [
        {"task": "Task 1", "status": "not-started"},
        {"task": "Task 2", "status": "not-started"},
    ]
    todo_tool.execute(action="create", todo_id=todo_id, items=items)

    new_items = [
        {"task": "Task 1", "status": "completed"},
        {"task": "Task 2", "status": "in-progress"},
    ]

    result = todo_tool.execute(action="update", todo_id=todo_id, items=new_items)
    data = json.loads(result)
    assert len(data) == 2
    assert data[0]["status"] == "completed"
    assert data[1]["status"] == "in-progress"


def test_update_todo_integrity_add_task(todo_tool):
    """Test that adding a new task during update is rejected."""
    todo_id = "list-integrity-add"
    items = [{"task": "Task 1", "status": "not-started"}]
    todo_tool.execute(action="create", todo_id=todo_id, items=items)

    # Try to add a new task - this should be rejected
    new_items = [
        {"task": "Task 1", "status": "completed"},
        {"task": "New Task", "status": "not-started"},
    ]

    result = todo_tool.execute(action="update", todo_id=todo_id, items=new_items)
    assert "integrity violation" in result
    assert "Current todo list" in result
    assert "Task 1" in result  # Should show the existing task


def test_update_todo_integrity_remove_task(todo_tool):
    """Test that removing a task during update is rejected."""
    todo_id = "list-integrity-remove"
    items = [
        {"task": "Task 1", "status": "not-started"},
        {"task": "Task 2", "status": "not-started"},
    ]
    todo_tool.execute(action="create", todo_id=todo_id, items=items)

    # Try to remove a task - this should be rejected
    new_items = [{"task": "Task 1", "status": "completed"}]

    result = todo_tool.execute(action="update", todo_id=todo_id, items=new_items)
    assert "integrity violation" in result


def test_update_todo_integrity_modify_task(todo_tool):
    """Test that modifying a task description during update is rejected."""
    todo_id = "list-integrity-modify"
    items = [{"task": "Original Task", "status": "not-started"}]
    todo_tool.execute(action="create", todo_id=todo_id, items=items)

    # Try to modify the task description - this should be rejected
    new_items = [{"task": "Modified Task", "status": "completed"}]

    result = todo_tool.execute(action="update", todo_id=todo_id, items=new_items)
    assert "integrity violation" in result
    assert "Original Task" in result  # Should show the correct task


def test_delete_todo(todo_tool):
    """Test deleting a todo list."""
    todo_id = "list-3"
    todo_tool.execute(action="create", todo_id=todo_id, items=[])

    result = todo_tool.execute(action="delete", todo_id=todo_id)
    assert "Successfully deleted" in result

    result_read = todo_tool.execute(action="read", todo_id=todo_id)
    assert "not found" in result_read


def test_session_id_override(todo_tool):
    """Test overriding session ID."""
    result = todo_tool.execute(
        action="create",
        todo_id="other-session-list",
        items=[],
        session_id="other-session",
    )
    data = json.loads(result)
    assert len(data) == 0

    result_read = todo_tool.execute(
        action="read", todo_id="other-session-list", session_id="other-session"
    )
    assert "[]" in result_read


# --- Ghost pointer -----------------------------------------------------------


def test_delete_clears_the_current_todo_pointer(todo_tool):
    """A deleted list must not stay pointed at, or it reads as an open plan."""
    todo_tool.execute(
        action="create",
        todo_id="list-ghost",
        items=[{"task": "Task 1", "status": "completed"}],
    )
    assert todo_tool.current_todo_id == "list-ghost"

    todo_tool.execute(action="delete", todo_id="list-ghost")

    assert todo_tool.current_todo_id is None


def test_delete_of_another_list_keeps_the_current_pointer(todo_tool):
    """Deleting an older list must not lose the pointer to the active one."""
    todo_tool.execute(action="create", todo_id="list-old", items=[])
    todo_tool.execute(action="create", todo_id="list-active", items=[])
    assert todo_tool.current_todo_id == "list-active"

    todo_tool.execute(action="delete", todo_id="list-old")

    assert todo_tool.current_todo_id == "list-active"


def test_delete_of_an_unknown_list_keeps_the_current_pointer(todo_tool):
    todo_tool.execute(action="create", todo_id="list-active", items=[])

    todo_tool.execute(action="delete", todo_id="list-never-existed")

    assert todo_tool.current_todo_id == "list-active"


# --- Completeness read from the todo file ------------------------------------


def test_is_todo_complete_for_a_missing_list(todo_tool):
    """A deleted (or never created) list has nothing pending."""
    assert todo_tool.is_todo_complete("test-session", "no-such-list") is True


def test_is_todo_complete_for_an_empty_list(todo_tool):
    todo_tool.execute(action="create", todo_id="list-empty", items=[])

    assert todo_tool.is_todo_complete("test-session", "list-empty") is True


def test_is_todo_complete_while_items_remain(todo_tool):
    todo_tool.execute(
        action="create",
        todo_id="list-open",
        items=[
            {"task": "Task 1", "status": "completed"},
            {"task": "Task 2", "status": "not-started"},
        ],
    )

    assert todo_tool.is_todo_complete("test-session", "list-open") is False

    todo_tool.execute(
        action="update",
        todo_id="list-open",
        items=[
            {"task": "Task 1", "status": "completed"},
            {"task": "Task 2", "status": "in-progress"},
        ],
    )

    assert todo_tool.is_todo_complete("test-session", "list-open") is False


def test_is_todo_complete_when_everything_is_completed(todo_tool):
    todo_tool.execute(
        action="create",
        todo_id="list-done",
        items=[
            {"task": "Task 1", "status": "completed"},
            {"task": "Task 2", "status": "completed"},
        ],
    )

    assert todo_tool.is_todo_complete("test-session", "list-done") is True


def test_is_todo_complete_ignores_a_corrupt_file(todo_tool):
    """A file we cannot read must never keep the harness looping."""
    path = todo_tool._get_todo_path("test-session", "list-corrupt")
    path.write_text("{not json", encoding="utf-8")

    assert todo_tool.is_todo_complete("test-session", "list-corrupt") is True


def test_is_todo_complete_does_not_read_metadata(todo_tool):
    """Completeness comes from the todo file alone, not the metadata mirror."""
    path = todo_tool._get_todo_path("test-session", "list-plain")
    path.write_text(
        json.dumps([{"task": "Task 1", "status": "completed"}]), encoding="utf-8"
    )
    metadata_path = todo_tool._metadata_handler._get_metadata_path("test-session")

    # No metadata was ever written for this list; the old metadata-based check
    # would read that absence as "incomplete".
    assert not metadata_path.exists()
    assert todo_tool.is_todo_complete("test-session", "list-plain") is True

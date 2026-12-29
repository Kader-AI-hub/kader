"""
Background task execution support for command line operations.

Provides the shared session-scoped task registry used by
:class:`~kader.tools.exec_commands.CommandExecutorTool` (when
``run_in_background=True``) and the companion ``check_task`` tool
(:class:`CheckTaskTool`) for polling status and reading a bounded log tail.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .base import BaseTool, ParameterSchema, ToolCategory

STANDALONE_SESSION_ID = "standalone"
DEFAULT_BACKGROUND_LIFETIME = 3600

# Background-task companion tools granted by default whenever an agent gets
# ``execute_command`` (by name or instance). Phase 2 appends ``list_tasks``.
BACKGROUND_COMPANION_TOOLS: dict[str, list[str]] = {
    "execute_command": ["check_task"],
}
DEFAULT_TAIL_LINES = 50
MAX_TAIL_LINES = 500
MAX_LOG_TAIL_BYTES = 32768
_REAPER_POLL_INTERVAL = 2.0


@dataclass
class BackgroundTask:
    """Metadata and live process handle for a running or finished task."""

    task_id: str
    command: str
    session_id: str
    pid: int
    process: subprocess.Popen
    log_path: Path
    started_at: float
    max_lifetime: float


# Registry is module-level because CommandExecutorTool instances are shared
# through the cached default registry across agents and turns.
_TASKS: dict[str, dict[str, BackgroundTask]] = {}
_TASKS_LOCK = threading.RLock()


def _session_bucket(session_id: str | None) -> str:
    """Normalize a session ID into a safe directory and registry key."""
    if not session_id:
        return STANDALONE_SESSION_ID
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "_", str(session_id))
    if not cleaned or cleaned in (".", ".."):
        return STANDALONE_SESSION_ID
    return cleaned


def _task_log_path(session_id: str, task_id: str) -> Path:
    """Return (and ensure parent directory of) a task's log file path."""
    log_dir = Path.home() / ".kader" / "memory" / "sessions" / session_id / "tasks"
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / f"{task_id}.log"


def _kill_process_group(pgid: int, sig: int = signal.SIGKILL) -> None:
    """Best-effort SIGKILL of a POSIX process group (pgid == leader pid)."""
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass
    except Exception:
        # Never let a reaper cleanup failure crash the background thread.
        pass


def _reap_after_lifetime(task: BackgroundTask) -> None:
    """Daemon loop enforcing a background task's max lifetime."""
    deadline = time.monotonic() + task.max_lifetime
    while True:
        if task.process.poll() is not None:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(remaining, _REAPER_POLL_INTERVAL))

    if task.process.poll() is None:
        _kill_process_group(task.pid)


def start_background_task(
    command: str,
    shell: str,
    session_id: str | None,
    max_lifetime: float = DEFAULT_BACKGROUND_LIFETIME,
) -> BackgroundTask:
    """Spawn a command detached and register it in the session's bucket.

    Args:
        command: Shell command to run.
        shell: Shell executable (e.g. ``/bin/bash``).
        session_id: Session ID owning the task (``None`` -> ``standalone``).
        max_lifetime: Seconds before the reaper kills the process group.

    Returns:
        The registered :class:`BackgroundTask`.
    """
    bucket = _session_bucket(session_id)

    with _TASKS_LOCK:
        task_id = uuid.uuid4().hex[:12]
        while task_id in _TASKS.get(bucket, {}):
            task_id = uuid.uuid4().hex[:12]

    log_path = _task_log_path(bucket, task_id)
    with open(log_path, "ab") as log_file:
        process = subprocess.Popen(
            command,
            shell=True,
            executable=shell,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    task = BackgroundTask(
        task_id=task_id,
        command=command,
        session_id=bucket,
        pid=process.pid,
        process=process,
        log_path=log_path,
        started_at=time.time(),
        max_lifetime=max_lifetime,
    )

    with _TASKS_LOCK:
        _TASKS.setdefault(bucket, {})[task_id] = task

    reaper = threading.Thread(
        target=_reap_after_lifetime,
        args=(task,),
        name=f"kader-bg-reaper-{task_id}",
        daemon=True,
    )
    reaper.start()
    return task


def find_background_task(task_id: str, session_id: str | None) -> BackgroundTask | None:
    """Find a task in the caller's session bucket (falling back to standalone).

    The standalone fallback allows a main agent and its sub-agents to see the
    same task when only one of them had a propagated session ID.
    """
    bucket = _session_bucket(session_id)
    with _TASKS_LOCK:
        task = _TASKS.get(bucket, {}).get(task_id)
        if task is None and bucket != STANDALONE_SESSION_ID:
            task = _TASKS.get(STANDALONE_SESSION_ID, {}).get(task_id)
        return task


def read_log_tail(log_path: Path, tail_lines: int = DEFAULT_TAIL_LINES) -> str:
    """Read at most MAX_LOG_TAIL_BYTES from the end and return tail_lines."""
    try:
        with open(log_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - MAX_LOG_TAIL_BYTES))
            data = f.read()
    except OSError:
        return ""

    text = data.decode("utf-8", errors="replace")
    lines = text.splitlines()
    return "\n".join(lines[-tail_lines:])


def _reset_tasks_for_tests() -> None:
    """Clear the module-level registry (intended for tests only)."""
    with _TASKS_LOCK:
        _TASKS.clear()


class CheckTaskTool(BaseTool[str]):
    """Tool to inspect the status and recent output of a background task."""

    def __init__(self) -> None:
        super().__init__(
            name="check_task",
            description=(
                "Check the status (running or exited with exit code) and recent "
                "log output of a background command started with execute_command "
                "(run_in_background=True). Returns a bounded tail of the log "
                "(last N lines, capped in bytes). Exit codes 143 (SIGTERM) and "
                "137 (SIGKILL) indicate the process was terminated, e.g. by "
                "`kill -- -<pid>`."
            ),
            parameters=[
                ParameterSchema(
                    name="task_id",
                    type="string",
                    description="Task ID returned by execute_command with run_in_background=True",
                ),
                ParameterSchema(
                    name="tail_lines",
                    type="integer",
                    description=f"Maximum number of log lines to return (default {DEFAULT_TAIL_LINES})",
                    required=False,
                    default=DEFAULT_TAIL_LINES,
                    minimum=1,
                    maximum=MAX_TAIL_LINES,
                ),
            ],
            category=ToolCategory.UTILITY,
            direct_execution=True,
        )

    def execute(self, **kwargs: Any) -> str:
        """Return status and a bounded log tail for ``task_id``."""
        task_id = kwargs.get("task_id", "")
        if not task_id:
            return "Error: task_id is required"

        tail_lines = kwargs.get("tail_lines", DEFAULT_TAIL_LINES)
        try:
            tail_lines = int(tail_lines)
        except (TypeError, ValueError):
            tail_lines = DEFAULT_TAIL_LINES
        tail_lines = max(1, min(tail_lines, MAX_TAIL_LINES))

        task = find_background_task(str(task_id), self._session_id)
        if task is None:
            return (
                f"Error: Unknown background task '{task_id}' "
                f"(session '{_session_bucket(self._session_id)}'). "
                "Only tasks started in the current process are tracked."
            )

        returncode = task.process.poll()
        parts = []
        if returncode is None:
            parts.append(f"Status: running\nTask ID: {task.task_id}")
        else:
            parts.append(
                f"Status: exited\nTask ID: {task.task_id}\nExit code: {returncode}"
            )

        parts.append(f"PID: {task.pid}")
        parts.append(f"Command: {task.command}")
        parts.append(f"Log file: {task.log_path}")

        tail = read_log_tail(task.log_path, tail_lines)
        parts.append(f"\nLast {tail_lines} lines of log:")
        parts.append(tail if tail else "(no output yet)")

        return "\n".join(parts)

    async def aexecute(self, **kwargs: Any) -> str:
        """Async execution (non-blocking status check; delegates to execute)."""
        return self.execute(**kwargs)

    def get_interruption_message(self, **kwargs: Any) -> str:
        """Get interruption message for user confirmation."""
        return f"check background task {kwargs.get('task_id', '')}".strip()


def _companion_factories() -> dict[str, Any]:
    """Map companion tool names to their tool classes."""
    return {"check_task": CheckTaskTool}


def companion_tool_names(tool_names: list[str]) -> list[str]:
    """Return ``tool_names`` with inherited companion tool names appended.

    Preserves the input order and never duplicates an already-listed name.
    """
    resolved = list(tool_names)
    seen = set(resolved)
    for name in tool_names:
        for companion in BACKGROUND_COMPANION_TOOLS.get(name, []):
            if companion not in seen:
                resolved.append(companion)
                seen.add(companion)
    return resolved


def ensure_background_companions(registry: Any) -> None:
    """Add any missing companion tools to a registry containing ``execute_command``.

    Used by ``BaseAgent`` so programmatic grants (``tools=[CommandExecutorTool()]``
    or a custom ``ToolRegistry``) inherit background tools just like allowlists.
    """
    for source, companions in BACKGROUND_COMPANION_TOOLS.items():
        if registry.get(source) is None:
            continue
        for companion_name in companions:
            if registry.get(companion_name) is not None:
                continue
            tool_cls = _companion_factories().get(companion_name)
            if tool_cls is None:
                continue
            try:
                registry.register(tool_cls())
            except ValueError:
                pass  # already registered

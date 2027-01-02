"""
Background task execution support for command line operations.

Provides the shared session-scoped task registry used by
:class:`~kader.tools.exec_commands.CommandExecutorTool` (when
``run_in_background=True``), the companion ``check_task`` and ``list_tasks``
tools (:class:`CheckTaskTool`, :class:`ListTasksTool`) for polling status and
listing tasks, and process-exit reaping helpers.
"""

from __future__ import annotations

import atexit
import ctypes
import os
import platform
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .base import BaseTool, ParameterSchema, ToolCategory

STANDALONE_SESSION_ID = "standalone"
DEFAULT_BACKGROUND_LIFETIME = 3600

# Windows constants (plain integers so they are safe on every platform).
_CREATE_NO_WINDOW = 0x08000000
_CREATE_NEW_PROCESS_GROUP = 0x00000200
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_JobObjectExtendedLimitInformation = 9

# Background-task companion tools granted by default whenever an agent gets
# ``execute_command`` (by name or instance).
BACKGROUND_COMPANION_TOOLS: dict[str, list[str]] = {
    "execute_command": ["check_task", "list_tasks"],
}
DEFAULT_TAIL_LINES = 50
MAX_TAIL_LINES = 500
MAX_LOG_TAIL_BYTES = 32768
_REAPER_POLL_INTERVAL = 2.0


class _JobObjectBasicLimitInformation(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", ctypes.c_uint32),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_uint32),
        ("AffinityLimit", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_uint32),
        ("SchedulingClass", ctypes.c_uint32),
    ]


class _IoCounters(ctypes.Structure):
    _fields_ = [(f"c{i}", ctypes.c_uint64) for i in range(6)]


class _JobObjectExtendedLimitInformation(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JobObjectBasicLimitInformation),
        ("IoInfo", _IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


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
    job_handle: int | None = None


# Registry is module-level because CommandExecutorTool instances are shared
# through the cached default registry across agents and turns.
_TASKS: dict[str, dict[str, BackgroundTask]] = {}
_TASKS_LOCK = threading.RLock()
_ATEXIT_REGISTERED = False


def _atexit_reap_handler() -> None:
    """Best-effort process-exit cleanup for non-CLI harness hosts."""
    try:
        reaped = reap_all_background_tasks()
        if reaped:
            print(
                f"Kader: stopped {len(reaped)} background task(s) on exit.",
                file=sys.stderr,
            )
    except Exception:
        pass


def _ensure_atexit_registered() -> None:
    global _ATEXIT_REGISTERED
    with _TASKS_LOCK:
        if not _ATEXIT_REGISTERED:
            atexit.register(_atexit_reap_handler)
            _ATEXIT_REGISTERED = True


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


def _kill_process_group(pgid: int) -> None:
    """Best-effort SIGKILL of a POSIX process group (pgid == leader pid)."""
    try:
        # Looked up here, not at import time: Windows has no SIGKILL.
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    except Exception:
        # Never let a reaper cleanup failure crash the background thread.
        pass


def _kernel32():
    """Return the kernel32 handle (only ever called on Windows)."""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = ctypes.c_void_p
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    k32.SetInformationJobObject.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    k32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    k32.TerminateJobObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    return k32


def _create_job_for_process(process: subprocess.Popen) -> int | None:
    """Create a Windows Job Object with KILL_ON_JOB_CLOSE and assign ``process``.

    Returns the job handle (int) on success, or ``None`` on failure (caller
    falls back to ``taskkill /T /F``). Only call on Windows.
    """
    k32 = None
    handle: int | None = None
    try:
        k32 = _kernel32()
        handle = k32.CreateJobObjectW(None, None)
        if not handle:
            return None
        info = _JobObjectExtendedLimitInformation()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = k32.SetInformationJobObject(
            ctypes.c_void_p(handle),
            _JobObjectExtendedLimitInformation,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            k32.CloseHandle(ctypes.c_void_p(handle))
            return None
        ok = k32.AssignProcessToJobObject(
            ctypes.c_void_p(handle), ctypes.c_void_p(int(process._handle))
        )
        if not ok:
            k32.CloseHandle(ctypes.c_void_p(handle))
            return None
        return int(handle)
    except Exception:
        if k32 is not None and handle:
            try:
                k32.CloseHandle(ctypes.c_void_p(handle))
            except Exception:
                pass
        return None


def _terminate_job(job_handle: int) -> None:
    """Best-effort TerminateJobObject on Windows."""
    try:
        k32 = _kernel32()
        k32.TerminateJobObject(ctypes.c_void_p(job_handle), 1)
    except Exception:
        pass


def _taskkill_tree(pid: int) -> None:
    """Fallback Windows kill of a process tree via ``taskkill /T /F``."""
    try:
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
            check=False,
        )
    except Exception:
        pass


def _kill_task_tree(task: BackgroundTask) -> None:
    """Kill a task's whole process tree using the platform mechanism."""
    job_handle = getattr(task, "job_handle", None)
    if job_handle is not None:
        _terminate_job(job_handle)
    elif platform.system().lower() == "windows":
        _taskkill_tree(task.pid)
    else:
        _kill_process_group(task.pid)


def _reap_after_lifetime(task: BackgroundTask) -> None:
    """Daemon watchdog enforcing max lifetime and cleaning leftover children.

    A background command can background inner processes (``sleep 303 & echo
    done``) and exit while its children keep running. As soon as the shell
    leader exits we terminate its process group immediately, rather than
    killing a stale pgid much later (PID reuse risk).
    """
    deadline = time.monotonic() + task.max_lifetime
    while True:
        if task.process.poll() is not None:
            _kill_task_tree(task)
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(remaining, _REAPER_POLL_INTERVAL))

    if task.process.poll() is None:
        _kill_task_tree(task)


_POSIX_SIGNAL_NAMES = {
    9: "SIGKILL",
    15: "SIGTERM",
    2: "SIGINT",
    3: "SIGQUIT",
    11: "SIGSEGV",
    13: "SIGPIPE",
}


def _format_exit_code(returncode: int) -> str:
    """Render an exit code in POSIX shell convention (128+n for signals).

    Uses explicit POSIX signal names so the output is identical regardless of
    the host's ``signal.Signals`` enum (Windows lacks SIGKILL, for example).
    """
    if returncode is not None and returncode < 0:
        sig = -returncode
        code = 128 + sig
        signame = _POSIX_SIGNAL_NAMES.get(sig)
        if signame is None:
            try:
                signame = signal.Signals(sig).name
            except ValueError:
                signame = f"signal {sig}"
        return f"{code} ({signame})"
    return str(returncode)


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

    is_windows = platform.system().lower() == "windows"
    log_path = _task_log_path(bucket, task_id)
    with open(log_path, "ab") as log_file:
        if is_windows:
            # Omit executable so subprocess uses the full %COMSPEC% path
            # (bare "cmd.exe" as lpApplicationName fails with WinError 2).
            process = subprocess.Popen(
                command,
                shell=True,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                creationflags=_CREATE_NO_WINDOW | _CREATE_NEW_PROCESS_GROUP,
            )
        else:
            process = subprocess.Popen(
                command,
                shell=True,
                executable=shell,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

    job_handle = _create_job_for_process(process) if is_windows else None
    task = BackgroundTask(
        task_id=task_id,
        command=command,
        session_id=bucket,
        pid=process.pid,
        process=process,
        log_path=log_path,
        started_at=time.time(),
        max_lifetime=max_lifetime,
        job_handle=job_handle,
    )

    with _TASKS_LOCK:
        _TASKS.setdefault(bucket, {})[task_id] = task

    _ensure_atexit_registered()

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


def list_background_tasks(session_id: str | None) -> list[BackgroundTask]:
    """List tasks for a session bucket, merging in standalone-bucket tasks.

    Uses the same visibility rule as ``find_background_task`` so ``list_tasks``
    and ``check_task`` never disagree on which tasks a session can see.
    """
    bucket = _session_bucket(session_id)
    buckets = [bucket]
    if bucket != STANDALONE_SESSION_ID:
        buckets.append(STANDALONE_SESSION_ID)

    with _TASKS_LOCK:
        by_id: dict[str, BackgroundTask] = {}
        for b in buckets:
            for task_id, task in _TASKS.get(b, {}).items():
                by_id.setdefault(task_id, task)
        return sorted(by_id.values(), key=lambda t: t.started_at)


def reap_all_background_tasks() -> list[BackgroundTask]:
    """Kill still-running background tasks across all session buckets.

    Used on CLI exit and via atexit as a safety net. Never raises; returns
    the tasks that were still running when reaping started.
    """
    reaped: list[BackgroundTask] = []
    try:
        with _TASKS_LOCK:
            tasks = [task for bucket in _TASKS.values() for task in bucket.values()]
    except Exception:
        return reaped

    for task in tasks:
        try:
            if task.process.poll() is None:
                _kill_task_tree(task)
                reaped.append(task)
        except Exception:
            pass
    return reaped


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
                "(last N lines, capped in bytes). On Linux/macOS, exit codes "
                "143 (SIGTERM) and 137 (SIGKILL) mean it was terminated (e.g. "
                "`kill -- -<pid>`); on Windows a terminated task has exit code 1."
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
                f"Status: exited\nTask ID: {task.task_id}\n"
                f"Exit code: {_format_exit_code(returncode)}"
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


class ListTasksTool(BaseTool[str]):
    """Tool to list background tasks visible to the current session."""

    def __init__(self) -> None:
        super().__init__(
            name="list_tasks",
            description=(
                "List background commands started with execute_command "
                "(run_in_background=True) for this session, showing task ID, "
                "status (running or exited with exit code), PID, and command. "
                "Use check_task(task_id=...) for log output. To stop a running "
                "task: `kill -- -<pid>` (Linux/macOS) or `taskkill /PID <pid> /T /F` (Windows)."
            ),
            parameters=[],
            category=ToolCategory.UTILITY,
            direct_execution=True,
        )

    def execute(self, **kwargs: Any) -> str:
        """Return a compact one-line-per-task summary for visible tasks."""
        tasks = list_background_tasks(self._session_id)
        bucket = _session_bucket(self._session_id)
        if not tasks:
            return f"No background tasks found (session '{bucket}')."

        lines = [f"Background tasks (session '{bucket}'):"]
        for task in tasks:
            returncode = task.process.poll()
            status = (
                "running"
                if returncode is None
                else f"exited (code {_format_exit_code(returncode)})"
            )
            short_cmd = " ".join(task.command.split())
            if len(short_cmd) > 80:
                short_cmd = short_cmd[:77] + "..."
            lines.append(f"- {task.task_id}: {status} | PID {task.pid} | {short_cmd}")

        stop_hint = (
            "taskkill /PID <pid> /T /F"
            if platform.system().lower() == "windows"
            else "kill -- -<pid>"
        )
        lines.append(f"Use check_task(task_id=...) for logs; stop with `{stop_hint}`.")
        return "\n".join(lines)

    async def aexecute(self, **kwargs: Any) -> str:
        """Async execution (non-blocking listing; delegates to execute)."""
        return self.execute(**kwargs)

    def get_interruption_message(self, **kwargs: Any) -> str:
        """Get interruption message for user confirmation."""
        return "list background tasks"


def _companion_factories() -> dict[str, Any]:
    """Map companion tool names to their tool classes."""
    return {"check_task": CheckTaskTool, "list_tasks": ListTasksTool}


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

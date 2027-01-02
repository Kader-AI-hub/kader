"""
Command Execution Tool for Agentic Operations.

This module provides a tool for executing command line operations safely.
It includes OS detection, PTY support for interactive commands, and
validation to ensure commands are appropriate for the host operating system.
"""

import os
import platform
import re
import subprocess
from typing import Any, Callable

from .background_tasks import (
    DEFAULT_BACKGROUND_LIFETIME,
    start_background_task,
)
from .base import (
    BaseTool,
    ParameterSchema,
    ToolCategory,
)


def _last_unquoted_ampersand(text: str) -> int | None:
    """Find the index of the last standalone unquoted ``&`` (ignoring ``&&``)."""
    in_single = False
    in_double = False
    escaped = False
    last: int | None = None
    for i, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and not in_single:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            continue
        if ch == "&" and not in_single and not in_double:
            prev_amp = i > 0 and text[i - 1] == "&"
            next_amp = i + 1 < len(text) and text[i + 1] == "&"
            if not prev_amp and not next_amp:
                last = i
    return last


def _strip_quoted_spans(text: str) -> str:
    """Replace quoted text and backslash-escaped characters with spaces."""
    out: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    for ch in text:
        if escaped:
            escaped = False
            out.append(" ")
            continue
        if ch == "\\" and not in_single:
            escaped = True
            out.append(" ")
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            out.append(" ")
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            out.append(" ")
            continue
        out.append(" " if (in_single or in_double) else ch)
    return "".join(out)


def _detect_shell_backgrounding(
    command: str, is_windows: bool = False
) -> tuple[bool, str, str]:
    """Detect shell daemonization idioms in a foreground command.

    Only command-position tokens and (on POSIX) unquoted trailing '&' are
    matched, so arguments like `grep disown f` or quoted text are not flagged.
    On Windows, `&` is a command separator, never backgrounding, so trailing-`&`
    detection is disabled there.

    Returns (detected, human-readable reason, suggested cleaned command).
    """
    stripped = command.strip()
    unquoted = _strip_quoted_spans(stripped)
    first = stripped.split()[0].lower() if stripped.split() else ""
    reason = ""
    cleaned = stripped

    if is_windows:
        start_of_segment = r"(?:^|[\n&|])\s*"
        if re.search(
            start_of_segment + r"start\b[^\n&|]*?\s/b(?:\s|$)", unquoted, re.I
        ):
            reason = "start /b"
        elif re.search(
            start_of_segment + r"start-(?:process|job)\b", stripped, re.I
        ) or (
            re.search(r"\b(?:powershell|pwsh)\b", unquoted, re.I)
            and re.search(r"\bstart-(?:process|job)\b", stripped, re.I)
        ):
            # Match on `stripped` so quoted -Command "Start-Process ..." is seen.
            reason = "PowerShell Start-Process/Start-Job"

        if reason:
            # Strip leading `start [/b] ["title"]` for a clean suggestion
            cleaned = re.sub(r"^\s*start\s+", "", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r"^/b\s+", "", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r'^"[^"]*"\s+', "", cleaned)
            cleaned = re.sub(r"^/b\s+", "", cleaned, flags=re.IGNORECASE)
        if not reason:
            return False, "", stripped
        return True, reason, cleaned

    start_of_segment = r"(?:^|[\n;&|])\s*"
    m = re.search(start_of_segment + r"(nohup|setsid)\b", unquoted)
    if m:
        reason = f"'{m.group(1)}'"
    elif re.search(start_of_segment + r"disown\b", unquoted):
        reason = "'disown'"
    elif re.search(start_of_segment + r"tmux\s+new(?:-session)?\b", unquoted):
        reason = "tmux session command"
    elif re.search(start_of_segment + r"screen\s+-\S*[dD][mM]\S*", unquoted):
        reason = "screen detach command"

    # Clean suggestion: strip leading nohup/setsid and trailing unquoted '&'
    if first in ("nohup", "setsid"):
        cleaned = cleaned[len(first) :].lstrip()

    amp_idx = _last_unquoted_ampersand(cleaned)
    has_trailing_amp = amp_idx is not None and cleaned[amp_idx + 1 :].strip() == ""
    if not reason and has_trailing_amp:
        reason = "trailing '&'"

    if not reason:
        return False, "", stripped

    if has_trailing_amp:
        cleaned = cleaned[:amp_idx].rstrip()

    return True, reason, cleaned


def _get_pty_module():
    """Get the appropriate PTY module for the current OS."""
    system = platform.system().lower()

    if system == "windows":
        try:
            import pywinpty

            return pywinpty
        except ImportError:
            return None
    else:
        return "pty"


class CommandExecutorTool(BaseTool[str]):
    """
    Tool to execute command line operations.

    Executes commands on the host system with OS-appropriate validation,
    PTY support for interactive commands, and safety checks.
    """

    _output_callback: Callable[[str], None] | None = None
    _input_callback: Callable[[], str | None] | None = None

    @classmethod
    def set_output_callback(cls, callback: Callable[[str], None] | None) -> None:
        """Set the output callback for streaming command output."""
        cls._output_callback = callback

    @classmethod
    def set_input_callback(cls, callback: Callable[[], str | None] | None) -> None:
        """Set the input callback for getting user input during command execution."""
        cls._input_callback = callback

    @classmethod
    def clear_callbacks(cls) -> None:
        """Clear both output and input callbacks."""
        cls._output_callback = None
        cls._input_callback = None

    def __init__(self) -> None:
        """
        Initialize the command executor tool.
        """
        super().__init__(
            name="execute_command",
            description=(
                "Execute a command line operation on the host system. "
                "Automatically validates commands against the host operating system. "
                "Supports interactive commands that require user input. "
                "For long-running commands (servers like FastAPI/uvicorn, watchers, "
                "test suites), ALWAYS use run_in_background=True plus check_task "
                "instead of shell backgrounding (POSIX: nohup, trailing '&', "
                "disown, tmux, screen; Windows: start /b, Start-Process) -- shell "
                "backgrounding is untracked and is refused with guidance. To stop "
                "a background task early: `kill -- -<pid>` (Linux/macOS) or "
                "`taskkill /PID <pid> /T /F` (Windows)."
            ),
            parameters=[
                ParameterSchema(
                    name="command",
                    type="string",
                    description="The command to execute on the host system",
                ),
                ParameterSchema(
                    name="timeout",
                    type="integer",
                    description=(
                        "Timeout for foreground commands in seconds (default 60). "
                        "For run_in_background=True, used as max lifetime only "
                        "when explicitly passed (otherwise defaults to 3600s)."
                    ),
                    required=False,
                    default=60,
                    minimum=1,
                    maximum=3600,
                ),
                ParameterSchema(
                    name="interactive",
                    type="boolean",
                    description="Run command in interactive mode with PTY (default True)",
                    required=False,
                    default=True,
                ),
                ParameterSchema(
                    name="run_in_background",
                    type="boolean",
                    description=(
                        "Run detached in the background and return immediately "
                        "with a task ID, PID, and log path instead of blocking "
                        "(default False). Use this instead of shell backgrounding "
                        "tricks (POSIX: nohup, '&', tmux; Windows: start /b, "
                        "Start-Process). Output goes to the log file; PTY mode "
                        "is bypassed. Supported on Linux, macOS, and Windows. "
                        "Poll with check_task, list with list_tasks; stop early "
                        "with `kill -- -<pid>` (POSIX) or `taskkill /PID <pid> /T /F` (Windows)."
                    ),
                    required=False,
                    default=False,
                ),
            ],
            category=ToolCategory.UTILITY,
        )

        self._host_os = platform.system().lower()
        self._shell = self._get_default_shell()
        self._pty_module = _get_pty_module()

    def _get_default_shell(self) -> str:
        """Get the appropriate shell for the current OS."""
        if self._host_os == "windows":
            return "cmd.exe"
        else:
            return "/bin/bash"

    def _is_command_valid_for_os(self, command: str) -> tuple[bool, str]:
        """
        Check if a command is valid for the current operating system.

        Args:
            command: The command to validate

        Returns:
            Tuple of (valid, reason) where reason explains why invalid
        """
        command_parts = command.strip().split()
        if not command_parts:
            return False, "Empty command"

        first_part = command_parts[0].lower()

        if self._host_os == "windows":
            unix_commands = [
                "ls",
                "grep",
                "awk",
                "sed",
                "find",
                "chmod",
                "chown",
                "cp",
                "mv",
                "rm",
                "mkdir",
                "rmdir",
                "touch",
                "cat",
                "head",
                "tail",
                "wc",
                "sort",
                "uniq",
                "ps",
                "kill",
                "top",
                "df",
                "du",
                "which",
                "whoami",
                "uname",
                "pwd",
                "man",
                "tar",
                "zip",
                "unzip",
                "curl",
                "wget",
            ]

            if first_part in unix_commands:
                return False, (
                    f"The command '{first_part}' is a Unix/Linux command "
                    "and may not be available on Windows. Consider using "
                    f"PowerShell or Windows equivalent command."
                )
        else:
            windows_commands = [
                "dir",
                "copy",
                "move",
                "del",
                "ren",
                "md",
                "rd",
                "cls",
                "ver",
                "vol",
                "label",
                "attrib",
                "xcopy",
                "robocopy",
                "ipconfig",
                "netstat",
                "tasklist",
                "taskkill",
            ]

            if first_part in windows_commands:
                return False, (
                    f"The command '{first_part}' is a Windows command "
                    "and may not be available on this system. Consider using "
                    f"Unix equivalent command."
                )

            if first_part in [
                "get-command",
                "get-help",
                "get-process",
                "stop-process",
                "get-service",
                "start-service",
            ]:
                return False, (
                    f"The command '{first_part}' is a PowerShell command "
                    "and may not be available on this Unix-like system."
                )

        return True, ""

    def _execute_with_pty(
        self,
        command: str,
        timeout: int,
        output_callback: Callable[[str], None] | None = None,
        input_callback: Callable[[], str | None] | None = None,
    ) -> tuple[int, str]:
        """
        Execute command using PTY for interactive support.

        Args:
            command: The command to execute
            timeout: Timeout in seconds
            output_callback: Optional callback for streaming output
            input_callback: Optional callback to get user input when needed

        Returns:
            Tuple of (return_code, captured_output)
        """
        import time

        try:
            import pty
        except ImportError:
            # `pty` imports POSIX-only `termios`; fall back when unavailable.
            return self._execute_direct(command, timeout, output_callback)

        captured_output = []
        master_fd, slave_fd = pty.openpty()

        env = os.environ.copy()
        env["TERM"] = "xterm-256color"

        kwargs = {
            "executable": self._shell,
            "env": env,
            "shell": True,
        }

        try:
            process = subprocess.Popen(
                command,
                stdin=slave_fd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                **kwargs,
            )
        finally:
            os.close(slave_fd)

        os.close(master_fd)

        start_time = time.time()
        output_buffer = ""

        stdout = process.stdout
        assert stdout is not None

        while True:
            if timeout > 0 and time.time() - start_time > timeout:
                process.terminate()
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    process.kill()
                raise subprocess.TimeoutExpired(
                    command, timeout, "".join(captured_output).encode()
                )

            line = stdout.readline()
            if line:
                captured_output.append(line)
                output_buffer += line
                if output_callback:
                    output_callback(line)
            elif process.poll() is not None:
                break

        process.wait()
        return process.returncode, "".join(captured_output).strip()

    def _execute_with_winpty(
        self,
        command: str,
        timeout: int,
        output_callback: Callable[[str], None] | None = None,
        input_callback: Callable[[], str | None] | None = None,
    ) -> tuple[int, str]:
        """
        Execute command using pywinpty on Windows.

        Args:
            command: The command to execute
            timeout: Timeout in seconds
            output_callback: Optional callback for streaming output
            input_callback: Optional callback to get user input when needed

        Returns:
            Tuple of (return_code, captured_output)
        """
        import time

        if self._pty_module is None:
            return self._execute_direct(command, timeout, output_callback)

        try:
            import pywinpty
        except ImportError:
            return self._execute_direct(command, timeout, output_callback)

        captured_output = []
        cols, rows = 80, 24

        try:
            pty = pywinpty.PTY(width=cols, height=rows, visible=False)
        except Exception:
            return self._execute_direct(command, timeout, output_callback)

        try:
            process = pty.spawn(self._shell, ["-c", command])
        except Exception:
            return self._execute_direct(command, timeout, output_callback)

        start_time = time.time()

        while True:
            if timeout > 0 and time.time() - start_time > timeout:
                pty.terminate()
                raise subprocess.TimeoutExpired(
                    command, timeout, "".join(captured_output).encode()
                )

            try:
                data = process.read(blocking=False)
                if data:
                    captured_output.append(data)
                    if output_callback:
                        output_callback(data)
            except Exception:
                pass

            if not process.isalive():
                break

            time.sleep(0.05)

        returncode = process.exitstatus
        return returncode, "".join(captured_output).strip()

    def _execute_direct(
        self,
        command: str,
        timeout: int,
        output_callback: Callable[[str], None] | None = None,
    ) -> tuple[int, str]:
        """
        Execute command directly without PTY (fallback or non-interactive mode).

        Args:
            command: The command to execute
            timeout: Timeout in seconds
            output_callback: Optional callback for streaming output

        Returns:
            Tuple of (return_code, captured_output)
        """
        import time
        from queue import Empty, Queue
        from threading import Thread

        kwargs = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "shell": True,
        }

        if self._host_os != "windows":
            kwargs["executable"] = self._shell

        process = subprocess.Popen(command, **kwargs)
        captured_output = []

        q = Queue()

        def enqueue_output(out, queue):
            for line in out:
                queue.put(line)
            try:
                out.close()
            except AttributeError:
                pass

        t = Thread(target=enqueue_output, args=(process.stdout, q))
        t.daemon = True
        t.start()

        start_time = time.time()

        while True:
            if timeout > 0 and time.time() - start_time > timeout:
                process.terminate()
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    process.kill()
                raise subprocess.TimeoutExpired(
                    command, timeout, "".join(captured_output).encode()
                )

            try:
                line = q.get(timeout=0.1)
                captured_output.append(line)
                if output_callback:
                    output_callback(line)
            except Empty:
                if process.poll() is not None and not t.is_alive():
                    break

        t.join(timeout=1)
        process.wait()

        return process.returncode, "".join(captured_output).strip()

    def _execute_in_background(self, command: str, timeout: Any) -> str:
        """Spawn a command detached in a new session/process group (or Windows job)."""
        if timeout is None:
            max_lifetime = float(DEFAULT_BACKGROUND_LIFETIME)
        else:
            try:
                max_lifetime = float(timeout)
            except (TypeError, ValueError):
                return f"Error: Invalid timeout '{timeout}' for background task"
            if max_lifetime <= 0:
                return "Error: timeout must be positive for background tasks"

        try:
            task = start_background_task(
                command=command,
                shell=self._shell,
                session_id=self._session_id,
                max_lifetime=max_lifetime,
            )
        except Exception as e:
            return f"Execution Error: {str(e)}"

        lifetime_str = int(max_lifetime) if max_lifetime.is_integer() else max_lifetime
        if platform.system().lower() == "windows":
            stop_hint = f"taskkill /PID {task.pid} /T /F"
        else:
            stop_hint = f"kill -- -{task.pid} (or kill -9 -- -{task.pid} to force)"
        return (
            f"Background task started (task_id: {task.task_id})\n"
            f"Task ID: {task.task_id}\n"
            f"PID: {task.pid}\n"
            f"Log file: {task.log_path}\n"
            f"Max lifetime: {lifetime_str} seconds\n\n"
            "The command is running detached; this turn was not blocked. "
            f'Poll status and output with check_task(task_id="{task.task_id}").\n'
            f"To stop it early, run: {stop_hint}"
        )

    def execute(self, **kwargs: Any) -> str:
        """
        Execute a command on the host system.

        Args:
            **kwargs: Tool arguments:
                command: The command to execute (required)
                timeout: Timeout in seconds (default 60; background max
                    lifetime when explicitly passed)
                interactive: Run with PTY (default True)
                run_in_background: Spawn detached and return task ID + log path
                output_callback: Callback for streaming output
                input_callback: Callback for user input

        Returns:
            Command execution output as string
        """
        command = kwargs.get("command", "")
        timeout = kwargs.get("timeout", 60)
        interactive = kwargs.get("interactive", True)
        run_in_background = kwargs.get("run_in_background", False)

        output_callback = kwargs.get("output_callback") or type(self)._output_callback
        input_callback = kwargs.get("input_callback") or type(self)._input_callback

        if not command:
            return "Error: command is required"

        is_valid, reason = self._is_command_valid_for_os(command)
        if not is_valid:
            return f"Validation Error: {reason}"

        if run_in_background:
            return self._execute_in_background(command, kwargs.get("timeout"))

        is_win = self._host_os == "windows"
        has_bg_idiom, bg_reason, cleaned_command = _detect_shell_backgrounding(
            command, is_windows=is_win
        )
        if has_bg_idiom:
            stop_hint = "taskkill /PID <pid> /T /F" if is_win else "`kill -- -<pid>`"
            return (
                f"Guidance: shell backgrounding detected ({bg_reason}) in a "
                "foreground command. Untracked background processes cannot be "
                "polled with check_task, may freeze the turn, and are not reaped "
                "on session exit. Re-run with background mode instead:\n"
                f"  execute_command(command={cleaned_command!r}, "
                "run_in_background=True)\n"
                "Background tasks return a task ID, PID, and log path; poll "
                "with check_task, list with list_tasks, and stop with "
                f"{stop_hint}."
            )

        use_pty = interactive

        if interactive and self._pty_module is None and self._host_os == "windows":
            use_pty = False

        try:
            if use_pty and self._host_os == "windows":
                returncode, output = self._execute_with_winpty(
                    command,
                    timeout,
                    output_callback,
                    input_callback,
                )
            elif use_pty:
                returncode, output = self._execute_with_pty(
                    command,
                    timeout,
                    output_callback,
                    input_callback,
                )
            else:
                returncode, output = self._execute_direct(
                    command,
                    timeout,
                    output_callback,
                )

            if returncode == 0:
                if output:
                    return f"Command executed successfully:\n{output}"
                else:
                    return "Command executed successfully (no output)"
            else:
                output_parts = [f"Command failed with exit code {returncode}"]
                if output:
                    output_parts.append(output)

                return (
                    ":\n".join(output_parts)
                    if len(output_parts) > 1
                    else output_parts[0]
                )

        except subprocess.TimeoutExpired:
            return f"Command timed out after {timeout} seconds"
        except Exception as e:
            return f"Execution Error: {str(e)}"

    async def aexecute(self, **kwargs: Any) -> str:
        """
        Async version of execute.

        Args:
            **kwargs: Tool arguments (same as execute)

        Returns:
            Command execution output as string
        """
        import asyncio

        # Background spawns return immediately and bypass the thread pool.
        if kwargs.get("run_in_background", False):
            return self.execute(**kwargs)

        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, lambda: self.execute(**kwargs))
        return result

    def get_interruption_message(self, **kwargs: Any) -> str:
        """Get interruption message for user confirmation."""
        command = kwargs.get("command", "")
        return f"execute {self.name}: {command}"

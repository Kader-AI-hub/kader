"""
Unit tests for the command execution tools functionality.
"""

import subprocess
import sys
import time
from unittest.mock import Mock, patch

import pytest

from kader.tools.exec_commands import CommandExecutorTool


class TestCommandExecutorTool:
    """Test cases for CommandExecutorTool."""

    def test_initialization(self):
        """Test CommandExecutorTool initialization."""
        tool = CommandExecutorTool()

        assert tool.name == "execute_command"
        assert "Execute a command line operation" in tool.description
        assert tool.schema.category == "utility"

        # Check parameters
        params = {param.name: param for param in tool.schema.parameters}
        assert "command" in params
        assert "timeout" in params
        assert params["command"].type == "string"
        assert params["timeout"].type == "integer"
        assert params["timeout"].default == 60
        assert params["timeout"].minimum == 1
        assert params["timeout"].maximum == 3600

    def test_get_default_shell_windows(self):
        """Test getting default shell on Windows."""
        with patch("platform.system", return_value="Windows"):
            tool = CommandExecutorTool()
            assert tool._shell == "cmd.exe"

    def test_get_default_shell_unix(self):
        """Test getting default shell on Unix-like systems."""
        with patch("platform.system", return_value="Linux"):
            tool = CommandExecutorTool()
            assert tool._shell == "/bin/bash"

        with patch("platform.system", return_value="Darwin"):
            tool = CommandExecutorTool()
            assert tool._shell == "/bin/bash"

    def test_is_command_valid_for_os_windows_with_unix_command(self):
        """Test command validation on Windows with Unix command."""
        with patch("platform.system", return_value="Windows"):
            tool = CommandExecutorTool()

            is_valid, reason = tool._is_command_valid_for_os("ls -la")

            assert is_valid is False
            assert "Unix/Linux command" in reason
            assert "PowerShell" in reason

    def test_is_command_valid_for_os_unix_with_windows_command(self):
        """Test command validation on Unix with Windows command."""
        with patch("platform.system", return_value="Linux"):
            tool = CommandExecutorTool()

            is_valid, reason = tool._is_command_valid_for_os("dir")

            assert is_valid is False
            assert "Windows command" in reason
            assert "Unix equivalent" in reason

    def test_is_command_valid_for_os_unix_with_powershell_command(self):
        """Test command validation on Unix with PowerShell command."""
        with patch("platform.system", return_value="Linux"):
            tool = CommandExecutorTool()

            is_valid, reason = tool._is_command_valid_for_os("Get-Process")

            assert is_valid is False
            assert "PowerShell command" in reason

    def test_is_command_valid_for_os_valid_commands(self):
        """Test command validation with valid commands."""
        with patch("platform.system", return_value="Linux"):
            tool = CommandExecutorTool()

            # Test valid Unix command
            is_valid, reason = tool._is_command_valid_for_os("echo hello")
            assert is_valid is True
            assert reason == ""

        with patch("platform.system", return_value="Windows"):
            tool = CommandExecutorTool()

            # Test valid Windows command
            is_valid, reason = tool._is_command_valid_for_os("echo hello")
            assert is_valid is True
            assert reason == ""

    def test_is_command_valid_for_os_empty_command(self):
        """Test command validation with empty command."""
        with patch("platform.system", return_value="Linux"):
            tool = CommandExecutorTool()

            is_valid, reason = tool._is_command_valid_for_os("")

            assert is_valid is False
            assert "Empty command" in reason

    @patch("platform.system")
    @patch("subprocess.Popen")
    def test_execute_success(self, mock_subprocess_popen, mock_platform_system):
        """Test successful command execution."""
        # Mock platform and subprocess
        mock_platform_system.return_value = "Linux"
        mock_process = Mock()
        mock_process.returncode = 0
        mock_process.stdout = ["Command output\n"]
        mock_process.poll.return_value = 0
        mock_subprocess_popen.return_value = mock_process

        tool = CommandExecutorTool()
        result = tool.execute(command="echo hello", timeout=10, interactive=False)

        # Verify subprocess was called correctly
        mock_subprocess_popen.assert_called_once_with(
            "echo hello",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            shell=True,
            executable="/bin/bash",
        )

        # Verify the result
        assert "Command executed successfully" in result
        assert "Command output" in result

    @patch("platform.system")
    @patch("subprocess.Popen")
    def test_execute_success_windows(self, mock_subprocess_popen, mock_platform_system):
        """Test successful command execution on Windows."""
        # Mock platform and subprocess
        mock_platform_system.return_value = "Windows"
        mock_process = Mock()
        mock_process.returncode = 0
        mock_process.stdout = ["Windows output\n"]
        mock_process.poll.return_value = 0
        mock_subprocess_popen.return_value = mock_process

        tool = CommandExecutorTool()
        result = tool.execute(command="echo hello")

        # Verify subprocess was called correctly for Windows
        mock_subprocess_popen.assert_called_once_with(
            "echo hello",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            shell=True,
        )

        # Verify the result
        assert "Command executed successfully" in result
        assert "Windows output" in result

    @patch("platform.system")
    @patch("subprocess.Popen")
    def test_execute_command_failed(self, mock_subprocess_popen, mock_platform_system):
        """Test command execution that fails."""
        # Mock platform and subprocess
        mock_platform_system.return_value = "Linux"
        mock_process = Mock()
        mock_process.returncode = 1
        mock_process.stdout = ["Command failed\n"]
        mock_process.poll.return_value = 1
        mock_subprocess_popen.return_value = mock_process

        tool = CommandExecutorTool()
        result = tool.execute(command="invalid_command", interactive=False)

        # Verify the result
        assert "Command failed with exit code 1" in result
        assert "Command failed" in result

    @patch("platform.system")
    @patch("subprocess.Popen")
    def test_execute_command_failed_with_output(
        self, mock_subprocess_popen, mock_platform_system
    ):
        """Test command execution that fails but has stdout."""
        # Mock platform and subprocess
        mock_platform_system.return_value = "Linux"
        mock_process = Mock()
        mock_process.returncode = 2
        mock_process.stdout = ["Partial output\n", "Error message\n"]
        mock_process.poll.return_value = 2
        mock_subprocess_popen.return_value = mock_process

        tool = CommandExecutorTool()
        result = tool.execute(command="problematic_command", interactive=False)

        # Verify the result includes both stdout and stderr (which are merged in Popen)
        assert "Command failed with exit code 2" in result
        assert "Partial output" in result
        assert "Error message" in result

    @patch("platform.system")
    @patch("subprocess.Popen")
    def test_execute_command_no_output(
        self, mock_subprocess_popen, mock_platform_system
    ):
        """Test command execution with no output."""
        # Mock platform and subprocess
        mock_platform_system.return_value = "Linux"
        mock_process = Mock()
        mock_process.returncode = 0
        mock_process.stdout = []
        mock_process.poll.return_value = 0
        mock_subprocess_popen.return_value = mock_process

        tool = CommandExecutorTool()
        result = tool.execute(command="no_output_command", interactive=False)

        # Verify the result
        assert "Command executed successfully (no output)" in result

    @patch("platform.system")
    @patch("subprocess.Popen")
    def test_execute_command_timeout(self, mock_subprocess_popen, mock_platform_system):
        """Test command execution that times out."""
        # Mock platform and subprocess
        mock_platform_system.return_value = "Linux"
        mock_process = Mock()
        mock_process.stdout = []
        mock_process.poll.return_value = None  # Process is still running
        mock_subprocess_popen.return_value = mock_process

        # We need to simulate the slow process by making the real time pass faster or wait,
        # but time.time() is used, so we need to patch time.time
        with patch("time.time") as mock_time:
            # First call is start time, second is in loop check
            mock_time.side_effect = [100.0, 110.0]
            tool = CommandExecutorTool()
            result = tool.execute(command="slow_command", timeout=5, interactive=False)

        # Verify the result
        assert "Command timed out after 5 seconds" in result

    @patch("platform.system")
    @patch("subprocess.Popen")
    def test_execute_command_exception(
        self, mock_subprocess_popen, mock_platform_system
    ):
        """Test command execution that raises an exception."""
        # Mock platform and subprocess to raise a general exception
        mock_platform_system.return_value = "Linux"
        mock_subprocess_popen.side_effect = Exception("Unexpected error")

        tool = CommandExecutorTool()
        result = tool.execute(command="error_command")

        # Verify the result
        assert "Execution Error: Unexpected error" in result

    @patch("platform.system")
    @patch("subprocess.Popen")
    def test_execute_invalid_command_windows(
        self, mock_subprocess_popen, mock_platform_system
    ):
        """Test executing an invalid command on Windows."""
        mock_platform_system.return_value = "Windows"

        tool = CommandExecutorTool()
        result = tool.execute(command="ls -la")  # Unix command on Windows

        # Should fail validation before execution
        assert "Validation Error" in result
        assert "Unix/Linux command" in result
        assert "PowerShell" in result

        # subprocess.Popen should not be called
        mock_subprocess_popen.assert_not_called()

    @patch("platform.system")
    @patch("subprocess.Popen")
    def test_execute_invalid_command_unix(
        self, mock_subprocess_popen, mock_platform_system
    ):
        """Test executing an invalid command on Unix."""
        mock_platform_system.return_value = "Linux"

        tool = CommandExecutorTool()
        result = tool.execute(command="dir")  # Windows command on Unix

        # Should fail validation before execution
        assert "Validation Error" in result
        assert "Windows command" in result
        assert "Unix equivalent" in result

        # subprocess.Popen should not be called
        mock_subprocess_popen.assert_not_called()

    @patch("platform.system")
    @patch("subprocess.Popen")
    @pytest.mark.asyncio
    async def test_aexecute(self, mock_subprocess_popen, mock_platform_system):
        """Test asynchronous command execution."""
        # Mock platform and subprocess
        mock_platform_system.return_value = "Linux"
        mock_process = Mock()
        mock_process.returncode = 0
        mock_process.stdout = ["Async output\n"]
        mock_process.poll.return_value = 0
        mock_subprocess_popen.return_value = mock_process

        tool = CommandExecutorTool()
        result = await tool.aexecute(
            command="echo async", timeout=15, interactive=False
        )

        # Verify the result
        assert "Command executed successfully" in result
        assert "Async output" in result

    @patch("platform.system")
    @patch("subprocess.Popen")
    def test_execute_pty_unavailable_falls_back_to_direct(
        self, mock_subprocess_popen, mock_platform_system
    ):
        """Fall back to direct execution when the pty module cannot be imported.

        Simulates the Windows path where `import pty` raises ImportError (via
        termios), ensuring the import error never leaks to the user.
        """
        mock_platform_system.return_value = "Linux"
        mock_subprocess_popen.side_effect = Exception("Unexpected error")

        tool = CommandExecutorTool()
        with patch.dict(sys.modules, {"pty": None}):
            result = tool.execute(command="error_command")

        assert "Execution Error: Unexpected error" in result
        assert "No module named" not in result
        assert "termios" not in result

    @patch("platform.system")
    def test_execute_windows_interactive_dispatches_to_winpty(
        self, mock_platform_system
    ):
        """On Windows interactive execution dispatches to winpty, not pty."""
        mock_platform_system.return_value = "Windows"
        tool = CommandExecutorTool()
        tool._pty_module = Mock()

        with (
            patch.object(
                tool, "_execute_with_winpty", return_value=(0, "winpty out")
            ) as mock_winpty,
            patch.object(tool, "_execute_with_pty") as mock_pty,
        ):
            result = tool.execute(command="dir", interactive=True)

        assert result == "Command executed successfully:\nwinpty out"
        mock_winpty.assert_called_once()
        mock_pty.assert_not_called()

    @patch("subprocess.Popen")
    def test_execute_with_winpty_fallback_when_module_missing(
        self, mock_subprocess_popen
    ):
        """_execute_with_winpty falls back to direct when pywinpty is missing."""
        mock_process = Mock()
        mock_process.returncode = 0
        mock_process.stdout = ["Fallback output\n"]
        mock_process.poll.return_value = 0
        mock_subprocess_popen.return_value = mock_process

        with patch("platform.system", return_value="Windows"):
            tool = CommandExecutorTool()
        tool._pty_module = None

        returncode, output = tool._execute_with_winpty("echo hi", 10)

        assert returncode == 0
        assert "Fallback output" in output


@pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX shell commands")
class TestRealCommands:
    """Commands that really run, with and without a PTY."""

    @pytest.mark.parametrize("interactive", [True, False])
    @pytest.mark.parametrize("command", ["sleep 6", "echo started; sleep 6"])
    def test_timeout_stops_a_command_that_goes_silent(self, interactive, command):
        """No output must not hold back the timeout."""
        started = time.monotonic()

        result = CommandExecutorTool().execute(
            command=command, timeout=1, interactive=interactive
        )

        assert result == "Command timed out after 1 seconds"
        assert time.monotonic() - started < 4

    @pytest.mark.parametrize("interactive", [True, False])
    def test_output_is_streamed_and_returned(self, interactive):
        """Every line reaches the callback, in order, and the exit code counts."""
        lines = []

        result = CommandExecutorTool().execute(
            command="echo one; echo two >&2; exit 3",
            timeout=10,
            interactive=interactive,
            output_callback=lines.append,
        )

        assert lines == ["one\n", "two\n"]
        assert result == "Command failed with exit code 3:\none\ntwo"

    @pytest.mark.parametrize("interactive", [True, False])
    def test_a_byte_that_is_not_text_does_not_lose_the_output(self, interactive):
        """What comes after it is still returned."""
        result = CommandExecutorTool().execute(
            command=r"printf 'one\n\377\n'; echo end",
            timeout=10,
            interactive=interactive,
        )

        assert result.startswith("Command executed successfully:\none\n")
        assert result.endswith("end")

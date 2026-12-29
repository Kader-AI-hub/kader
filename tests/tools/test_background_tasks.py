"""
Unit and integration tests for background command execution and check_task.
"""

import os
import platform
import re
import signal
import subprocess
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from kader.tools import CheckTaskTool, CommandExecutorTool, get_default_registry
from kader.tools import background_tasks as bt


@pytest.fixture(autouse=True)
def clean_task_registry():
    """Isolate the module-level task registry across tests and stop reapers."""
    bt._reset_tasks_for_tests()
    yield
    with bt._TASKS_LOCK:
        for bucket in bt._TASKS.values():
            for task in bucket.values():
                if isinstance(task.process, Mock):
                    task.process.poll.return_value = 0
    bt._reset_tasks_for_tests()

    # Reset shared cached-registry tool session state to avoid cross-test leaks
    from kader.tools import get_cached_default_registry

    for name in ("execute_command", "check_task"):
        cached_tool = get_cached_default_registry().get(name)
        if cached_tool is not None:
            cached_tool.set_session_id(None)


def _mock_running_process(pid: int = 4242) -> Mock:
    proc = Mock()
    proc.pid = pid
    proc.poll.return_value = None
    return proc


def _spawn(tool: CommandExecutorTool, command: str = "sleep 30", **extra) -> str:
    with (
        patch("platform.system", return_value="Linux"),
        patch("subprocess.Popen") as popen_mock,
    ):
        popen_mock.return_value = _mock_running_process()
        result = tool.execute(command=command, run_in_background=True, **extra)
        assert popen_mock.call_args is not None, result
        return result


class TestBackgroundSpawn:
    def test_initialization_and_registry(self):
        cmd_tool = CommandExecutorTool()
        params = {p.name: p for p in cmd_tool.schema.parameters}
        assert "run_in_background" in params
        assert params["run_in_background"].type == "boolean"
        assert params["run_in_background"].required is False
        assert params["run_in_background"].default is False

        check_tool = CheckTaskTool()
        assert check_tool.name == "check_task"
        assert check_tool._direct_execution is True

        registry = get_default_registry()
        assert registry.get("execute_command") is not None
        assert registry.get("check_task") is not None

    def test_background_spawn_returns_immediately_with_ids_and_log(self):
        tool = CommandExecutorTool()
        with patch.object(tool, "_execute_with_pty") as mock_pty:
            result = _spawn(tool, interactive=True)

        mock_pty.assert_not_called()
        assert "Background task started" in result
        match = re.search(r"Task ID: (\w+)", result)
        assert match is not None
        task_id = match.group(1)
        assert "PID: 4242" in result
        expected_log = bt._task_log_path("standalone", task_id)
        assert str(expected_log) in result
        assert expected_log.exists()
        assert "kill -- -4242" in result

    @patch("platform.system", return_value="Linux")
    @patch("subprocess.Popen")
    def test_popen_args_and_start_new_session(self, mock_popen, _mock_system):
        proc = _mock_running_process()
        mock_popen.return_value = proc
        tool = CommandExecutorTool()
        result = tool.execute(command="npm run dev", run_in_background=True)

        assert "Background task started" in result
        mock_popen.assert_called_once()
        _, kwargs = mock_popen.call_args
        assert kwargs["start_new_session"] is True
        assert kwargs["shell"] is True
        assert kwargs["executable"] == "/bin/bash"
        assert kwargs["stdin"] == subprocess.DEVNULL
        assert kwargs["stderr"] == subprocess.STDOUT
        # stdout is the log file handle, never PIPE
        assert hasattr(kwargs["stdout"], "name")
        assert kwargs["stdout"].name.endswith(".log")

    def test_stdout_and_stderr_append_to_log_file(self, mock_kader_home):
        tool = CommandExecutorTool()
        tool.set_session_id("sess-log")
        task = bt.start_background_task(
            "echo hi", "/bin/bash", "sess-log"
        )  # real spawn for real fd redirection

        try:
            # Real process writes to the log; poll until data flushed or exited.
            task.process.wait(timeout=10)
            check_tool = CheckTaskTool()
            check_tool.set_session_id("sess-log")
            out = check_tool.execute(task_id=task.task_id)
            assert "exited" in out
            assert "Exit code: 0" in out
            assert "hi" in out
        finally:
            bt._reset_tasks_for_tests()

    @patch("platform.system", return_value="Windows")
    @patch("subprocess.Popen")
    def test_windows_background_returns_clear_error(self, mock_popen, _mock_sys):
        tool = CommandExecutorTool()
        result = tool.execute(command="npm run dev", run_in_background=True)
        assert result.startswith("Execution Error:")
        assert "Windows" in result
        mock_popen.assert_not_called()

    def test_foreground_behavior_unchanged(self):
        tool = CommandExecutorTool()
        with (
            patch("platform.system", return_value="Linux"),
            patch("subprocess.Popen") as mock_popen,
        ):
            proc = _mock_running_process()
            proc.returncode = 0
            proc.stdout = ["hello\n"]
            proc.poll.return_value = 0
            mock_popen.return_value = proc

            result = tool.execute(command="echo hello", interactive=False)
            assert "Command executed successfully" in result
            _, kwargs = mock_popen.call_args
            assert "start_new_session" not in kwargs
            assert kwargs["stdout"] == subprocess.PIPE

    @pytest.mark.asyncio
    @patch("platform.system", return_value="Linux")
    @patch("subprocess.Popen")
    async def test_aexecute_background_bypasses_executor(self, mock_popen, _mock_sys):
        mock_popen.return_value = _mock_running_process()
        tool = CommandExecutorTool()
        with patch("asyncio.get_event_loop") as mock_loop:
            result = await tool.aexecute(command="sleep 30", run_in_background=True)
        mock_loop.assert_not_called()
        assert "Background task started" in result

    def test_no_session_id_uses_standalone_bucket(self):
        task = bt.start_background_task("sleep 1", "/bin/bash", None, max_lifetime=60)
        assert task.session_id == "standalone"
        assert "/standalone/tasks/" in str(task.log_path)

    def test_session_scoping_and_standalone_fallback(self, mock_kader_home):
        with (
            patch("platform.system", return_value="Linux"),
            patch("subprocess.Popen") as mock_popen,
        ):
            mock_popen.return_value = _mock_running_process()
            tool = CommandExecutorTool()
            tool.set_session_id("sess-a")
            result = tool.execute(command="sleep 30", run_in_background=True)
            task_id = re.search(r"Task ID: (\w+)", result).group(1)

            # Same session sees it.
            same_session_check = CheckTaskTool()
            same_session_check.set_session_id("sess-a")
            assert "Status: running" in same_session_check.execute(task_id=task_id)

            # A different named session cannot see sess-a's tasks.
            other_session_check = CheckTaskTool()
            other_session_check.set_session_id("sess-b")
            assert "Error:" in other_session_check.execute(task_id=task_id)

            # A task started with no session ID is visible from another session too.
            standalone_task = bt.start_background_task("sleep 1", "/bin/bash", None)
            found = bt.find_background_task(standalone_task.task_id, "sess-other")
            assert found is standalone_task

    def test_unknown_task_id_returns_clear_error(self):
        check = CheckTaskTool()
        result = check.execute(task_id="does-not-exist")
        assert result.startswith("Error:")
        assert "does-not-exist" in result
        assert check.execute(task_id="") == "Error: task_id is required"


class TestCheckTask:
    @patch("platform.system", return_value="Linux")
    @patch("subprocess.Popen")
    def test_running_then_exited_with_bounded_tail(self, mock_popen, _mock_sys):
        proc = _mock_running_process()
        mock_popen.return_value = proc

        cmd = CommandExecutorTool()
        cmd.set_session_id("sess-tail")
        spawn_out = cmd.execute(command="cat", run_in_background=True)
        task_id = re.search(r"Task ID: (\w+)", spawn_out).group(1)
        log_path = bt._task_log_path("sess-tail", task_id)

        check = CheckTaskTool()
        check.set_session_id("sess-tail")

        running_out = check.execute(task_id=task_id)
        assert "Status: running" in running_out
        assert "Exit code:" not in running_out

        log_path.write_text("".join(f"line {i}\n" for i in range(20)))
        tail_out = check.execute(task_id=task_id, tail_lines=3)
        assert "line 19" in tail_out
        assert "line 18" in tail_out
        assert "line 17" in tail_out
        assert "line 16" not in tail_out

        proc.poll.return_value = 0
        exited_out = check.execute(task_id=task_id)
        assert "Status: exited" in exited_out
        assert "Exit code: 0" in exited_out

    def test_read_log_tail_bounded_in_bytes(self, mock_kader_home):
        log = mock_kader_home / "huge.log"
        log.write_bytes(b"x" * (bt.MAX_LOG_TAIL_BYTES * 2) + b"\nlast-line\n")
        tail = bt.read_log_tail(log, tail_lines=5)
        assert tail.endswith("last-line")
        assert len(tail) <= bt.MAX_LOG_TAIL_BYTES

    @pytest.mark.asyncio
    async def test_check_task_aexecute(self):
        check = CheckTaskTool()
        out = await check.aexecute(task_id="missing")
        assert out.startswith("Error:")


class TestReaper:
    def test_reaper_kills_group_when_lifetime_exceeded(self):
        proc = Mock()
        proc.poll.return_value = None
        task = SimpleNamespace(pid=555, process=proc, max_lifetime=10)

        clock = [1000.0]

        def fake_sleep(seconds):
            clock[0] += seconds

        with (
            patch("time.monotonic", side_effect=lambda: clock[0]),
            patch("time.sleep", side_effect=fake_sleep),
            patch("os.killpg") as mock_killpg,
        ):
            bt._reap_after_lifetime(task)

        mock_killpg.assert_called_with(555, signal.SIGKILL)

    def test_reaper_does_not_kill_finished_process(self):
        proc = Mock()
        proc.poll.return_value = 0  # already exited
        task = SimpleNamespace(pid=555, process=proc, max_lifetime=0.01)

        with patch("os.killpg") as mock_killpg:
            bt._reap_after_lifetime(task)

        mock_killpg.assert_not_called()

    @patch("platform.system", return_value="Linux")
    @patch("subprocess.Popen")
    def test_explicit_timeout_sets_max_lifetime_and_default_is_3600(
        self, mock_popen, _mock_sys
    ):
        mock_popen.return_value = _mock_running_process()
        tool = CommandExecutorTool()

        default_out = tool.execute(command="sleep 5", run_in_background=True)
        assert "Max lifetime: 3600 seconds" in default_out

        explicit_out = tool.execute(
            command="sleep 5", run_in_background=True, timeout=120
        )
        assert "Max lifetime: 120 seconds" in explicit_out


class TestAgentAndSubagentToolGranting:
    def test_default_and_unrestricted_subagent_have_check_task(self):
        from kader.tools.agent import AgentTool

        unrestricted = AgentTool.from_subagent_config(
            name="executor-like",
            objective="Run commands",
            system_prompt="",
            tool_names=[],
        )
        registry = unrestricted._build_tool_registry()
        assert "execute_command" in registry.names
        assert "check_task" in registry.names

    def test_allowlist_with_execute_command_also_grants_check_task(self):
        from kader.tools.agent import AgentTool

        agent = AgentTool.from_subagent_config(
            name="shell-only",
            objective="Run shell commands",
            system_prompt="",
            tool_names=["execute_command", "read_file"],
            skill_names=[],
        )
        names = agent._build_tool_registry().names
        assert "execute_command" in names
        assert "check_task" in names
        assert "read_file" in names
        # Strict allowlist still withholds everything else
        assert "write_file" not in names
        assert "web_search" not in names

    def test_allowlist_without_execute_command_does_not_grant_check_task(self):
        from kader.tools.agent import AgentTool

        agent = AgentTool.from_subagent_config(
            name="narrow",
            objective="Read only",
            system_prompt="",
            tool_names=["grep"],
            skill_names=[],
        )
        assert agent._build_tool_registry().names == ["grep"]

    def test_explicit_check_task_allowlist_not_duplicated(self):
        from kader.tools.agent import AgentTool

        agent = AgentTool.from_subagent_config(
            name="explicit-both",
            objective="",
            system_prompt="",
            tool_names=["check_task", "execute_command"],
            skill_names=[],
        )
        names = agent._build_tool_registry().names
        assert names.count("check_task") == 1

    def test_base_agent_from_yaml_with_execute_command_includes_check_task(
        self, mock_kader_home
    ):
        from kader.agent.base import BaseAgent

        yaml_path = mock_kader_home / "agent.yaml"
        yaml_path.write_text(
            "name: shell-agent\ntools:\n  - execute_command\n",
            encoding="utf-8",
        )
        agent = BaseAgent.from_yaml(yaml_path, tool_registry=get_default_registry())
        assert "execute_command" in agent.tools_map
        assert "check_task" in agent.tools_map

    def test_companion_map_and_name_helper(self):
        assert bt.BACKGROUND_COMPANION_TOOLS["execute_command"] == ["check_task"]
        assert bt.companion_tool_names(["grep"]) == ["grep"]
        assert bt.companion_tool_names(["execute_command", "read_file"]) == [
            "execute_command",
            "read_file",
            "check_task",
        ]
        assert bt.companion_tool_names(["check_task", "execute_command"]) == [
            "check_task",
            "execute_command",
        ]

    def test_base_agent_with_tool_list_inherits_check_task(self):
        from kader.agent.base import BaseAgent

        agent = BaseAgent(
            name="prog-agent",
            system_prompt="",
            tools=[CommandExecutorTool()],
            provider=Mock(),
        )
        assert "execute_command" in agent.tools_map
        assert "check_task" in agent.tools_map

    def test_base_agent_with_registry_inherits_check_task_idempotently(self):
        from kader.agent.base import BaseAgent
        from kader.tools.base import ToolRegistry

        registry = ToolRegistry()
        registry.register(CommandExecutorTool())
        registry.register(CheckTaskTool())

        agent = BaseAgent(
            name="reg-agent",
            system_prompt="",
            tools=registry,
            provider=Mock(),
        )
        assert "check_task" in agent.tools_map
        assert registry.names.count("check_task") == 1

        # Calling again on the same registry must not raise or duplicate
        bt.ensure_background_companions(registry)
        assert registry.names.count("check_task") == 1

    def test_base_agent_without_execute_command_gets_no_companions(self):
        from kader.agent.base import BaseAgent
        from kader.tools.filesys import GrepTool

        agent = BaseAgent(
            name="grep-agent",
            system_prompt="",
            tools=[GrepTool()],
            provider=Mock(),
        )
        assert "grep" in agent.tools_map
        assert "check_task" not in agent.tools_map

    def test_subagent_execute_forwards_session_to_command_tools(self):
        from kader.tools.agent import AgentTool

        agent_tool = AgentTool.from_subagent_config(
            name="exec-like",
            objective="Run commands",
            system_prompt="",
            tool_names=["execute_command"],
            skill_names=[],
        )
        agent_tool.set_session_id("sess-from-parent")

        captured: dict = {}

        def fake_build_agent(registry, *args, **kwargs):
            # Capture at worker-build time, after session propagation ran.
            captured["session_ids"] = {t.name: t._session_id for t in registry.tools}
            fake_worker = Mock()
            fake_worker.invoke.return_value = "worker finished"
            return fake_worker

        with (
            patch.object(agent_tool, "_build_agent", side_effect=fake_build_agent),
            patch("kader.tools.agent.Checkpointer", side_effect=Exception("skip")),
        ):
            out = agent_tool.execute(task="start server", context="")

        assert "Agent execution failed" not in out
        assert captured["session_ids"]["execute_command"] == "sess-from-parent"
        assert captured["session_ids"]["check_task"] == "sess-from-parent"

    def test_subagent_execute_without_session_uses_standalone(self):
        from kader.tools.agent import AgentTool

        agent_tool = AgentTool.from_subagent_config(
            name="standalone-exec",
            objective="Run commands",
            system_prompt="",
            tool_names=["execute_command"],
            skill_names=[],
        )

        captured: dict = {}

        def fake_build_agent(registry, *args, **kwargs):
            captured["session_ids"] = {t.name: t._session_id for t in registry.tools}
            fake_worker = Mock()
            fake_worker.invoke.return_value = "worker finished"
            return fake_worker

        with (
            patch.object(agent_tool, "_build_agent", side_effect=fake_build_agent),
            patch("kader.tools.agent.Checkpointer", side_effect=Exception("skip")),
        ):
            agent_tool.execute(task="start server", context="")

        assert captured["session_ids"]["execute_command"] == "standalone"
        assert bt._session_bucket(captured["session_ids"]["execute_command"]) == (
            "standalone"
        )

    def test_propagate_session_helper_sets_all_tools(self):
        from kader.tools.agent import AgentTool

        agent_tool = AgentTool.from_subagent_config(
            name="shell-agent",
            objective="Run commands",
            system_prompt="",
            tool_names=["execute_command"],
            skill_names=[],
        )
        registry = agent_tool._build_tool_registry()
        agent_tool._propagate_session_to_tools(registry, "sess-xyz")

        assert registry.get("execute_command")._session_id == "sess-xyz"
        assert registry.get("check_task")._session_id == "sess-xyz"

        # Logs must now go under the real session directory, not standalone
        with (
            patch("platform.system", return_value="Linux"),
            patch("subprocess.Popen") as mock_popen,
        ):
            mock_popen.return_value = _mock_running_process()
            out = registry.get("execute_command").execute(
                command="sleep 5", run_in_background=True
            )
        assert "/sessions/sess-xyz/tasks/" in out
        assert "/standalone/tasks/" not in out


@pytest.mark.skipif(
    platform.system() == "Windows", reason="POSIX-only integration test"
)
class TestPosixShellKillIntegration:
    def test_spawn_log_and_kill_via_shell_command(self, mock_kader_home):
        cmd = CommandExecutorTool()
        result = cmd.execute(
            command="echo bg-ready; exec sleep 60",
            run_in_background=True,
        )
        assert "Background task started" in result, result
        task_id = re.search(r"Task ID: (\w+)", result).group(1)
        pid = int(re.search(r"PID: (\d+)", result).group(1))

        task = bt.find_background_task(task_id, None)
        assert task is not None

        try:
            check = CheckTaskTool()
            # Wait for real log output
            for _ in range(50):
                status_out = check.execute(task_id=task_id)
                if "bg-ready" in status_out:
                    break
                time.sleep(0.1)
            assert "bg-ready" in status_out
            assert "Status: running" in status_out

            # Kill via the same command line pattern the agent is taught to use
            kill_result = cmd.execute(
                command=f"kill -- -{pid}", interactive=False, timeout=10
            )
            assert "Command executed successfully" in kill_result, kill_result

            for _ in range(50):
                exited_out = check.execute(task_id=task_id)
                if "Status: exited" in exited_out:
                    break
                time.sleep(0.1)

            assert "Status: exited" in exited_out
            assert "Exit code:" in exited_out
        finally:
            try:
                os.killpg(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass

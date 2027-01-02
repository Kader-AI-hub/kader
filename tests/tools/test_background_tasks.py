"""
Unit and integration tests for background command execution and check_task.
"""

import os
import platform
import re
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from kader.tools import (
    CheckTaskTool,
    CommandExecutorTool,
    ListTasksTool,
    get_default_registry,
)
from kader.tools import background_tasks as bt

# Needs /bin/bash or process groups, which Windows does not have
posix_only = pytest.mark.skipif(
    platform.system() == "Windows", reason="POSIX-only test"
)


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

    # Reset tool session state on a fresh default registry (never touching the
    # global cached registry, which other tests may have populated with mocks).
    for tool in get_default_registry().tools:
        tool.set_session_id(None)


@pytest.fixture
def real_default_registry():
    """Give sub-agent tests a fresh default registry immune to cache mocks.

    Other tests patch get_default_registry and can cold-populate the global
    _cached_default_registry with a MagicMock. Patching the name on
    kader.tools.agent keeps these tests deterministic regardless of test order.
    """
    fresh = get_default_registry()
    with patch("kader.tools.agent.get_cached_default_registry", return_value=fresh):
        yield fresh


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

    @posix_only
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

    def test_windows_background_spawns_with_job_object(self, mock_kader_home):
        from kader.tools import background_tasks as bg

        with (
            patch("platform.system", return_value="Windows"),
            patch("subprocess.Popen") as mock_popen,
            patch.object(bg, "_create_job_for_process", return_value=999) as mock_job,
        ):
            proc = _mock_running_process(pid=555)
            proc._handle = 1234
            mock_popen.return_value = proc
            tool = CommandExecutorTool()
            result = tool.execute(command="npm run dev", run_in_background=True)

            assert "Background task started" in result
            assert "taskkill /PID 555 /T /F" in result
            _, kwargs = mock_popen.call_args
            expected_flags = bg._CREATE_NO_WINDOW | bg._CREATE_NEW_PROCESS_GROUP
            assert kwargs["creationflags"] == expected_flags
            assert "start_new_session" not in kwargs
            assert "executable" not in kwargs  # uses %COMSPEC%

            task = bt.find_background_task(
                re.search(r"Task ID: (\w+)", result).group(1), None
            )
            assert task is not None and task.job_handle == 999
            mock_job.assert_called_once()

            with patch.object(bg, "_terminate_job") as mock_term:
                bg._kill_task_tree(task)
                mock_term.assert_called_once_with(999)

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

    @posix_only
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
    @posix_only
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

    @posix_only
    def test_watchdog_kills_group_when_leader_exits(self):
        # When the leader exits we still sweep the group so inner `&` children
        # are not left running.
        proc = Mock()
        proc.poll.return_value = 0
        task = SimpleNamespace(pid=555, process=proc, max_lifetime=100)

        with patch("os.killpg") as mock_killpg:
            bt._reap_after_lifetime(task)

        mock_killpg.assert_called_once_with(555, signal.SIGKILL)

    def test_format_exit_code_shell_convention(self):
        assert bt._format_exit_code(0) == "0"
        assert bt._format_exit_code(137) == "137"
        assert bt._format_exit_code(-15) == "143 (SIGTERM)"
        assert bt._format_exit_code(-9) == "137 (SIGKILL)"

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


@pytest.mark.usefixtures("real_default_registry")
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
        assert "list_tasks" in names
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
        assert bt.BACKGROUND_COMPANION_TOOLS["execute_command"] == [
            "check_task",
            "list_tasks",
        ]
        assert bt.companion_tool_names(["grep"]) == ["grep"]
        assert bt.companion_tool_names(["execute_command", "read_file"]) == [
            "execute_command",
            "read_file",
            "check_task",
            "list_tasks",
        ]
        assert bt.companion_tool_names(
            ["list_tasks", "check_task", "execute_command"]
        ) == ["list_tasks", "check_task", "execute_command"]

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
        assert "list_tasks" in agent.tools_map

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
        out = out.replace("\\", "/")  # Windows paths
        assert "/sessions/sess-xyz/tasks/" in out
        assert "/standalone/tasks/" not in out


@posix_only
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
            assert "Exit code: 143 (SIGTERM)" in exited_out
        finally:
            try:
                os.killpg(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


class TestListTasks:
    def test_initialization_and_registry(self):
        tool = ListTasksTool()
        assert tool.name == "list_tasks"
        assert tool._direct_execution is True
        assert tool.schema.parameters == []
        assert get_default_registry().get("list_tasks") is not None

    def test_empty_session_message(self):
        out = ListTasksTool().execute()
        assert "No background tasks found" in out

    @posix_only
    def test_lists_running_and_exited_tasks_and_session_scope(self, mock_kader_home):
        t1 = bt.start_background_task("sleep 10", "/bin/bash", "sess-lt")
        t2 = bt.start_background_task("false", "/bin/bash", "sess-lt")
        # Make exited task actually report a returncode via mock
        t2.process = Mock(pid=t2.pid, poll=Mock(return_value=1))

        other = bt.start_background_task("sleep 20", "/bin/bash", "sess-other")
        standalone_task = bt.start_background_task("true", "/bin/bash", None)

        tool = ListTasksTool()
        tool.set_session_id("sess-lt")
        out = tool.execute()

        assert t1.task_id in out and "running" in out
        assert t2.task_id in out and "exited (code 1)" in out
        # Visible per session + standalone fallback
        assert standalone_task.task_id in out
        assert other.task_id not in out

        other_tool = ListTasksTool()
        other_tool.set_session_id("sess-other")
        assert t1.task_id not in other_tool.execute()

    @pytest.mark.asyncio
    async def test_list_tasks_aexecute(self):
        out = await ListTasksTool().aexecute()
        assert "No background tasks found" in out


class TestReaping:
    @posix_only
    def test_reaps_only_running_tasks_across_all_buckets(self):
        running_1 = SimpleNamespace(pid=101, process=Mock(poll=Mock(return_value=None)))
        running_2 = SimpleNamespace(pid=102, process=Mock(poll=Mock(return_value=None)))
        exited = SimpleNamespace(pid=103, process=Mock(poll=Mock(return_value=0)))

        bt._TASKS["s1"] = {"a": running_1, "b": exited}  # type: ignore[assignment]
        bt._TASKS["s2"] = {"c": running_2}  # type: ignore[assignment]

        with patch("os.killpg") as mock_killpg:
            reaped = bt.reap_all_background_tasks()

        assert {t.pid for t in reaped} == {101, 102}
        killed_pgids = {call.args[0] for call in mock_killpg.call_args_list}
        assert killed_pgids == {101, 102}

    @posix_only
    def test_atexit_registered_once_across_spawns(self):
        with (
            patch.object(bt, "_ATEXIT_REGISTERED", False),
            patch("atexit.register") as mock_register,
        ):
            bt.start_background_task("sleep 1", "/bin/bash", None)
            bt.start_background_task("sleep 2", "/bin/bash", "s1")

        assert mock_register.call_count == 1
        assert mock_register.call_args.args[0] is bt._atexit_reap_handler

    def test_cli_run_reaps_on_exit_and_reports(self):
        from cli.app import KaderApp

        fake_self = SimpleNamespace(
            _run_async=Mock(),
            stop_spinner=Mock(),
            console=Mock(),
        )
        fake_reaped = [Mock(), Mock()]

        with (
            patch("cli.app.asyncio.run", return_value=None),
            patch("cli.app.enter_fullscreen"),
            patch("cli.app.exit_fullscreen") as mock_exit_fs,
            patch(
                "kader.tools.background_tasks.reap_all_background_tasks",
                return_value=fake_reaped,
            ) as mock_reap,
        ):
            KaderApp.run(fake_self)

        mock_reap.assert_called_once()
        assert mock_exit_fs.called
        messages = [
            str(call.args[0])
            for call in fake_self.console.print.call_args_list
            if call.args
        ]
        assert any("Stopped 2 background task(s)" in m for m in messages)

        # Nothing reaped -> no report printed
        quiet_self = SimpleNamespace(
            _run_async=Mock(), stop_spinner=Mock(), console=Mock()
        )
        with (
            patch("cli.app.asyncio.run", return_value=None),
            patch("cli.app.enter_fullscreen"),
            patch("cli.app.exit_fullscreen"),
            patch(
                "kader.tools.background_tasks.reap_all_background_tasks",
                return_value=[],
            ),
        ):
            KaderApp.run(quiet_self)
        assert not quiet_self.console.print.called


@posix_only
class TestPosixReapIntegration:
    def test_real_background_task_killed_by_reaper(self, mock_kader_home):
        cmd = CommandExecutorTool()
        out = cmd.execute(command="exec sleep 60", run_in_background=True)
        assert "Background task started" in out, out
        pid = int(re.search(r"PID: (\d+)", out).group(1))

        reaped = bt.reap_all_background_tasks()
        assert any(t.pid == pid for t in reaped)

        # Poll the child to reap it (zombies still count for killpg(..., 0))
        task = next(t for t in reaped if t.pid == pid)
        for _ in range(50):
            if task.process.poll() is not None:
                break
            time.sleep(0.1)
        else:
            pytest.fail(f"Process {pid} still running after reaping")
        assert "exited" in CheckTaskTool().execute(task_id=task.task_id)


class TestBackgroundGuidanceGuardrail:
    @posix_only
    @pytest.mark.parametrize(
        "command,expected_cleaned",
        [
            ("nohup uvicorn app:app --port 8000 &", "uvicorn app:app --port 8000"),
            ("nohup python -m http.server 8000", "python -m http.server 8000"),
            ("setsid python -m http.server 8000 &", "python -m http.server 8000"),
            ("uvicorn app:app &", "uvicorn app:app"),
            ("sleep 10 &   ", "sleep 10"),
            ("sleep 10 & disown", "sleep 10 & disown"),
            (
                "tmux new-session -d -s dev 'uvicorn app:app'",
                "tmux new-session -d -s dev 'uvicorn app:app'",
            ),
            ("screen -dmS dev uvicorn app:app", "screen -dmS dev uvicorn app:app"),
        ],
    )
    def test_refuses_and_guides_without_executing(self, command, expected_cleaned):
        tool = CommandExecutorTool()
        # Give mocked stdout an immediate EOF so an unrefused command fails
        # with a clean assertion instead of looping in _execute_with_pty.
        safe_proc = _mock_running_process()
        safe_proc.stdout = Mock(readline=Mock(return_value=""))
        safe_proc.poll.return_value = 0

        with patch("subprocess.Popen", return_value=safe_proc) as mock_popen:
            out = tool.execute(command=command, interactive=False)
            out_pty = tool.execute(command=command, interactive=True)
        mock_popen.assert_not_called()

        assert out_pty.startswith("Guidance:")

        assert out.startswith("Guidance:")
        assert "run_in_background=True" in out
        assert expected_cleaned in out
        assert "check_task" in out

    @pytest.mark.parametrize(
        "command",
        [
            'echo "foo &"',
            "echo 'bar &'",
            "grep a file.txt && grep b file.txt",
            "uvicorn app:app &> server.log",
            "grep disown notes.txt",
            "grep nohup notes.txt",
            "echo 'tmux new'",
            'echo "screen -dmS dev"',
            "tmux list-sessions",
            "screen -ls",
            "echo nohup in middle of sentence",
        ],
    )
    def test_ignores_non_backgrounding_commands(self, command):
        from kader.tools.exec_commands import _detect_shell_backgrounding

        detected, _, _ = _detect_shell_backgrounding(command)
        assert detected is False, command

    def test_disown_word_boundary_detected_only_as_word(self):
        from kader.tools.exec_commands import _detect_shell_backgrounding

        assert _detect_shell_backgrounding("sleep 5 & disown")[0] is True
        assert _detect_shell_backgrounding("cat disowned.log")[0] is False

    def test_run_in_background_bypasses_guardrail(self):
        with (
            patch("platform.system", return_value="Linux"),
            patch("subprocess.Popen") as mock_popen,
        ):
            mock_popen.return_value = _mock_running_process()
            tool = CommandExecutorTool()
            out = tool.execute(
                command="nohup uvicorn app:app &", run_in_background=True
            )
        assert "Background task started" in out
        mock_popen.assert_called_once()

    def test_tool_description_mentions_always_and_refusal(self):
        desc = CommandExecutorTool().description
        assert "ALWAYS use run_in_background=True" in desc
        assert "nohup" in desc

    def test_prompt_templates_render_guideline_only_with_execute_command(self):
        from kader.prompts.agent_prompts import CommandAgentPrompt, ExecutorAgentPrompt
        from kader.tools.filesys import ReadFileTool

        cmd_tool = CommandExecutorTool()
        read_tool = ReadFileTool()

        ex_with = str(
            ExecutorAgentPrompt(tools=[cmd_tool], tool_names="execute_command")
        )
        assert "Guidlines for Long-Running Commands" in ex_with
        assert "run_in_background=True" in ex_with

        ex_without = str(ExecutorAgentPrompt(tools=[read_tool], tool_names="read_file"))
        assert "Guidlines for Long-Running Commands" not in ex_without

        kw = dict(
            command_name="deploy",
            command_description="Deploy app",
            command_content="Start the server",
            user_task="deploy",
        )
        cm_with = str(
            CommandAgentPrompt(tools=[cmd_tool], tool_names="execute_command", **kw)
        )
        assert "Run long-lived commands in background" in cm_with

        cm_without = str(
            CommandAgentPrompt(tools=[read_tool], tool_names="read_file", **kw)
        )
        assert "Run long-lived commands in background" not in cm_without


@posix_only
class TestReviewRegressionsPosix:
    def test_inner_ampersand_children_killed_when_shell_exits(self, mock_kader_home):
        # Review finding #2: `sleep 300 & echo started` must not leave sleep behind
        out = CommandExecutorTool().execute(
            command="sleep 300 & echo started", run_in_background=True
        )
        assert "Background task started" in out, out
        pgid = int(re.search(r"PID: (\d+)", out).group(1))
        task_id = re.search(r"Task ID: (\w+)", out).group(1)

        # Watchdog polls every 2s; allow up to 8s for group sweep
        try:
            for _ in range(80):
                # Check for non-zombie processes in the group
                ps = subprocess.run(
                    ["ps", "--no-headers", "-o", "stat=", "-g", str(pgid)],
                    capture_output=True,
                    text=True,
                )
                live = [
                    line.strip()
                    for line in ps.stdout.splitlines()
                    if line.strip() and not line.strip().startswith("Z")
                ]
                if not live:
                    break
                time.sleep(0.1)
            else:
                pytest.fail(f"Group {pgid} still has live processes after leader exit")

            status = CheckTaskTool().execute(task_id=task_id)
            assert "Status: exited" in status
        finally:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass

    def test_guardrail_false_positives_actually_execute(self, mock_kader_home):
        # Review finding #3: harmless commands mentioning keywords are not refused
        tool = CommandExecutorTool()
        notes = mock_kader_home / "notes.txt"
        notes.write_text("hello disown world\n", encoding="utf-8")

        out1 = tool.execute(command=f"grep disown {notes}", interactive=False)
        assert out1.startswith("Command executed successfully")
        out2 = tool.execute(command="echo 'tmux new'", interactive=False)
        assert out2.startswith("Command executed successfully")

    def test_guardrail_segment_start_still_detected(self):
        from kader.tools.exec_commands import _detect_shell_backgrounding

        assert _detect_shell_backgrounding("echo hi; nohup sleep 10 &")[0] is True


class TestWindowsJobObjectsAndGuardrail:
    def test_fallback_uses_taskkill_when_no_job_handle(self):
        from kader.tools import background_tasks as bg

        task = SimpleNamespace(task_id="abc", pid=777, job_handle=None, process=Mock())
        with (
            patch("platform.system", return_value="Windows"),
            patch.object(bg.subprocess, "run") as mock_run,
        ):
            bg._kill_task_tree(task)

        args, _ = mock_run.call_args
        assert args[0] == ["taskkill", "/PID", "777", "/T", "/F"]

    def test_create_job_for_process_success_and_failure(self):
        from kader.tools import background_tasks as bg

        fake_k32 = Mock()
        fake_k32.CreateJobObjectW.return_value = 4321
        fake_k32.SetInformationJobObject.return_value = 1
        fake_k32.AssignProcessToJobObject.return_value = 1

        proc = Mock()
        proc._handle = 111
        with patch.object(bg, "_kernel32", return_value=fake_k32):
            assert bg._create_job_for_process(proc) == 4321

        # Assignment failure closes handle and returns None
        fake_k32.AssignProcessToJobObject.return_value = 0
        with patch.object(bg, "_kernel32", return_value=fake_k32):
            assert bg._create_job_for_process(proc) is None
            assert fake_k32.CloseHandle.called

    @pytest.mark.parametrize(
        "command,should_detect",
        [
            ("start /b uvicorn app:app", True),
            ('start "dev" /b uvicorn app:app', True),
            ("start /b", True),
            ("Start-Process uvicorn", True),
            ('powershell -Command "Start-Process uvicorn app:app"', True),
            ("pwsh -c Start-Job { sleep 5 }", True),
            ("cmd1 & cmd2", False),
            ("echo hello && echo world", False),
            ("echo 'start /b fake'", False),
            ("echo start_process_as_word", False),
        ],
    )
    def test_windows_guardrail_patterns(self, command, should_detect):
        from kader.tools.exec_commands import _detect_shell_backgrounding

        detected, _, _ = _detect_shell_backgrounding(command, is_windows=True)
        assert detected is should_detect, command

    def test_windows_guardrail_strips_start_wrapper_and_uses_taskkill_hint(self):
        from kader.tools.exec_commands import _detect_shell_backgrounding

        detected, _, cleaned = _detect_shell_backgrounding(
            'start "title" /b uvicorn app:app', is_windows=True
        )
        assert detected is True
        assert cleaned == "uvicorn app:app"

        tool = CommandExecutorTool()
        tool._host_os = "windows"
        with patch("subprocess.Popen") as mock_popen:
            out = tool.execute(command="start /b uvicorn app:app")
        mock_popen.assert_not_called()
        assert out.startswith("Guidance:")
        assert "taskkill /PID <pid> /T /F" in out
        assert "uvicorn app:app" in out


windows_only = pytest.mark.skipif(
    platform.system() != "Windows", reason="Windows-only integration test"
)


@windows_only
class TestWindowsIntegration:
    def test_real_spawn_log_and_taskkill_tree(self, mock_kader_home):
        cmd = CommandExecutorTool()
        script = "import time; print('win-ready', flush=True); time.sleep(60)"
        command = f'"{sys.executable}" -u -c "{script}"'
        out = cmd.execute(command=command, run_in_background=True)
        assert "Background task started" in out, out
        task_id = re.search(r"Task ID: (\w+)", out).group(1)
        pid = int(re.search(r"PID: (\d+)", out).group(1))

        check = CheckTaskTool()
        try:
            status_out = ""
            for _ in range(50):
                status_out = check.execute(task_id=task_id)
                if "win-ready" in status_out:
                    break
                time.sleep(0.1)
            assert "win-ready" in status_out
            assert "Status: running" in status_out

            kill_out = cmd.execute(
                command=f"taskkill /PID {pid} /T /F", interactive=False, timeout=15
            )
            assert "Command executed successfully" in kill_out, kill_out

            exited_out = ""
            for _ in range(50):
                exited_out = check.execute(task_id=task_id)
                if "Status: exited" in exited_out:
                    break
                time.sleep(0.1)
            assert "Status: exited" in exited_out
            assert "Exit code:" in exited_out
        finally:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

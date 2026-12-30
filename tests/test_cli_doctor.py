"""Tests for ``kader doctor``: it reports, and never runs or changes a tool."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from kader.cli.app import app
from kader.harness.settings import KaderSettings
from kader.harness.tools.status import check_tools
from kader.harness.tools.venv import ToolVenv

RUNS_IF_IMPORTED = "raise SystemExit('the tool was run')\n"


@pytest.fixture
def home(monkeypatch, tmp_path: Path) -> Path:
    home, project = tmp_path / "home", tmp_path / "project"
    home.mkdir()
    project.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.chdir(project)

    def no_subprocess(*args, **kwargs):
        raise AssertionError("doctor must not start anything")

    monkeypatch.setattr(subprocess, "run", no_subprocess)
    return home


def _add_tool(kader_dir: Path, name: str, reqs: str = "") -> Path:
    tool = kader_dir / "custom" / "tools" / name
    tool.mkdir(parents=True)
    (tool / "__init__.py").write_text(RUNS_IF_IMPORTED)
    if reqs:
        (tool / "requirements.txt").write_text(reqs)
    return tool / "requirements.txt"


def _states(tools: list | None = None) -> dict[tuple[str, str], tuple[str, bool]]:
    statuses = check_tools(KaderSettings(tools=tools), Path.cwd() / ".kader")
    return {(s.scope, s.name): (s.state, s.ok) for s in statuses}


def test_project_tools(home, monkeypatch):
    kader_dir = Path.cwd() / ".kader"
    _add_tool(kader_dir, "plain")
    _add_tool(kader_dir, "missing", "pandas\n")
    installed = _add_tool(kader_dir, "installed", "requests\n")
    monkeypatch.setattr(ToolVenv, "is_installed", lambda self, reqs: reqs == installed)

    assert _states() == {
        ("project", "plain"): ("no packages declared", True),
        ("project", "missing"): ("packages not installed: pandas", False),
        ("project", "installed"): ("packages installed", True),
    }


def test_single_file_tool_with_requirements_is_a_problem(home):
    for kader_dir in (Path.cwd() / ".kader", home / ".kader"):
        tools = kader_dir / "custom" / "tools"
        tools.mkdir(parents=True)
        (tools / "demo.py").write_text(RUNS_IF_IMPORTED)
        (tools / "demo.requirements.txt").write_text("pandas\n")

    states = _states([{"name": "demo"}])

    assert set(states) == {("project", "demo"), ("user", "demo")}
    for state, ok in states.values():
        assert "must be in its own directory" in state
        assert not ok


def test_user_tools(home):
    _add_tool(home / ".kader", "missing", "pandas\n")
    _add_tool(home / ".kader", "off", "pandas\n")
    tools = [
        {"name": "missing.MyTool", "enabled": "true"},
        {"name": "off", "enabled": "false"},
        {"name": "gone"},
    ]

    assert _states(tools) == {
        ("user", "missing.MyTool"): ("packages not installed: pandas", False),
        ("user", "off"): ("disabled in settings.json", True),
        ("user", "gone"): ("file not found", False),
    }


def test_command_reports_problems_and_changes_nothing(home):
    _add_tool(Path.cwd() / ".kader", "report", "pandas[excel]\n")
    before = sorted(Path.cwd().parent.rglob("*"))

    result = CliRunner().invoke(app, ["doctor"])

    assert result.exit_code == 1
    assert "report" in result.output
    assert "pandas[excel]" in result.output
    assert sorted(Path.cwd().parent.rglob("*")) == before


def test_command_succeeds_when_all_is_well(home):
    assert CliRunner().invoke(app, ["doctor"]).exit_code == 0

    _add_tool(Path.cwd() / ".kader", "plain")
    result = CliRunner().invoke(app, ["doctor"])

    assert result.exit_code == 0
    assert "plain" in result.output


def test_command_mentions_a_missing_uv(home, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)

    result = CliRunner().invoke(app, ["doctor"])

    assert "[!] uv was not found" in result.output

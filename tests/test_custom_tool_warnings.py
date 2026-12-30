"""A custom tool that cannot load must tell the user why."""

from __future__ import annotations

import sys
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from kader.harness.base import BaseHarness
from kader.harness.settings import KaderSettings
from kader.harness.tools import load_tools_from_settings

TOOL = """
{top}
from kader.tools.base import BaseTool, ToolCategory

class DemoTool(BaseTool[str]):
    def __init__(self):
        {init}
        super().__init__(name="{name}", description="d", parameters=[],
                         category=ToolCategory.UTILITY)

    def execute(self, **kwargs):
        return "ok"

    async def aexecute(self, **kwargs):
        return "ok"

    def get_interruption_message(self, **kwargs):
        return "demo"
"""


@pytest.fixture
def home(monkeypatch, tmp_path: Path) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    before = set(sys.modules)
    yield home
    for name in set(sys.modules) - before:
        if name.startswith("demo_"):
            del sys.modules[name]


def _add_tool(kader_dir: Path, name: str, top: str = "", init: str = "pass") -> None:
    tool_dir = kader_dir / "custom" / "tools" / name
    tool_dir.mkdir(parents=True)
    (tool_dir / "__init__.py").write_text(
        TOOL.format(top=top, init=init, name=name), encoding="utf-8"
    )


def _load(project: Path, tools=None):
    warnings: list[str] = []
    planner, _, _ = load_tools_from_settings(
        KaderSettings(tools=tools),
        project_kader_dir=project,
        on_warning=warnings.append,
    )
    return [tool.name for tool in planner], warnings


@pytest.mark.parametrize("where", ["top", "init"])
def test_missing_package_is_named_and_other_tools_still_load(home, tmp_path, where):
    project = tmp_path / ".kader"
    _add_tool(project, "demo_broken", **{where: "import no_such_package_xyz"})
    _add_tool(project, "demo_good")

    names, warnings = _load(project)

    assert names == ["demo_good"]
    assert len(warnings) == 1
    assert "'demo_broken'" in warnings[0]
    assert "'no_such_package_xyz'" in warnings[0]
    assert "requirements.txt" in warnings[0]


@pytest.mark.parametrize("where", ["top", "init"])
def test_user_tool_warns_too(home, tmp_path, where):
    _add_tool(home / ".kader", "demo_user", **{where: "import no_such_package_xyz"})

    names, warnings = _load(tmp_path / ".kader", tools=[{"name": "demo_user"}])

    assert names == []
    assert len(warnings) == 1
    assert "'demo_user'" in warnings[0] and "'no_such_package_xyz'" in warnings[0]


@pytest.mark.parametrize(
    "top", ["import json.no_such_part", "from json import nope", "1 / 0"]
)
def test_other_errors_do_not_suggest_installing_a_package(home, tmp_path, top):
    project = tmp_path / ".kader"
    _add_tool(project, "demo_broken", top=top)

    names, warnings = _load(project)

    assert names == []
    assert len(warnings) == 1
    assert "'demo_broken'" in warnings[0]
    assert "requirements.txt" not in warnings[0]


def test_working_tools_do_not_warn(home, tmp_path):
    project = tmp_path / ".kader"
    _add_tool(project, "demo_good")

    assert _load(project) == (["demo_good"], [])


def test_harness_prints_the_warning_literally():
    out = StringIO()

    class _UI:
        def print_system_message(self, message, style="kader.info"):
            Console(file=out, width=200).print(message)

    harness = BaseHarness.__new__(BaseHarness)
    harness.ui = _UI()
    harness._warn_user("skipped: [red] is not markup")

    assert "skipped: [red] is not markup" in out.getvalue()

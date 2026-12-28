"""The example whose sub-agent uses a tool that needs pandas (never installed here)."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from types import ModuleType

import pytest

from kader.harness import load_harness_config
from kader.harness.settings import KaderSettings
from kader.harness.tools import load_tools_from_settings
from kader.harness.tools import venv as venv_module
from kader.harness.tools.venv import ToolVenv
from kader.tools.agent import AgentTool
from kader.workflows.subagents import SubagentLoader

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "harness_tool_deps"


@pytest.fixture
def project(monkeypatch, tmp_path: Path) -> Path:
    """A copy of the example, with a home of its own and no real installs."""
    ignore = shutil.ignore_patterns(".venv", "__pycache__")
    shutil.copytree(EXAMPLE, tmp_path / "example", ignore=ignore)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(ToolVenv, "install", lambda self, requirements: None)
    monkeypatch.setattr(venv_module, "require_uv", lambda: "uv")
    monkeypatch.setattr("kader.harness.tools.loader.require_uv", lambda: "uv")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(venv_module, "_active_paths", [])
    yield tmp_path / "example"
    sys.modules.pop("csv_summary_tool", None)


def _load(project: Path, answer: bool):
    asked, warnings = [], []

    def approve(name, packages):
        asked.append((name, packages))
        return answer

    tools = load_tools_from_settings(
        KaderSettings(),
        project_kader_dir=project / ".kader",
        on_warning=warnings.append,
        approve_install=approve,
    )
    return tools, asked, warnings


def _data_analyst(project: Path):
    loader = SubagentLoader(subagents_dirs=[project / ".kader" / "subagents"])
    (config,) = loader.list_subagents()
    return config


def test_after_a_yes_only_the_subagent_gets_the_tool(project, monkeypatch):
    monkeypatch.setitem(sys.modules, "pandas", ModuleType("pandas"))

    (planner, executor, subagent), asked, warnings = _load(project, answer=True)

    assert asked == [("csv_summary_tool", ["pandas>=2"])]
    assert warnings == []
    assert planner == [] and executor == []
    assert [tool.name for tool in subagent] == ["csv_summary_tool"]

    config = _data_analyst(project)
    agent = AgentTool.from_subagent_config(
        name=config.name,
        objective=config.objective,
        system_prompt=config.system_prompt,
        tool_names=config.tools,
        available_tools=subagent,
    )
    assert [tool.name for tool in agent._custom_tools] == ["csv_summary_tool"]


def test_after_a_no_the_warning_says_what_to_do(project):
    (planner, executor, subagent), _, warnings = _load(project, answer=False)

    assert planner == executor == subagent == []
    assert len(warnings) == 1
    assert "'csv_summary_tool'" in warnings[0] and "pandas>=2" in warnings[0]
    assert "uv pip install" in warnings[0]


def test_the_harness_file_is_valid():
    config = load_harness_config(EXAMPLE / "analyst.yaml")

    assert config.name == "analyst"
    assert config.use_default_executor is False


def test_the_tool_itself(project):
    pytest.importorskip("pandas")
    (_, _, (tool,)), _, _ = _load(project, answer=True)
    sales = str(project / "sales.csv")

    assert "5 rows" in tool.execute(sales)
    totals = tool.execute(sales, "region", "revenue")
    assert totals.splitlines()[1].split() == ["North", "350.0"]
    assert "No column 'nope'" in tool.execute(sales, "nope", "revenue")
    assert "not numeric" in tool.execute(sales, "region", "product")
    assert "File not found" in tool.execute("https://example.test/a.csv")

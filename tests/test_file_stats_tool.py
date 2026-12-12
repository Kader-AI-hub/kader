"""Tests for the file_stats tool and its sub-agent (example harness)."""

from __future__ import annotations

from pathlib import Path

from kader.harness.settings import load_settings
from kader.harness.tools import load_tools_from_settings
from kader.tools.agent import AgentTool
from kader.workflows.subagents import SubagentLoader

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "harness_yaml"
PROJECT_KADER = EXAMPLE / ".kader"


def _skip_if_missing() -> None:
    if not (PROJECT_KADER / "custom" / "tools" / "file_stats_tool").exists():
        import pytest

        pytest.skip("example not present")


def _example_tools():
    """Load the project tools of the example the way a harness does.

    Returns ``(file_stats_tool, planner, executor, subagent_only)``.
    """
    planner, executor, subagent_only = load_tools_from_settings(
        load_settings(), project_kader_dir=PROJECT_KADER
    )
    # `agent: "subagent"` puts it in the sub-agent-only bucket
    tool = next(
        (
            t
            for t in (*subagent_only, *planner, *executor)
            if t.name == "file_stats_tool"
        ),
        None,
    )
    assert tool is not None, "file_stats_tool not loaded from the example project"
    return tool, planner, executor, subagent_only


# ── The tool ──────────────────────────────────────────────────────────


def test_file_stats_tool_is_subagent_only() -> None:
    """agent.json targets the code-metrics sub-agent (like datetime_tool)."""
    _skip_if_missing()
    _, planner, executor, subagent_only = _example_tools()

    assert "file_stats_tool" not in [t.name for t in planner]
    assert "file_stats_tool" not in [t.name for t in executor]
    assert "file_stats_tool" in [t.name for t in subagent_only]


def test_file_stats_on_a_file(tmp_path: Path) -> None:
    _skip_if_missing()
    tool, _, _, _ = _example_tools()

    target = tmp_path / "sample.py"
    target.write_text("a = 1\nb = 2\n", encoding="utf-8")

    report = tool.execute(str(target))

    assert str(target) in report
    assert "lines     : 2" in report
    assert "bytes" in report


def test_file_stats_counts_a_trailing_line(tmp_path: Path) -> None:
    _skip_if_missing()
    tool, _, _, _ = _example_tools()

    no_newline = tmp_path / "no_newline.txt"
    no_newline.write_text("one\ntwo", encoding="utf-8")
    assert "lines     : 2" in tool.execute(str(no_newline))

    with_newline = tmp_path / "with_newline.txt"
    with_newline.write_text("one\ntwo\n", encoding="utf-8")
    assert "lines     : 2" in tool.execute(str(with_newline))

    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")
    assert "lines     : 0" in tool.execute(str(empty))


def test_file_stats_on_a_directory(tmp_path: Path) -> None:
    _skip_if_missing()
    tool, _, _, _ = _example_tools()

    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
    (tmp_path / "pkg" / "b.md").write_text("# title\n", encoding="utf-8")
    (tmp_path / "pkg" / "__pycache__").mkdir()
    (tmp_path / "pkg" / "__pycache__" / "ignored.py").write_text("z\n" * 500)

    report = tool.execute(str(tmp_path / "pkg"))

    assert "files     : 2" in report  # __pycache__ is skipped
    assert "lines     : 3" in report
    assert "Largest files" in report
    assert "Extensions by lines" in report
    assert "a.py" in report


def test_file_stats_missing_path(tmp_path: Path) -> None:
    _skip_if_missing()
    tool, _, _, _ = _example_tools()

    assert "Path not found" in tool.execute(str(tmp_path / "nope"))


def test_file_stats_top_is_clamped(tmp_path: Path) -> None:
    _skip_if_missing()
    tool, _, _, _ = _example_tools()

    for i in range(5):
        (tmp_path / f"f{i}.txt").write_text("x\n", encoding="utf-8")

    report = tool.execute(str(tmp_path), top=2)
    assert "Largest files (top 2):" in report

    report = tool.execute(str(tmp_path), top=999)
    assert "Largest files (top 5):" in report


def test_file_stats_interruption_message() -> None:
    _skip_if_missing()
    tool, _, _, _ = _example_tools()

    assert tool.get_interruption_message("src") == "execute file_stats_tool: src"


# ── The sub-agent ─────────────────────────────────────────────────────


def test_code_metrics_subagent_uses_the_tool() -> None:
    _skip_if_missing()

    loader = SubagentLoader(subagents_dirs=[PROJECT_KADER / "subagents"])
    configs = {c.name: c for c in loader.list_subagents()}

    assert "code-metrics" in configs
    config = configs["code-metrics"]
    assert config.tools == ["file_stats_tool"]
    assert "metrics" in config.objective.lower() or "size" in config.objective.lower()


def test_code_metrics_subagent_gets_the_tool_attached() -> None:
    _skip_if_missing()
    tool, _, _, _ = _example_tools()

    attached = AgentTool.from_subagent_config(
        name="code-metrics",
        objective="Report code metrics",
        system_prompt="You measure code.",
        tool_names=["file_stats_tool"],
        available_tools=[tool],
    )

    assert [t.name for t in attached._custom_tools] == ["file_stats_tool"]


def test_all_subagents_are_discoverable() -> None:
    """Every sub-agent YAML in the example is discovered from the harness dir."""
    _skip_if_missing()

    loader = SubagentLoader(subagents_dirs=[PROJECT_KADER / "subagents"])
    names = {c.name for c in loader.list_subagents()}
    expected = {p.stem for p in (PROJECT_KADER / "subagents").glob("*.yaml")}

    assert names == expected
    assert {"docs-writer", "datetime", "code-metrics"} <= names

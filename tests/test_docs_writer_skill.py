"""Tests for the docs-writer skill (`tech-doc-structure`) and its wiring."""

from __future__ import annotations

from pathlib import Path

import pytest

from kader.harness import BaseHarness, build_yaml_harness
from kader.harness.settings import load_settings
from kader.harness.tools import load_tools_from_settings
from kader.tools.agent import AgentTool
from kader.tools.skills import SkillLoader
from kader.workflows.planner_executor import PlannerExecutorWorkflow
from kader.workflows.subagents import SubagentLoader

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "harness_yaml"
PROJECT_KADER = EXAMPLE / ".kader"
SKILLS_DIR = PROJECT_KADER / "skills"
SKILL_NAME = "tech-doc-structure"


class _StubWorkflow:
    session_id = "stub-session"


def _skip_if_missing() -> None:
    if not (SKILLS_DIR / SKILL_NAME / "SKILL.md").exists():
        pytest.skip("example skill not present")


def _docs_writer_config():
    loader = SubagentLoader(subagents_dirs=[PROJECT_KADER / "subagents"])
    configs = {c.name: c for c in loader.list_subagents()}
    assert "docs-writer" in configs
    return configs["docs-writer"]


def _project_tool_buckets() -> tuple[list, list, list]:
    return load_tools_from_settings(load_settings(), project_kader_dir=PROJECT_KADER)


# ── The skill itself ──────────────────────────────────────────────────


def test_skill_is_discovered_from_the_example_project() -> None:
    _skip_if_missing()

    skills = SkillLoader(skills_dirs=[SKILLS_DIR]).list_skills()

    assert [s.name for s in skills] == [SKILL_NAME]
    skill = skills[0]
    assert skill.description.strip()
    assert skill.source == SKILLS_DIR


def test_skill_declares_valid_frontmatter() -> None:
    _skip_if_missing()

    text = (SKILLS_DIR / SKILL_NAME / "SKILL.md").read_text(encoding="utf-8")
    assert text.startswith("---\n")

    frontmatter = text.split("---", 2)[1]
    assert f"name: {SKILL_NAME}" in frontmatter
    assert "description:" in frontmatter


def test_skill_content_defines_the_structure() -> None:
    _skip_if_missing()

    skill = SkillLoader(skills_dirs=[SKILLS_DIR]).load_skill(SKILL_NAME)

    assert skill is not None
    for section in (
        "## Document types",
        "## Standard section order",
        "## Markdown rules",
        "## Writing rules",
        "## Update checklist",
    ):
        assert section in skill.content, section


# ── Wiring into docs-writer ───────────────────────────────────────────


def test_docs_writer_declares_the_skill() -> None:
    _skip_if_missing()

    config = _docs_writer_config()

    assert config.skills == [SKILL_NAME]


def test_docs_writer_prompt_tells_it_to_use_the_skill() -> None:
    _skip_if_missing()

    assert SKILL_NAME in _docs_writer_config().system_prompt


def test_docs_writer_registry_exposes_only_that_skill() -> None:
    _skip_if_missing()

    config = _docs_writer_config()
    planner, executor, subagent_only = _project_tool_buckets()

    agent = AgentTool.from_subagent_config(
        name=config.name,
        objective=config.objective,
        system_prompt=config.system_prompt,
        tool_names=config.tools,
        available_tools=[*planner, *executor, *subagent_only],
        skills_dirs=[SKILLS_DIR],
        skill_names=config.skills,
    )
    registry = agent._build_tool_registry()

    # The declared tools are still an allowlist …
    assert set(registry.names) == set(config.tools) | {"skills_tool"}

    skills_tool = registry.get("skills_tool")
    assert skills_tool is not None
    assert skills_tool.available_skill_names == [SKILL_NAME]

    loaded = skills_tool.execute(name=SKILL_NAME)
    assert loaded["name"] == SKILL_NAME
    assert "## Standard section order" in loaded["content"]


# ── Discovery through the harness ─────────────────────────────────────


def test_harness_skills_dirs_include_the_example_project(monkeypatch) -> None:
    _skip_if_missing()
    monkeypatch.setattr(
        BaseHarness,
        "_create_workflow",
        lambda self, model_name, session_id=None: _StubWorkflow(),
    )

    harness = build_yaml_harness(EXAMPLE / "reviewer.yaml")
    skills_dirs = harness._skills_dirs()

    assert SKILLS_DIR in skills_dirs
    # the user-level directory still comes first
    assert skills_dirs[0] == Path.home() / ".kader" / "skills"


def test_workflow_hands_the_skill_to_docs_writer(monkeypatch) -> None:
    """The workflow passes the harness' skills dirs and the declared skills."""
    _skip_if_missing()

    import kader.workflows.planner_executor as wf_mod

    captured: dict[str, object] = {}

    class _StubPlanningAgent:
        session_id = "stub-session"

        def __init__(self, **kw) -> None:
            captured.update(kw)

    monkeypatch.setattr(wf_mod, "PlanningAgent", _StubPlanningAgent)
    monkeypatch.setattr(
        wf_mod, "HierarchicalConversationManager", lambda **kw: object()
    )
    monkeypatch.setattr(
        wf_mod, "SlidingWindowConversationManager", lambda **kw: object()
    )
    monkeypatch.setattr(wf_mod, "KaderPlannerPrompt", lambda **kw: object())

    planner, executor, subagent_only = _project_tool_buckets()
    PlannerExecutorWorkflow(
        name="skill-wiring",
        provider=object(),
        model_name="test:model",
        planner_tools=planner,
        executor_tools=executor,
        subagent_tools=subagent_only,
        skills_dirs=[SKILLS_DIR],
        subagents_dirs=[PROJECT_KADER / "subagents"],
    )

    docs_writer = captured["tools"].get("docs-writer")
    assert docs_writer is not None
    assert docs_writer._skill_names == [SKILL_NAME]

    built = docs_writer._build_tool_registry()
    skills_tool = built.get("skills_tool")
    assert skills_tool is not None
    assert skills_tool.available_skill_names == [SKILL_NAME]

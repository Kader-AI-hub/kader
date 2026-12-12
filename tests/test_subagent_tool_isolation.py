"""Tests for sub-agent tool isolation: strict `tools:` allowlist + `skills:`."""

from __future__ import annotations

import textwrap
from pathlib import Path

from kader.tools import get_cached_default_registry
from kader.tools.agent import AgentTool
from kader.tools.base import BaseTool
from kader.tools.skills import SkillLoader
from kader.workflows.subagents import SubagentLoader


class _CustomTool(BaseTool[str]):
    """Minimal custom tool used to test allowlists."""

    def __init__(self) -> None:
        super().__init__(name="custom_thing", description="A custom tool")

    def execute(self, **kwargs: object) -> str:
        return "custom ok"

    async def aexecute(self, **kwargs: object) -> str:
        return "custom ok"

    def get_interruption_message(self, **kwargs: object) -> str:
        return "execute custom_thing"


def _make_skills(root: Path, *names: str) -> Path:
    """Create ``{root}/{name}/SKILL.md`` fixtures (skill name = dir name)."""
    for name in names:
        skill_dir = root / name
        skill_dir.mkdir(parents=True, exist_ok=True)
        (skill_dir / "SKILL.md").write_text(
            f"# {name}\n\nHow to handle {name}.\n", encoding="utf-8"
        )
    return root


def _subagent(**kwargs) -> AgentTool:
    kwargs.setdefault("name", "narrow")
    kwargs.setdefault("objective", "Do the narrow thing")
    kwargs.setdefault("system_prompt", "You are a narrow sub-agent.")
    return AgentTool.from_subagent_config(**kwargs)


# ── The allowlist ─────────────────────────────────────────────────────


def test_allowlist_grants_only_the_declared_tools() -> None:
    agent = _subagent(tool_names=["grep"], skill_names=[])
    registry = agent._build_tool_registry()

    assert registry.names == ["grep"]
    for withheld in (
        "read_file",
        "write_file",
        "edit_file",
        "execute_command",
        "web_search",
        "web_fetch",
        "skills_tool",
    ):
        assert withheld not in registry.names, withheld


def test_allowlist_includes_custom_tools() -> None:
    custom = _CustomTool()
    agent = _subagent(
        tool_names=["custom_thing"],
        available_tools=[custom],
        skill_names=[],
    )
    registry = agent._build_tool_registry()

    assert registry.names == ["custom_thing"]
    assert registry.get("custom_thing") is custom


def test_allowlist_unknown_name_yields_nothing_extra() -> None:
    from contextlib import contextmanager
    from typing import Iterator

    from loguru import logger

    @contextmanager
    def _warnings() -> Iterator[list[str]]:
        records: list[str] = []
        handler_id = logger.add(lambda m: records.append(str(m)), level="WARNING")
        try:
            yield records
        finally:
            logger.remove(handler_id)

    with _warnings() as records:
        agent = _subagent(tool_names=["no_such_tool_xyz"], skill_names=[])
        registry = agent._build_tool_registry()

    # Deny-by-default: nothing resolves, so the sub-agent gets no tools —
    # and that is reported instead of failing silently.
    assert registry.names == []
    assert any("no tools at all" in record for record in records)


def test_empty_tools_get_the_standard_set() -> None:
    agent = _subagent(tool_names=[], skill_names=[])
    registry = agent._build_tool_registry()

    standard = {
        name for name in get_cached_default_registry().names if name != "skills_tool"
    }
    assert standard <= set(registry.names)
    assert "skills_tool" not in registry.names


# ── Skills ────────────────────────────────────────────────────────────


def test_no_skills_declared_means_no_skills_tool(tmp_path: Path) -> None:
    skills = _make_skills(tmp_path / "skills", "alpha", "beta")

    agent = _subagent(tool_names=[], skills_dirs=[skills])
    registry = agent._build_tool_registry()

    assert "skills_tool" not in registry.names
    assert agent._skill_names == []  # from_subagent_config: absent = none


def test_declared_skills_are_restricted(tmp_path: Path) -> None:
    skills = _make_skills(tmp_path / "skills", "alpha", "beta")

    agent = _subagent(tool_names=["grep"], skills_dirs=[skills], skill_names=["alpha"])
    registry = agent._build_tool_registry()

    skills_tool = registry.get("skills_tool")
    assert skills_tool is not None
    assert skills_tool.available_skill_names == ["alpha"]

    allowed = skills_tool.execute(name="alpha")
    assert allowed["name"] == "alpha"

    denied = skills_tool.execute(name="beta")
    assert "not found" in denied["error"]


def test_skills_tool_cannot_be_granted_through_the_tools_allowlist(
    tmp_path: Path,
) -> None:
    skills = _make_skills(tmp_path / "skills", "alpha")

    agent = _subagent(tool_names=["skills_tool"], skills_dirs=[skills], skill_names=[])
    registry = agent._build_tool_registry()

    assert "skills_tool" not in registry.names


# ── Isolation / back-compat ───────────────────────────────────────────


def test_default_registry_is_never_mutated(tmp_path: Path) -> None:
    skills = _make_skills(tmp_path / "skills", "alpha")
    registry_before = set(get_cached_default_registry().names)

    agent = _subagent(
        tool_names=["custom_thing"],
        available_tools=[_CustomTool()],
        skills_dirs=[skills],
        skill_names=["alpha"],
    )
    agent._build_tool_registry()

    assert set(get_cached_default_registry().names) == registry_before
    assert get_cached_default_registry().get("custom_thing") is None


def test_executor_stays_unrestricted(tmp_path: Path) -> None:
    skills = _make_skills(tmp_path / "skills", "alpha")

    executor = AgentTool(
        name="executor",
        description="General-purpose sub-agent",
        skills_dirs=[skills],
    )
    registry = executor._build_tool_registry()

    assert "read_file" in registry.names
    assert "execute_command" in registry.names
    # Skills are automatic for agents built directly (executor / /command)
    assert "skills_tool" in registry.names
    assert registry.get("skills_tool").available_skill_names == ["alpha"]


# ── YAML parsing ──────────────────────────────────────────────────────


def _write_subagent(directory: Path, name: str, body: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.yaml"
    path.write_text(textwrap.dedent(body).lstrip(), encoding="utf-8")
    return path


def test_subagent_yaml_parses_skills(tmp_path: Path) -> None:
    _write_subagent(
        tmp_path,
        "worker",
        """
        name: worker
        objective: "Test worker"
        system_prompt: "You are the worker."
        tools: [grep]
        skills: [alpha, beta]
        """,
    )

    config = SubagentLoader(subagents_dirs=[tmp_path]).list_subagents()[0]

    assert config.tools == ["grep"]
    assert config.skills == ["alpha", "beta"]


def test_subagent_yaml_without_skills_gets_none(tmp_path: Path) -> None:
    _write_subagent(
        tmp_path,
        "worker",
        """
        name: worker
        objective: "Test worker"
        system_prompt: "You are the worker."
        tools: []
        """,
    )

    config = SubagentLoader(subagents_dirs=[tmp_path]).list_subagents()[0]

    assert config.skills is None


def test_subagent_yaml_rejects_malformed_skills(tmp_path: Path) -> None:
    _write_subagent(
        tmp_path,
        "worker",
        """
        name: worker
        objective: "Test worker"
        system_prompt: "You are the worker."
        skills: not-a-list
        """,
    )

    config = SubagentLoader(subagents_dirs=[tmp_path]).list_subagents()[0]

    assert config.skills is None


def test_example_subagent_skills_resolve() -> None:
    """Every skill an example sub-agent declares exists in the project."""
    subagents_dir = (
        Path(__file__).resolve().parent.parent
        / "examples"
        / "harness_yaml"
        / ".kader"
        / "subagents"
    )
    skills_dir = subagents_dir.parent / "skills"
    if not subagents_dir.exists():
        import pytest

        pytest.skip("example not present")

    loader = SkillLoader(skills_dirs=[skills_dir])
    for config in SubagentLoader(subagents_dirs=[subagents_dir]).list_subagents():
        for skill_name in config.skills or []:
            assert loader.load_skill(skill_name) is not None, (
                f"{config.name} declares unknown skill '{skill_name}'"
            )

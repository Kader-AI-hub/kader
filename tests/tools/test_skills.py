import tempfile
from pathlib import Path

import pytest

from kader.tools.skills import Skill, SkillLoader, SkillsTool, default_skills_dirs


@pytest.fixture
def temp_skills_dir():
    """Create a temporary skills directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        skills_dir = Path(tmpdir) / "skills"
        skills_dir.mkdir()
        yield skills_dir


@pytest.fixture
def temp_cwd_skills_dir():
    """Create a temporary .kader directory in cwd."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cwd_kader = Path(tmpdir) / ".kader"
        cwd_kader.mkdir()
        yield cwd_kader


@pytest.fixture
def skill_env(mock_kader_home, monkeypatch, tmp_path):
    """Isolate the default home/cwd skill directories.

    Uses the global mocked home and points Path.cwd() at a fresh project
    directory, so default-directory tests never touch the real filesystem.

    Returns:
        Tuple of (home_dir, project_dir)
    """
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    monkeypatch.setattr(Path, "cwd", staticmethod(lambda: project_dir))
    return mock_kader_home, project_dir


def create_skill(skills_dir: Path, name: str, description: str, content: str) -> None:
    """Helper to create a skill directory with SKILL.md file."""
    skill_dir = skills_dir / name
    skill_dir.mkdir(parents=True)

    frontmatter = f"""---
name: {name}
description: {description}
---

{content}
"""
    (skill_dir / "SKILL.md").write_text(frontmatter)


class TestSkillLoader:
    """Test cases for SkillLoader."""

    def test_load_skill_from_single_directory(self, temp_skills_dir):
        """Test loading a skill from a single directory."""
        create_skill(
            temp_skills_dir,
            "hello",
            "Skill for greeting users",
            "# Hello Skill\n\nGreet with warmth.",
        )

        loader = SkillLoader([temp_skills_dir])
        skill = loader.load_skill("hello")

        assert skill is not None
        assert skill.name == "hello"
        assert skill.description == "Skill for greeting users"
        assert "Greet with warmth" in skill.content

    def test_load_nonexistent_skill(self, temp_skills_dir):
        """Test loading a skill that doesn't exist."""
        loader = SkillLoader([temp_skills_dir])
        skill = loader.load_skill("nonexistent")

        assert skill is None

    def test_list_skills(self, temp_skills_dir):
        """Test listing all skills."""
        create_skill(temp_skills_dir, "hello", "Greeting skill", "Greet users.")
        create_skill(temp_skills_dir, "goodbye", "Farewell skill", "Say goodbye.")

        loader = SkillLoader([temp_skills_dir])
        skills = loader.list_skills()

        assert len(skills) == 2
        skill_names = [s.name for s in skills]
        assert "hello" in skill_names
        assert "goodbye" in skill_names

    def test_list_skills_empty_directory(self, temp_skills_dir):
        """Test listing skills when directory is empty."""
        loader = SkillLoader([temp_skills_dir])
        skills = loader.list_skills()

        assert skills == []

    def test_priority_home_over_cwd(self, temp_skills_dir, temp_cwd_skills_dir):
        """Test that ~/.kader/skills takes priority over ./.kader/."""
        create_skill(temp_cwd_skills_dir, "test_skill", "CWD version", "CWD content")
        create_skill(temp_skills_dir, "test_skill", "Home version", "Home content")

        loader = SkillLoader([temp_skills_dir, temp_cwd_skills_dir])
        skill = loader.load_skill("test_skill")

        assert skill is not None
        assert skill.description == "Home version"
        assert skill.content == "Home content"

    def test_get_description(self, temp_skills_dir):
        """Test getting formatted description of skills."""
        create_skill(temp_skills_dir, "hello", "Greeting skill", "Content")
        create_skill(temp_skills_dir, "search", "Web search skill", "Content")

        loader = SkillLoader([temp_skills_dir])
        description = loader.get_description()

        assert "hello: Greeting skill" in description
        assert "search: Web search skill" in description

    def test_get_description_empty(self, temp_skills_dir):
        """Test getting description when no skills exist."""
        loader = SkillLoader([temp_skills_dir])
        description = loader.get_description()

        assert description == "No skills available."

    def test_skills_directory_not_exists(self):
        """Test when skills directory doesn't exist."""
        loader = SkillLoader([Path("/nonexistent/path")])
        skills = loader.list_skills()

        assert skills == []


class TestDefaultSkillDirs:
    """Tests for the default directories: Kader + cross-harness .agents."""

    def test_default_dirs_include_agents(self, skill_env):
        """Defaults cover ~/.kader, ./.kader, ~/.agents and ./.agents."""
        home, project = skill_env

        assert default_skills_dirs() == [
            home / ".kader" / "skills",
            project / ".kader" / "skills",
            home / ".agents" / "skills",
            project / ".agents" / "skills",
        ]
        assert SkillLoader().skills_dirs == default_skills_dirs()

    def test_load_skill_from_home_agents_dir(self, skill_env):
        """A skill installed by the skills CLI in ~/.agents is loaded."""
        home, _ = skill_env
        agents_skills = home / ".agents" / "skills"
        create_skill(agents_skills, "pr-review", "Review pull requests", "Be strict.")

        skill = SkillLoader().load_skill("pr-review")

        assert skill is not None
        assert skill.description == "Review pull requests"
        assert skill.source == agents_skills

    def test_load_skill_from_project_agents_dir(self, skill_env):
        """A skill in ./.agents/skills is loaded and listed."""
        _, project = skill_env
        agents_skills = project / ".agents" / "skills"
        create_skill(agents_skills, "deploy", "Deploy the app", "Ship it.")

        loader = SkillLoader()
        skill = loader.load_skill("deploy")
        assert skill is not None
        assert skill.content == "Ship it."
        assert skill.source == agents_skills

        skills = loader.list_skills()
        assert [s.name for s in skills] == ["deploy"]
        assert "deploy: Deploy the app" in loader.get_description()

    def test_kader_dirs_take_priority_over_agents(self, skill_env):
        """Same-named skills resolve to the Kader copy, listed once."""
        home, project = skill_env
        dirs = [
            home / ".kader" / "skills",
            project / ".kader" / "skills",
            home / ".agents" / "skills",
            project / ".agents" / "skills",
        ]
        for skills_dir in dirs:
            create_skill(skills_dir, "dup", f"Version from {skills_dir}", "content")

        loader = SkillLoader()
        skill = loader.load_skill("dup")
        assert skill is not None
        assert skill.source == dirs[0]

        skills = loader.list_skills()
        assert len(skills) == 1
        assert skills[0].source == dirs[0]

    def test_project_kader_beats_home_agents(self, skill_env):
        """Project-level Kader skills win over user-level .agents skills."""
        home, project = skill_env
        create_skill(
            project / ".kader" / "skills", "dup", "Project kader", "kader content"
        )
        create_skill(
            home / ".agents" / "skills", "dup", "Home agents", "agents content"
        )

        skill = SkillLoader().load_skill("dup")

        assert skill is not None
        assert skill.description == "Project kader"

    def test_agents_dirs_fill_gaps(self, skill_env):
        """.agents skills appear alongside differently named Kader skills."""
        home, project = skill_env
        create_skill(home / ".kader" / "skills", "kader-only", "Kader skill", "a")
        create_skill(project / ".agents" / "skills", "agents-only", "Agents skill", "b")

        skills = SkillLoader().list_skills()

        assert sorted(s.name for s in skills) == ["agents-only", "kader-only"]

    def test_explicit_dirs_ignore_agents_defaults(self, skill_env, temp_skills_dir):
        """Passing skills_dirs keeps the .agents defaults out of the search."""
        _, project = skill_env
        create_skill(project / ".agents" / "skills", "agents-skill", "Agents", "x")
        create_skill(temp_skills_dir, "custom-skill", "Custom", "y")

        loader = SkillLoader([temp_skills_dir])

        assert loader.skills_dirs == [temp_skills_dir]
        assert [s.name for s in loader.list_skills()] == ["custom-skill"]
        assert loader.load_skill("agents-skill") is None

    def test_missing_directories_are_ignored(self, skill_env):
        """Default directories that do not exist cause no errors."""
        loader = SkillLoader()

        assert loader.list_skills() == []
        assert loader.get_description() == "No skills available."
        assert loader.load_skill("anything") is None

    def test_malformed_frontmatter_is_skipped(self, skill_env):
        """Broken YAML does not raise and yields no skill."""
        _, project = skill_env
        skill_dir = project / ".agents" / "skills" / "broken"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text("---\nname: [broken\n---\nbody\n")

        loader = SkillLoader()

        assert loader.load_skill("broken") is None
        assert loader.list_skills() == []

    def test_malformed_skill_does_not_hide_valid_ones(self, skill_env):
        """One unreadable skill does not break listing the rest."""
        _, project = skill_env
        agents_skills = project / ".agents" / "skills"
        create_skill(agents_skills, "valid", "Valid skill", "content")
        broken_dir = agents_skills / "broken"
        broken_dir.mkdir(parents=True)
        (broken_dir / "SKILL.md").mkdir()  # a directory, not a file

        loader = SkillLoader()

        assert loader.load_skill("broken") is None
        assert [s.name for s in loader.list_skills()] == ["valid"]
        assert "valid: Valid skill" in loader.get_description()

    def test_skills_tool_with_defaults_sees_agents_skills(self, skill_env):
        """SkillsTool() exposes .agents skills without explicit dirs."""
        _, project = skill_env
        create_skill(
            project / ".agents" / "skills", "deploy", "Deploy skill", "Ship it."
        )

        tool = SkillsTool()

        assert "deploy: Deploy skill" in tool.description
        result = tool.execute(name="deploy")
        assert "error" not in result
        assert result["content"] == "Ship it."
        assert result["source"] == str(project / ".agents" / "skills")


class TestSkillsTool:
    """Test cases for SkillsTool."""

    def test_skills_tool_execute_success(self, temp_skills_dir):
        """Test successfully loading a skill."""
        create_skill(
            temp_skills_dir,
            "hello",
            "Greeting skill",
            "# Hello\n\nAlways greet warmly.",
        )

        tool = SkillsTool([temp_skills_dir])
        result = tool.execute(name="hello")

        assert "error" not in result
        assert result["name"] == "hello"
        assert result["description"] == "Greeting skill"
        assert "Always greet warmly" in result["content"]

    def test_skills_tool_execute_not_found(self, temp_skills_dir):
        """Test loading a non-existent skill."""
        tool = SkillsTool([temp_skills_dir])
        result = tool.execute(name="nonexistent")

        assert "error" in result
        assert "not found" in result["error"]
        assert "available_skills" in result

    def test_skills_tool_execute_no_name(self, temp_skills_dir):
        """Test executing without providing a skill name."""
        tool = SkillsTool([temp_skills_dir])
        result = tool.execute(name="")

        assert "error" in result
        assert "required" in result["error"].lower()

    def test_skills_tool_get_interruption_message(self, temp_skills_dir):
        """Test getting interruption message."""
        tool = SkillsTool([temp_skills_dir])
        message = tool.get_interruption_message(name="hello")

        assert message == "execute skill: hello"

    def test_skills_tool_schema(self, temp_skills_dir):
        """Test that the tool has correct schema."""
        tool = SkillsTool([temp_skills_dir])

        assert tool.name == "skills_tool"
        assert tool.schema.category.value == "utility"

        params = {p.name: p for p in tool.schema.parameters}
        assert "name" in params
        assert params["name"].type == "string"


@pytest.mark.asyncio
async def test_skills_tool_aexecute(temp_skills_dir):
    """Test async execution."""
    create_skill(temp_skills_dir, "test", "Test skill", "Test content")

    tool = SkillsTool([temp_skills_dir])
    result = await tool.aexecute(name="test")
    assert result["name"] == "test"


class TestSkill:
    """Test cases for Skill dataclass."""

    def test_skill_creation(self):
        """Test creating a Skill instance."""
        skill = Skill(
            name="test",
            description="Test description",
            content="Test content",
        )

        assert skill.name == "test"
        assert skill.description == "Test description"
        assert skill.content == "Test content"

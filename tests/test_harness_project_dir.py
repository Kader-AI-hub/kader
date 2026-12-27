"""Tests for harness project-directory resolution and .kader discovery."""

from __future__ import annotations

from pathlib import Path

from kader.harness import (
    BaseHarness,
    build_yaml_harness,
    find_closest_kader_dir,
    load_harness_config,
    resolve_project_kader_dir,
)
from kader.harness.callbacks import load_callbacks_from_settings
from kader.harness.settings import load_settings
from kader.harness.tools import load_tools_from_settings
from kader.harness.tools.loader import ToolLoader
from kader.workflows.subagents import SubagentLoader


class _StubWorkflow:
    session_id = "stub-session"


class _DummyUI:
    """Every HarnessUI method as a no-op (needed by the real _create_workflow)."""

    def print_raw(self, *args, **kwargs) -> None: ...
    def print_user_message(self, message: str) -> None: ...
    def print_assistant_message(self, *args, **kwargs) -> None: ...
    def print_system_message(self, *args, **kwargs) -> None: ...
    def print_panel(self, *args, **kwargs) -> None: ...
    def print_table(self, *args, **kwargs) -> None: ...
    def clear(self) -> None: ...
    def start_spinner(self) -> None: ...
    def stop_spinner(self) -> None: ...
    def confirm_tool(self, message) -> tuple[bool, str | None]:
        return (True, None)

    def direct_execution(self, *args, **kwargs) -> None: ...
    def tool_execution_result(self, *args, **kwargs) -> None: ...
    def display_tool_content(self, *args, **kwargs) -> None: ...
    def command_output(self, output: str) -> None: ...
    def command_input(self) -> str | None:
        return None

    def subagent_start(self, agent_name: str) -> None: ...
    def subagent_end(self, agent_name: str) -> None: ...

    def can_ask(self) -> bool:
        return False

    async def choice(self, message, options):
        return None

    async def prompt(self, text: str) -> str:
        return ""


def _stub_workflow_creation(monkeypatch) -> None:
    monkeypatch.setattr(
        BaseHarness,
        "_create_workflow",
        lambda self, model_name, session_id=None: _StubWorkflow(),
    )


def _tree(root: Path, *dirs: str) -> Path:
    """Create ``root/<dirs>`` and return it."""
    path = root
    for part in dirs:
        path = path / part
        path.mkdir(parents=True, exist_ok=True)
    return path


class _PlainHarness(BaseHarness):
    """No overrides: project dir falls back to the CWD."""

    name = "plain_project"
    valid_agent_ids: set[str] = set()

    def __init__(self) -> None:
        self.ui = _DummyUI()
        super().__init__()

    def _create_workflow(self, model_name, session_id=None):
        return _StubWorkflow()


class _NestedHarness(BaseHarness):
    """Anchors on a sub-directory and walks up to the closest .kader."""

    name = "nested_project"
    valid_agent_ids: set[str] = set()

    def __init__(self, project_dir: Path) -> None:
        self.ui = _DummyUI()
        self.project_dir = project_dir
        self.walk_up_project_dir = True
        super().__init__()

    def _create_workflow(self, model_name, session_id=None):
        return _StubWorkflow()


class _RealWorkflowHarness(BaseHarness):
    """Keeps the real ``_create_workflow`` (workflow class is monkeypatched)."""

    name = "real_workflow"
    valid_agent_ids: set[str] = set()

    def __init__(self, project_dir: Path) -> None:
        self.ui = _DummyUI()
        self.project_dir = project_dir
        self.walk_up_project_dir = True
        super().__init__()


# ── Resolver ──────────────────────────────────────────────────────────


def test_closest_kader_dir_wins(tmp_path: Path) -> None:
    _tree(tmp_path, "project", ".kader")
    _tree(tmp_path, ".kader")
    anchor = _tree(tmp_path, "project", "src")

    assert find_closest_kader_dir(anchor) == tmp_path / "project" / ".kader"


def test_closest_kader_dir_ignores_non_directories(tmp_path: Path) -> None:
    (tmp_path / ".kader").write_text("not a directory", encoding="utf-8")
    project_kader = _tree(tmp_path, "project", ".kader")

    assert find_closest_kader_dir(tmp_path / "project") == project_kader


def test_closest_kader_dir_none_when_absent(tmp_path: Path) -> None:
    anchor = _tree(tmp_path, "deep", "er")
    # On Windows tmp_path sits under the user profile, so bound the walk to
    # the controlled subtree rather than relying on uncontrolled ancestors.
    assert find_closest_kader_dir(anchor, stop_at=tmp_path) is None


def test_find_closest_kader_dir_stop_at_is_inclusive(tmp_path: Path) -> None:
    outer = _tree(tmp_path, "outer", ".kader")
    boundary = _tree(tmp_path, "outer", "project")
    inner = _tree(boundary, "src")

    assert find_closest_kader_dir(inner, stop_at=boundary) is None
    assert find_closest_kader_dir(inner, stop_at=tmp_path / "outer") == outer


def test_resolve_without_walk_up_uses_exact_dir(tmp_path: Path) -> None:
    project = _tree(tmp_path, "project")
    _tree(tmp_path, ".kader")

    assert resolve_project_kader_dir(project) == project / ".kader"
    assert resolve_project_kader_dir(project, walk_up=True) == tmp_path / ".kader"


def test_resolve_walk_up_falls_back_when_none_found(tmp_path: Path) -> None:
    project = _tree(tmp_path, "project")

    # No .kader inside the controlled temp tree → exact dir is returned even
    # when an uncontrolled ancestor (e.g. Windows' user profile) has .kader.
    assert (
        resolve_project_kader_dir(project, walk_up=True, stop_at=tmp_path)
        == project / ".kader"
    )


# ── BaseHarness defaults (Kader CLI must stay unchanged) ──────────────


def test_harness_project_dir_defaults_to_cwd_without_walk_up(
    monkeypatch, tmp_path: Path
) -> None:
    _tree(tmp_path, ".kader")
    project = _tree(tmp_path, "sub")
    monkeypatch.setattr(Path, "cwd", lambda: project)
    _stub_workflow_creation(monkeypatch)

    harness = _PlainHarness()

    # No walk-up: exactly <cwd>/.kader, even though a parent has one
    assert harness.project_dir == project
    assert harness.project_kader_dir == project / ".kader"
    assert harness.walk_up_project_dir is False


def test_harness_walk_up_uses_closest_kader(monkeypatch, tmp_path: Path) -> None:
    project_kader = _tree(tmp_path, "project", ".kader")
    anchor = _tree(tmp_path, "project", "src")
    _stub_workflow_creation(monkeypatch)

    harness = _NestedHarness(anchor)

    assert harness.project_dir == anchor
    assert harness.project_kader_dir == project_kader


def test_kader_cli_harness_keeps_cwd_defaults() -> None:
    from cli.app import KaderApp

    assert KaderApp.project_dir is None
    assert KaderApp.walk_up_project_dir is False


# ── Directory lists handed to loaders ─────────────────────────────────


def test_project_directory_lists(monkeypatch, tmp_path: Path) -> None:
    project_kader = _tree(tmp_path, ".kader")
    _stub_workflow_creation(monkeypatch)
    monkeypatch.setattr(Path, "cwd", lambda: tmp_path)

    harness = _PlainHarness()

    home = Path.home()
    assert harness._subagents_dirs() == [
        home / ".kader" / "subagents",
        project_kader / "subagents",
    ]
    assert harness._skills_dirs() == [
        home / ".kader" / "skills",
        project_kader / "skills",
        home / ".agents" / "skills",
        project_kader / ".agents" / "skills",
    ]
    assert harness._commands_dirs() == [
        home / ".kader" / "commands",
        project_kader / "commands",
    ]


def test_workflow_receives_project_dirs(monkeypatch, tmp_path: Path) -> None:
    project_kader = _tree(tmp_path, "proj", ".kader")
    captured: dict[str, object] = {}

    class _Recorder:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)
            self.session_id = kwargs.get("session_id") or "rec"

    import kader.harness.base as base_mod

    monkeypatch.setattr(base_mod, "PlannerExecutorWorkflow", _Recorder)
    monkeypatch.setattr(
        base_mod.LLMProviderFactory,
        "create_provider",
        lambda model, **kwargs: object(),
        raising=False,
    )

    harness = _RealWorkflowHarness(tmp_path / "proj")

    assert captured["subagents_dirs"] == [
        Path.home() / ".kader" / "subagents",
        project_kader / "subagents",
    ]
    assert captured["skills_dirs"] == [
        Path.home() / ".kader" / "skills",
        project_kader / "skills",
        Path.home() / ".agents" / "skills",
        project_kader / ".agents" / "skills",
    ]
    assert harness.project_kader_dir == project_kader


# ── Custom tools / callbacks ──────────────────────────────────────────


def test_project_tools_come_from_harness_dir(monkeypatch, tmp_path: Path) -> None:
    project_kader = _tree(tmp_path, "proj", ".kader")
    seen: list[list[Path]] = []

    monkeypatch.setattr(
        ToolLoader,
        "list_tools",
        lambda self: seen.append(list(self.tools_dirs)) or [],
    )

    load_tools_from_settings(load_settings(), project_kader_dir=project_kader)

    assert project_kader / "custom" / "tools" in seen[0]


def test_project_callbacks_come_from_harness_dir(monkeypatch, tmp_path: Path) -> None:
    project_kader = _tree(tmp_path, "proj", ".kader")
    seen: list[list[Path]] = []

    from kader.callbacks.loader import CallbackLoader

    monkeypatch.setattr(
        CallbackLoader,
        "list_callbacks",
        lambda self: seen.append(list(self.callbacks_dirs)) or [],
    )

    load_callbacks_from_settings(load_settings(), project_kader_dir=project_kader)

    assert project_kader / "custom" / "callbacks" in seen[0]


def test_loaders_default_to_cwd_when_not_given(monkeypatch, tmp_path: Path) -> None:
    seen: list[list[Path]] = []
    monkeypatch.setattr(
        ToolLoader,
        "list_tools",
        lambda self: seen.append(list(self.tools_dirs)) or [],
    )
    monkeypatch.setattr(Path, "cwd", lambda: tmp_path)

    load_tools_from_settings(load_settings())

    assert seen[0] == [tmp_path / ".kader" / "custom" / "tools"]


# ── YAML harness ──────────────────────────────────────────────────────


def test_yaml_harness_anchors_on_its_file(tmp_path: Path, monkeypatch) -> None:
    project_kader = _tree(tmp_path, "proj", ".kader")
    yaml_path = tmp_path / "proj" / "harness.yaml"
    yaml_path.write_text("name: anchored\n", encoding="utf-8")
    _stub_workflow_creation(monkeypatch)

    harness = build_yaml_harness(yaml_path)

    assert harness.project_dir == yaml_path.parent
    assert harness.walk_up_project_dir is True
    assert harness.project_kader_dir == project_kader


def test_yaml_harness_walks_up_from_subdirectory(tmp_path: Path, monkeypatch) -> None:
    project_kader = _tree(tmp_path, "proj", ".kader")
    nested = _tree(tmp_path, "proj", "config")
    yaml_path = nested / "harness.yaml"
    yaml_path.write_text("name: nested_yaml\n", encoding="utf-8")
    _stub_workflow_creation(monkeypatch)

    harness = build_yaml_harness(yaml_path)

    assert harness.project_dir == nested
    assert harness.project_kader_dir == project_kader


def test_yaml_harness_is_independent_of_cwd(tmp_path: Path, monkeypatch) -> None:
    """Running from elsewhere must not change which .kader is used."""
    project_kader = _tree(tmp_path, "proj", ".kader")
    yaml_path = tmp_path / "proj" / "harness.yaml"
    yaml_path.write_text("name: anchored\n", encoding="utf-8")
    elsewhere = _tree(tmp_path, "elsewhere")
    monkeypatch.setattr(Path, "cwd", lambda: elsewhere)
    _stub_workflow_creation(monkeypatch)

    harness = build_yaml_harness(yaml_path)

    assert harness.project_kader_dir == project_kader
    assert harness._subagents_dirs()[1] == project_kader / "subagents"


def test_shipped_example_finds_its_subagent(monkeypatch) -> None:
    """examples/harness_yaml/.kader must be reachable from the repo root."""
    example = (
        Path(__file__).resolve().parent.parent
        / "examples"
        / "harness_yaml"
        / "reviewer.yaml"
    )
    if not example.exists():
        import pytest

        pytest.skip("example not present")

    _stub_workflow_creation(monkeypatch)
    harness = build_yaml_harness(example)

    assert harness.project_kader_dir == example.parent / ".kader"

    loader = SubagentLoader(subagents_dirs=harness._subagents_dirs())
    subagents_dir = example.parent / ".kader" / "subagents"
    expected = {p.stem for p in subagents_dir.glob("*.yaml")}
    assert {c.name for c in loader.list_subagents()} == expected


def test_shipped_example_config_records_source_path() -> None:
    example = (
        Path(__file__).resolve().parent.parent
        / "examples"
        / "harness_yaml"
        / "reviewer.yaml"
    )
    if not example.exists():
        import pytest

        pytest.skip("example not present")

    config = load_harness_config(example)

    assert config.source_path == example.resolve()

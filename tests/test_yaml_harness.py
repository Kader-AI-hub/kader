"""Tests for YAML-driven harnesses."""

from __future__ import annotations

import asyncio
import textwrap
from pathlib import Path

import pytest

from kader.harness import (
    HarnessConfigError,
    PlainUI,
    YamlHarness,
    build_yaml_harness,
    load_harness_config,
    run_harness_loop,
    run_yaml_harness,
)
from kader.harness.base import BaseHarness
from kader.harness.settings import AgentModelSpec, load_settings, save_settings
from kader.tools import get_cached_default_registry
from kader.workflows.subagents import SubagentLoader, load_subagents_from_settings


def _write_yaml(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "harness.yaml"
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return path


def _write_settings(**overrides):
    """Write settings into the (mocked) home directory."""
    settings = load_settings()
    for key, value in overrides.items():
        setattr(settings, key, value)
    save_settings(settings)
    return settings


class _StubWorkflow:
    session_id = "stub-session"


def _stub_workflow_creation(monkeypatch) -> None:
    monkeypatch.setattr(
        BaseHarness,
        "_create_workflow",
        lambda self, model_name, session_id=None: _StubWorkflow(),
    )


# ── Loading / validation ──────────────────────────────────────────────


def test_load_full_config(tmp_path: Path) -> None:
    path = _write_yaml(
        tmp_path,
        """
        name: reviewer
        executor_names: [worker, helper]
        memory_dir: ~/custom-memory
        valid_agent_ids: [reviewer, reviewer_planner]
        use_persistence: false
        interrupt_before_tool: false
        main_agent_provider: google
        main_agent_model: gemini-2.5-pro
        sub_agent_provider: anthropic
        sub_agent_model: claude-4
        """,
    )

    config = load_harness_config(path)

    assert config.name == "reviewer"
    assert config.executor_names == ["worker", "helper"]
    assert config.memory_dir == "~/custom-memory"
    assert config.valid_agent_ids == ["reviewer", "reviewer_planner"]
    assert config.use_persistence is False
    assert config.interrupt_before_tool is False
    assert config.main_agent_provider == "google"
    assert config.main_agent_model == "gemini-2.5-pro"
    assert config.sub_agent_provider == "anthropic"
    assert config.sub_agent_model == "claude-4"


def test_omitted_keys_are_none(tmp_path: Path) -> None:
    path = _write_yaml(tmp_path, "name: minimal\n")

    config = load_harness_config(path)

    assert config.name == "minimal"
    assert config.executor_names is None
    assert config.memory_dir is None
    assert config.valid_agent_ids is None
    assert config.use_persistence is None
    assert config.interrupt_before_tool is None
    assert config.main_agent_provider is None
    assert config.main_agent_model is None
    assert config.sub_agent_provider is None
    assert config.sub_agent_model is None


def test_name_defaults_to_file_stem(tmp_path: Path) -> None:
    path = tmp_path / "my-agent.yaml"
    path.write_text("use_persistence: true\n", encoding="utf-8")

    config = load_harness_config(path)

    assert config.name == "my-agent"


def test_unknown_key_raises_with_valid_keys(tmp_path: Path) -> None:
    path = _write_yaml(tmp_path, "model: gpt-4o\n")

    with pytest.raises(HarnessConfigError) as exc:
        load_harness_config(path)

    message = str(exc.value)
    assert "unknown key 'model'" in message
    assert "main_agent_model" in message
    assert "use_persistence" in message


@pytest.mark.parametrize(
    "body",
    [
        'use_persistence: "yes"',
        "interrupt_before_tool: 1",
        'executor_names: "executor"',
        "executor_names: [42]",
        "name: 5",
        "memory_dir: 42",
        "valid_agent_ids: [ok, 7]",
        'main_agent_model: ""',
        'sub_agent_provider: ""',
    ],
)
def test_invalid_values_raise(tmp_path: Path, body: str) -> None:
    path = _write_yaml(tmp_path, body)

    with pytest.raises(HarnessConfigError):
        load_harness_config(path)


def test_unknown_provider_raises(tmp_path: Path) -> None:
    path = _write_yaml(tmp_path, "main_agent_provider: nope\n")

    with pytest.raises(HarnessConfigError) as exc:
        load_harness_config(path)

    assert "unknown provider 'nope'" in str(exc.value)


def test_shipped_example_subagent_is_discoverable(monkeypatch) -> None:
    """The project-level sub-agent shipped with the example must load."""
    example_dir = Path(__file__).resolve().parent.parent / "examples" / "harness_yaml"
    if not (example_dir / ".kader" / "subagents").exists():
        pytest.skip("example subagent not present")

    # Project-level sub-agents are discovered from ./.kader/subagents, i.e.
    # relative to the current directory — running from the example dir finds it.
    monkeypatch.setattr(Path, "cwd", lambda: example_dir)

    loader = SubagentLoader()
    configs = {c.name: c for c in loader.list_subagents()}

    expected = {p.stem for p in (example_dir / ".kader" / "subagents").glob("*.yaml")}
    assert set(configs) == expected
    config = configs["docs-writer"]
    assert config.tools == [
        "read_file",
        "read_directory",
        "grep",
        "glob",
        "write_file",
        "edit_file",
    ]
    assert "documentation" in config.objective.lower()

    # Every tool name must exist in the default registry — AgentTool skips
    # unknown names silently, so a typo would disable the tool unnoticed.
    registry = get_cached_default_registry()
    for tool_name in config.tools:
        assert registry.get(tool_name) is not None, tool_name

    # Project-level sub-agents are always enabled: no settings.json entry.
    assert {c.name for c in load_subagents_from_settings(loader, [])} == expected


def test_shipped_example_yaml_is_valid() -> None:
    """The example in examples/harness_yaml must stay loadable."""
    example = (
        Path(__file__).resolve().parent.parent
        / "examples"
        / "harness_yaml"
        / "reviewer.yaml"
    )
    if not example.exists():
        pytest.skip("example not present")

    config = load_harness_config(example)

    assert config.name == "reviewer"
    assert config.use_persistence is False
    assert config.interrupt_before_tool is True
    # Model choice may be tweaked by hand; the pins must stay in place
    assert config.main_agent_provider == "opencode_go"
    assert config.sub_agent_provider == "opencode_go"
    assert config.main_agent_model
    assert config.sub_agent_model
    assert config.valid_agent_ids == []


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(HarnessConfigError, match="file not found"):
        load_harness_config(tmp_path / "absent.yaml")


def test_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(HarnessConfigError, match="expected a file"):
        load_harness_config(tmp_path)


def test_malformed_yaml_raises(tmp_path: Path) -> None:
    path = tmp_path / "broken.yaml"
    path.write_text("name: [unclosed\n", encoding="utf-8")

    with pytest.raises(HarnessConfigError, match="invalid YAML"):
        load_harness_config(path)


def test_empty_file_raises(tmp_path: Path) -> None:
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")

    with pytest.raises(HarnessConfigError, match="empty file"):
        load_harness_config(path)


def test_non_mapping_yaml_raises(tmp_path: Path) -> None:
    path = tmp_path / "list.yaml"
    path.write_text("- one\n- two\n", encoding="utf-8")

    with pytest.raises(HarnessConfigError, match="expected a mapping"):
        load_harness_config(path)


def test_all_errors_reported_together(tmp_path: Path) -> None:
    path = _write_yaml(
        tmp_path,
        """
        bogus: 1
        use_persistence: "yes"
        main_agent_provider: nope
        """,
    )

    with pytest.raises(HarnessConfigError) as exc:
        load_harness_config(path)

    message = str(exc.value)
    assert "unknown key 'bogus'" in message
    assert "use_persistence" in message
    assert "unknown provider 'nope'" in message


# ── Building the harness ──────────────────────────────────────────────


def test_build_maps_config_to_harness(tmp_path: Path, monkeypatch) -> None:
    _stub_workflow_creation(monkeypatch)
    path = _write_yaml(
        tmp_path,
        """
        name: reviewer
        executor_names: [worker]
        memory_dir: ~/custom-memory
        valid_agent_ids: [reviewer]
        use_persistence: false
        interrupt_before_tool: false
        main_agent_provider: google
        main_agent_model: gemini-2.5-pro
        sub_agent_provider: anthropic
        sub_agent_model: claude-4
        """,
    )

    harness = build_yaml_harness(path)

    assert harness.name == "reviewer"
    assert harness.executor_names == ["worker"]
    assert harness.memory_dir == Path.home() / "custom-memory"
    assert harness.valid_agent_ids == {"reviewer"}
    assert harness.use_persistence is False
    assert harness.interrupt_before_tool is False
    assert harness._current_model == "google:gemini-2.5-pro"
    assert harness._current_sub_model == "anthropic:claude-4"
    assert isinstance(harness.ui, PlainUI)


def test_build_falls_back_to_settings(tmp_path: Path, monkeypatch) -> None:
    _stub_workflow_creation(monkeypatch)
    _write_settings(
        main_agent_provider="google",
        main_agent_model="gemini-flash",
        sub_agent_provider="mistral",
        sub_agent_model="mistral-sm",
    )
    path = _write_yaml(tmp_path, "name: from_settings\n")

    harness = build_yaml_harness(path)

    assert harness.name == "from_settings"
    assert harness.use_persistence is False  # settings default
    assert harness.interrupt_before_tool is True  # settings default
    assert harness._current_model == "google:gemini-flash"
    assert harness._current_sub_model == "mistral:mistral-sm"
    assert not harness._is_model_pinned("main")
    assert not harness._is_model_pinned("sub")


def test_yaml_overrides_settings(tmp_path: Path, monkeypatch) -> None:
    _stub_workflow_creation(monkeypatch)
    _write_settings(
        main_agent_provider="ollama",
        main_agent_model="glm-5:cloud",
        use_persistence=True,
        interrupt_before_tool=True,
    )
    path = _write_yaml(
        tmp_path,
        """
        main_agent_model: custom-model
        use_persistence: false
        """,
    )

    harness = build_yaml_harness(path)

    # Declared in the YAML → programmatic override
    assert harness.main_agent_model == "custom-model"
    assert harness.use_persistence is False
    # Not declared → settings
    assert harness.main_agent_provider == "ollama"
    assert harness.interrupt_before_tool is True
    # Pinned agent: /models must not touch it
    assert harness._is_model_pinned("main")
    assert not harness._is_model_pinned("sub")

    # Saving settings never writes the YAML values
    save_settings(harness._settings)
    saved = load_settings()
    assert saved.main_agent_model == "glm-5:cloud"
    assert saved.use_persistence is True


def test_default_valid_agent_ids_pair(tmp_path: Path, monkeypatch) -> None:
    _stub_workflow_creation(monkeypatch)
    path = _write_yaml(tmp_path, "name: reviewer\n")

    harness = build_yaml_harness(path)

    assert harness.valid_agent_ids == {"reviewer", "reviewer_planner"}


# ── PlainUI ───────────────────────────────────────────────────────────


def test_confirm_tool_rejects_when_not_interactive(monkeypatch) -> None:
    ui = PlainUI()
    monkeypatch.setattr(ui, "_stdin_interactive", lambda: False)

    approved, reason = ui.confirm_tool("Run `rm -rf /tmp/x`?")

    assert approved is False
    assert reason is not None


def test_confirm_tool_approves_yes(monkeypatch) -> None:
    ui = PlainUI()
    monkeypatch.setattr(ui, "_stdin_interactive", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _prompt="": "y")

    approved, reason = ui.confirm_tool("Do it?")

    assert approved is True
    assert reason is None


def test_confirm_tool_rejects_no(monkeypatch) -> None:
    ui = PlainUI()
    monkeypatch.setattr(ui, "_stdin_interactive", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _prompt="": "n")

    approved, reason = ui.confirm_tool("Do it?")

    assert approved is False
    assert reason is None


def test_confirm_tool_eof_marks_exhausted(monkeypatch) -> None:
    ui = PlainUI()
    monkeypatch.setattr(ui, "_stdin_interactive", lambda: True)

    def _raise(_prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", _raise)

    approved, _ = ui.confirm_tool("Do it?")

    assert approved is False
    assert ui.stdin_exhausted is True


# ── Running ───────────────────────────────────────────────────────────


class _ScriptedUI(PlainUI):
    """PlainUI whose prompts return a fixed list of lines."""

    def __init__(self, lines: list[str]) -> None:
        super().__init__()
        self._lines = list(lines)

    async def prompt(self, text: str) -> str:
        if not self._lines:
            self.stdin_exhausted = True
            return ""
        return self._lines.pop(0)


class _FakeHarness:
    """Harness double: records messages instead of running a workflow."""

    def __init__(self, ui: PlainUI) -> None:
        self.ui = ui
        self.messages: list[str] = []

    async def _handle_chat(self, message: str) -> None:
        self.messages.append(message)


def test_loop_runs_until_exit() -> None:
    harness = _FakeHarness(_ScriptedUI(["hello", "", "exit", "never"]))

    code = asyncio.run(run_harness_loop(harness))

    assert code == 0
    assert harness.messages == ["hello"]


def test_loop_stops_on_exhausted_stdin() -> None:
    harness = _FakeHarness(_ScriptedUI([]))

    code = asyncio.run(run_harness_loop(harness))

    assert code == 0
    assert harness.messages == []


def test_loop_quit_also_works() -> None:
    harness = _FakeHarness(_ScriptedUI(["first", "QUIT"]))

    code = asyncio.run(run_harness_loop(harness))

    assert code == 0
    assert harness.messages == ["first"]


def test_run_yaml_harness_one_shot(tmp_path: Path, monkeypatch, capsys) -> None:
    _stub_workflow_creation(monkeypatch)
    path = _write_yaml(tmp_path, "name: oneshot\nuse_persistence: false\n")

    seen: list[str] = []

    async def fake_chat(self, message: str) -> None:
        seen.append(message)

    monkeypatch.setattr(YamlHarness, "_handle_chat", fake_chat)

    code = asyncio.run(run_yaml_harness(path, "fix the tests"))

    assert code == 0
    assert seen == ["fix the tests"]
    out = capsys.readouterr().out
    assert "[harness] planner=" in out
    assert "[harness] persistence=False" in out


def test_run_yaml_harness_loop(tmp_path: Path, monkeypatch, capsys) -> None:
    _stub_workflow_creation(monkeypatch)
    path = _write_yaml(tmp_path, "name: loopy\n")

    seen: list[str] = []

    async def fake_chat(self, message: str) -> None:
        seen.append(message)

    monkeypatch.setattr(YamlHarness, "_handle_chat", fake_chat)

    ui = _ScriptedUI(["one", "exit"])
    code = asyncio.run(run_yaml_harness(path, ui=ui))

    assert code == 0
    assert seen == ["one"]
    out = capsys.readouterr().out
    assert "[harness] planner=" in out
    assert "Type a message" in out


# ── Per-agent blocks (provider + model + thinking effort) ────────────


def test_load_agent_blocks(tmp_path: Path) -> None:
    path = _write_yaml(
        tmp_path,
        """
        name: reviewer
        main_agent:
          provider: google
          model: gemini-4-neon
          thinking_effort: medium
        sub_agent:
          provider: ollama
          model: glm-5:cloud
        """,
    )

    config = load_harness_config(path)

    assert config.main_agent is not None
    assert config.main_agent.provider == "google"
    assert config.main_agent.model == "gemini-4-neon"
    assert config.main_agent.thinking_effort == "medium"
    assert config.sub_agent is not None
    assert config.sub_agent.provider == "ollama"
    # An unset effort stays unset so settings.json can provide one
    assert config.sub_agent.thinking_effort is None

    # Legacy flat views keep working
    assert config.main_agent_provider == "google"
    assert config.main_agent_model == "gemini-4-neon"
    assert config.sub_agent_provider == "ollama"
    assert config.sub_agent_model == "glm-5:cloud"


def test_block_with_only_an_effort(tmp_path: Path) -> None:
    path = _write_yaml(
        tmp_path,
        """
        main_agent:
          thinking_effort: low
        """,
    )

    config = load_harness_config(path)

    assert config.main_agent is not None
    assert config.main_agent.thinking_effort == "low"
    assert config.main_agent.provider is None
    assert config.main_agent_provider is None


def test_unknown_block_subkey_raises(tmp_path: Path) -> None:
    path = _write_yaml(
        tmp_path,
        """
        main_agent:
          provider: google
          temperature: 0.5
        """,
    )

    with pytest.raises(HarnessConfigError, match="unknown key"):
        load_harness_config(path)


def test_invalid_effort_in_block_raises(tmp_path: Path) -> None:
    path = _write_yaml(
        tmp_path,
        """
        main_agent:
          provider: google
          thinking_effort: warp
        """,
    )

    with pytest.raises(HarnessConfigError, match="thinking_effort"):
        load_harness_config(path)


def test_non_mapping_block_raises(tmp_path: Path) -> None:
    path = _write_yaml(tmp_path, "main_agent: google\n")

    with pytest.raises(HarnessConfigError, match="must be a mapping"):
        load_harness_config(path)


def test_invalid_provider_in_block_raises(tmp_path: Path) -> None:
    path = _write_yaml(
        tmp_path,
        """
        main_agent:
          provider: nope
          model: some-model
        """,
    )

    with pytest.raises(HarnessConfigError, match="Invalid provider"):
        load_harness_config(path)


def test_empty_string_in_block_raises(tmp_path: Path) -> None:
    path = _write_yaml(
        tmp_path,
        """
        main_agent:
          provider: ""
        """,
    )

    with pytest.raises(HarnessConfigError, match="provider must be"):
        load_harness_config(path)


def test_legacy_flat_keys_still_load(tmp_path: Path) -> None:
    path = _write_yaml(
        tmp_path,
        """
        name: legacy
        main_agent_provider: google
        main_agent_model: gemini-2.5-pro
        """,
    )

    config = load_harness_config(path)

    assert config.main_agent is not None
    assert config.main_agent.provider == "google"
    assert config.main_agent.model == "gemini-2.5-pro"
    assert config.main_agent_provider == "google"
    assert config.main_agent_model == "gemini-2.5-pro"


def test_block_wins_over_flat_keys(tmp_path: Path) -> None:
    path = _write_yaml(
        tmp_path,
        """
        main_agent:
          provider: google
          model: gemini-4-neon
        main_agent_provider: ollama
        main_agent_model: glm-5:cloud
        """,
    )

    config = load_harness_config(path)

    assert config.main_agent is not None
    assert config.main_agent.provider == "google"
    assert config.main_agent.model == "gemini-4-neon"


def test_build_yaml_harness_applies_the_block(tmp_path: Path, monkeypatch) -> None:
    _stub_workflow_creation(monkeypatch)
    path = _write_yaml(
        tmp_path,
        """
        name: with_effort
        main_agent:
          provider: google
          model: gemini-4-neon
          thinking_effort: medium
        """,
    )

    harness = build_yaml_harness(path)

    assert harness.main_agent is not None
    assert harness.main_agent.thinking_effort == "medium"
    assert harness._current_model == "google:gemini-4-neon"
    assert harness._current_effort == "medium"
    # Nothing declared for the executor: settings provides it
    assert harness._current_sub_model


def test_effort_falls_back_to_settings_when_yaml_omits_it(
    tmp_path: Path, monkeypatch
) -> None:
    _stub_workflow_creation(monkeypatch)
    _write_settings(
        main_agent=AgentModelSpec(
            provider="ollama", model="glm-5:cloud", thinking_effort="high"
        )
    )
    path = _write_yaml(tmp_path, "name: from_settings\n")

    harness = build_yaml_harness(path)

    assert harness._current_model == "ollama:glm-5:cloud"
    assert harness._current_effort == "high"


def test_yaml_effort_overrides_settings_effort(tmp_path: Path, monkeypatch) -> None:
    _stub_workflow_creation(monkeypatch)
    _write_settings(
        main_agent=AgentModelSpec(
            provider="ollama", model="glm-5:cloud", thinking_effort="high"
        )
    )
    path = _write_yaml(
        tmp_path,
        """
        name: yaml_wins
        main_agent:
          thinking_effort: low
        """,
    )

    harness = build_yaml_harness(path)

    # Model from settings, effort from the YAML block
    assert harness._current_model == "ollama:glm-5:cloud"
    assert harness._current_effort == "low"

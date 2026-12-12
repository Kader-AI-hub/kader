"""Tests for programmatic model overrides (planner + executor)."""

from __future__ import annotations

import pytest

from kader.harness import BaseHarness
from kader.harness.settings import KaderSettings, load_settings, save_settings

# ── Test doubles ──────────────────────────────────────────────────────


class RecordingUI:
    """Minimal HarnessUI: records the /models interactions."""

    def __init__(self, choice_key: str | None = None, prompt_text: str = "") -> None:
        self.choice_key = choice_key
        self.prompt_text = prompt_text
        self.choice_options: list[tuple[str, str]] | None = None
        self.system_messages: list[str] = []
        self.choice_calls = 0

    # ── Output ───────────────────────────────────────────────────────
    def print_raw(self, *args, **kwargs) -> None: ...
    def print_user_message(self, message: str) -> None: ...
    def print_assistant_message(
        self, message, model_name=None, usage_cost=None, session_title=None
    ) -> None: ...
    def print_system_message(self, message: str, style: str = "kader.info") -> None:
        self.system_messages.append(message)

    def print_panel(self, title, body, border_style="cyan") -> None: ...
    def print_table(self, title, columns, rows) -> None: ...
    def clear(self) -> None: ...
    def start_spinner(self) -> None: ...
    def stop_spinner(self) -> None: ...

    # ── Agent-thread callbacks ───────────────────────────────────────
    def confirm_tool(self, message) -> tuple[bool, str | None]:
        return (True, None)

    def direct_execution(self, message, tool_name, tool_args=None) -> None: ...
    def tool_execution_result(
        self, tool_name, success, result, tool_args=None
    ) -> None: ...
    def display_tool_content(self, tool_name, tool_args) -> None: ...
    def command_output(self, output) -> None: ...
    def command_input(self) -> str | None:
        return None

    def subagent_start(self, agent_name) -> None: ...
    def subagent_end(self, agent_name) -> None: ...

    # ── Harness-loop input ───────────────────────────────────────────
    async def choice(self, message, options) -> str | None:
        self.choice_calls += 1
        self.choice_options = list(options)
        return self.choice_key

    async def prompt(self, text: str) -> str:
        return self.prompt_text


def _write_settings(**overrides) -> KaderSettings:
    """Write a settings file in the (mocked) home directory."""
    settings = load_settings()
    for key, value in overrides.items():
        setattr(settings, key, value)
    save_settings(settings)
    return settings


class PlainHarness(BaseHarness):
    """Declares nothing: every value comes from settings.json."""

    name = "plain"
    valid_agent_ids: set[str] = set()

    def __init__(self, ui: RecordingUI | None = None) -> None:
        self.ui = ui or RecordingUI()
        self.workflow_calls: list[tuple[str, str]] = []
        super().__init__()

    def _create_workflow(self, model_name, session_id=None):
        self.workflow_calls.append((model_name, self._current_sub_model))
        return _StubWorkflow(session_id=session_id or "stub-session")


class PinnedHarness(BaseHarness):
    """Pins both agents in code."""

    name = "pinned"
    valid_agent_ids: set[str] = set()
    main_agent_provider = "google"
    main_agent_model = "gemini-2.5-pro"
    sub_agent_provider = "anthropic"
    sub_agent_model = "claude-4"

    def __init__(self, ui: RecordingUI | None = None) -> None:
        self.ui = ui or RecordingUI()
        super().__init__()

    def _create_workflow(self, model_name, session_id=None):
        return _StubWorkflow(session_id=session_id or "stub-session")


class PartiallyPinnedHarness(BaseHarness):
    """Pins only the planner model name."""

    name = "partially_pinned"
    valid_agent_ids: set[str] = set()
    main_agent_model = "custom-model"

    def __init__(self, ui: RecordingUI | None = None) -> None:
        self.ui = ui or RecordingUI()
        super().__init__()

    def _create_workflow(self, model_name, session_id=None):
        return _StubWorkflow(session_id=session_id or "stub-session")


class InstancePinnedHarness(BaseHarness):
    """Pins a model programmatically before super().__init__()."""

    name = "instance_pinned"
    valid_agent_ids: set[str] = set()

    def __init__(self, ui: RecordingUI | None = None) -> None:
        self.ui = ui or RecordingUI()
        # Programmatic override: set before the base class resolves
        self.main_agent_provider = "openai"
        self.main_agent_model = "gpt-4o"
        super().__init__()

    def _create_workflow(self, model_name, session_id=None):
        return _StubWorkflow(session_id=session_id or "stub-session")


class _StubWorkflow:
    """Minimal stand-in for PlannerExecutorWorkflow."""

    def __init__(self, session_id: str | None = None) -> None:
        self.session_id = session_id or "stub-session"


def _stub_provider_factory(monkeypatch) -> None:
    import kader.harness.base as base_mod

    monkeypatch.setattr(
        base_mod.LLMProviderFactory,
        "get_flat_model_list",
        lambda: ["ollama:glm-5:cloud", "mistral:mistral-sm"],
        raising=False,
    )
    monkeypatch.setattr(
        base_mod.LLMProviderFactory,
        "parse_model_name",
        lambda name: (name.split(":", 1) + [""])[:2],
        raising=False,
    )


# ── Resolution ────────────────────────────────────────────────────────


def test_models_come_from_settings_when_undeclared(monkeypatch) -> None:
    _write_settings(
        main_agent_provider="google",
        main_agent_model="gemini-flash",
        sub_agent_provider="mistral",
        sub_agent_model="mistral-sm",
    )

    harness = PlainHarness()

    assert harness.main_agent_provider == "google"
    assert harness.main_agent_model == "gemini-flash"
    assert harness.sub_agent_provider == "mistral"
    assert harness.sub_agent_model == "mistral-sm"
    assert harness._current_model == "google:gemini-flash"
    assert harness._current_sub_model == "mistral:mistral-sm"


def test_class_attributes_override_settings(monkeypatch) -> None:
    _write_settings(
        main_agent_provider="ollama",
        main_agent_model="glm-5:cloud",
        sub_agent_provider="ollama",
        sub_agent_model="glm-5:cloud",
    )

    harness = PinnedHarness()

    assert harness._current_model == "google:gemini-2.5-pro"
    assert harness._current_sub_model == "anthropic:claude-4"


def test_partial_override_keeps_settings_value(monkeypatch) -> None:
    _write_settings(main_agent_provider="google", main_agent_model="gemini-flash")

    harness = PartiallyPinnedHarness()

    # Model pinned in code, provider still from settings
    assert harness.main_agent_provider == "google"
    assert harness.main_agent_model == "custom-model"
    assert harness._current_model == "google:custom-model"


def test_instance_attribute_override(monkeypatch) -> None:
    _write_settings()

    harness = InstancePinnedHarness()

    assert harness._current_model == "openai:gpt-4o"


def test_refresh_keeps_pinned_values(monkeypatch) -> None:
    _write_settings(
        main_agent_provider="ollama",
        main_agent_model="glm-5:cloud",
        sub_agent_provider="ollama",
        sub_agent_model="glm-5:cloud",
    )
    harness = PinnedHarness()

    _write_settings(
        main_agent_provider="google",
        main_agent_model="gemini-flash",
        sub_agent_provider="mistral",
        sub_agent_model="mistral-sm",
    )
    harness._refresh_settings()

    assert harness._current_model == "google:gemini-2.5-pro"
    assert harness._current_sub_model == "anthropic:claude-4"


def test_workflow_receives_resolved_models(monkeypatch) -> None:
    _write_settings(main_agent_provider="ollama", main_agent_model="glm-5:cloud")
    harness = PinnedHarness()

    created: dict[str, str] = {}

    def recording_create_workflow(model_name, session_id=None):
        created["planner"] = model_name
        created["executor"] = harness._current_sub_model
        return _StubWorkflow()

    harness._create_workflow = recording_create_workflow  # type: ignore[method-assign]
    harness._workflow = harness._create_workflow(harness._current_model)

    assert created == {
        "planner": "google:gemini-2.5-pro",
        "executor": "anthropic:claude-4",
    }


def test_pinned_values_never_reach_settings_file(monkeypatch) -> None:
    _write_settings(main_agent_provider="ollama", main_agent_model="glm-5:cloud")
    harness = PinnedHarness()

    # Even a save (what /models does) writes only the file values
    save_settings(harness._settings)

    data = load_settings()
    assert data.main_agent_provider == "ollama"
    assert data.main_agent_model == "glm-5:cloud"
    assert data.main_agent_model != "gemini-2.5-pro"


# ── /models ───────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_models_command_offers_only_settings_driven_agents(
    monkeypatch,
) -> None:
    _write_settings()
    _stub_provider_factory(monkeypatch)

    ui = RecordingUI(choice_key="sub", prompt_text="2")
    harness = PartiallyPinnedHarness(ui)

    await harness._handle_models()

    assert ui.choice_options == [("sub", "Sub Agent — executor / worker")]
    assert harness._current_model == "ollama:custom-model"
    assert harness._current_sub_model == "mistral:mistral-sm"


@pytest.mark.asyncio
async def test_models_command_skipped_when_both_pinned(monkeypatch) -> None:
    _write_settings(main_agent_provider="ollama", main_agent_model="glm-5:cloud")
    _stub_provider_factory(monkeypatch)

    ui = RecordingUI(choice_key="main", prompt_text="2")
    harness = PinnedHarness(ui)

    await harness._handle_models()

    assert ui.choice_calls == 0
    assert any("pinned in code" in message for message in ui.system_messages)
    assert load_settings().main_agent_model == "glm-5:cloud"


@pytest.mark.asyncio
async def test_models_command_updates_settings_driven_agent(monkeypatch) -> None:
    _write_settings(
        main_agent_provider="ollama",
        main_agent_model="glm-5:cloud",
        sub_agent_provider="ollama",
        sub_agent_model="glm-5:cloud",
    )
    _stub_provider_factory(monkeypatch)

    ui = RecordingUI(choice_key="main", prompt_text="2")
    harness = PlainHarness(ui)

    await harness._handle_models()

    saved = load_settings()
    assert saved.main_agent_provider == "mistral"
    assert saved.main_agent_model == "mistral-sm"
    assert harness._current_model == "mistral:mistral-sm"
    assert harness._current_sub_model == "ollama:glm-5:cloud"


@pytest.mark.asyncio
async def test_models_command_leaves_pinned_agent_untouched(monkeypatch) -> None:
    _write_settings(
        main_agent_provider="ollama",
        main_agent_model="glm-5:cloud",
        sub_agent_provider="ollama",
        sub_agent_model="glm-5:cloud",
    )
    _stub_provider_factory(monkeypatch)

    ui = RecordingUI(choice_key="sub", prompt_text="2")
    harness = PartiallyPinnedHarness(ui)

    await harness._handle_models()

    saved = load_settings()
    # Settings-driven sub agent changed
    assert saved.sub_agent_provider == "mistral"
    assert saved.sub_agent_model == "mistral-sm"
    # Pinned planner untouched in code and on disk
    assert harness.main_agent_model == "custom-model"
    assert harness._current_model == "ollama:custom-model"
    assert saved.main_agent_model == "glm-5:cloud"

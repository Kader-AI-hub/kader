"""Tests for harness runtime-flag resolution (programmatic vs settings)."""

from kader.harness import BaseHarness
from kader.harness.settings import get_settings_path, load_settings, save_settings

# ── Test doubles ──────────────────────────────────────────────────────


class _FakeWorkflow:
    """Minimal stand-in for PlannerExecutorWorkflow."""

    session_id = "test-session"


class PlainHarness(BaseHarness):
    """Declares nothing: both flags come from settings.json."""

    name = "plain"
    valid_agent_ids: set[str] = set()


class OverrideHarness(BaseHarness):
    """Declares both flags in code: settings must not win."""

    name = "override"
    valid_agent_ids: set[str] = set()
    use_persistence = True
    interrupt_before_tool = True


class InstanceOverrideHarness(PlainHarness):
    """Sets a flag programmatically before super().__init__()."""

    def __init__(self) -> None:
        self.use_persistence = True
        super().__init__()


def _fake_create_workflow(self: BaseHarness, model: str, session_id=None):
    """Skip provider/workflow construction entirely."""
    return _FakeWorkflow()


def _write_settings(use_persistence: bool, interrupt_before_tool: bool) -> None:
    settings = load_settings()
    settings.use_persistence = use_persistence
    settings.interrupt_before_tool = interrupt_before_tool
    save_settings(settings)


# ── Resolution ────────────────────────────────────────────────────────


def test_settings_used_when_nothing_declared(monkeypatch) -> None:
    monkeypatch.setattr(BaseHarness, "_create_workflow", _fake_create_workflow)
    _write_settings(use_persistence=True, interrupt_before_tool=False)

    harness = PlainHarness()

    assert harness.use_persistence is True
    assert harness.interrupt_before_tool is False


def test_documented_settings_defaults_apply(monkeypatch) -> None:
    monkeypatch.setattr(BaseHarness, "_create_workflow", _fake_create_workflow)
    assert not get_settings_path().exists()  # fresh (mocked) home

    harness = PlainHarness()

    assert harness.use_persistence is False
    assert harness.interrupt_before_tool is True


def test_declared_class_attribute_wins(monkeypatch) -> None:
    monkeypatch.setattr(BaseHarness, "_create_workflow", _fake_create_workflow)
    _write_settings(use_persistence=False, interrupt_before_tool=False)

    harness = OverrideHarness()

    assert harness.use_persistence is True
    assert harness.interrupt_before_tool is True


def test_instance_attribute_wins(monkeypatch) -> None:
    monkeypatch.setattr(BaseHarness, "_create_workflow", _fake_create_workflow)
    _write_settings(use_persistence=False, interrupt_before_tool=False)

    harness = InstanceOverrideHarness()

    assert harness.use_persistence is True
    assert harness.interrupt_before_tool is False


def test_refresh_re_resolves_settings_values(monkeypatch) -> None:
    monkeypatch.setattr(BaseHarness, "_create_workflow", _fake_create_workflow)
    _write_settings(use_persistence=False, interrupt_before_tool=True)

    harness = PlainHarness()
    assert harness.use_persistence is False
    assert harness.interrupt_before_tool is True

    _write_settings(use_persistence=True, interrupt_before_tool=False)
    harness._refresh_settings()

    assert harness.use_persistence is True
    assert harness.interrupt_before_tool is False


def test_refresh_keeps_declared_values(monkeypatch) -> None:
    monkeypatch.setattr(BaseHarness, "_create_workflow", _fake_create_workflow)
    _write_settings(use_persistence=False, interrupt_before_tool=False)

    harness = OverrideHarness()
    harness._refresh_settings()

    assert harness.use_persistence is True
    assert harness.interrupt_before_tool is True


def test_workflow_receives_resolved_flags(monkeypatch) -> None:
    seen: dict[str, bool] = {}

    def recording_create_workflow(self, model: str, session_id=None):
        seen["use_persistence"] = self.use_persistence
        seen["interrupt_before_tool"] = self.interrupt_before_tool
        return _FakeWorkflow()

    monkeypatch.setattr(BaseHarness, "_create_workflow", recording_create_workflow)
    _write_settings(use_persistence=True, interrupt_before_tool=False)

    PlainHarness()

    assert seen == {"use_persistence": True, "interrupt_before_tool": False}

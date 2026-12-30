"""How a harness decides whether a custom tool's packages may be installed."""

from __future__ import annotations

import asyncio

import pytest

from kader.harness import PlainUI
from kader.harness.base import BaseHarness
from kader.harness.settings import KaderSettings

PACKAGES = ["pandas[excel]>=2", "--index-url https://example.test/simple"]


class _UI(PlainUI):
    """Answers from a script; ``menu`` or ``typed`` may be an exception."""

    def __init__(self, menu=None, typed="", someone_there=True) -> None:
        super().__init__()
        self.menu, self.typed, self.someone_there = menu, typed, someone_there
        self.questions = 0

    def can_ask(self) -> bool:
        return self.someone_there

    async def choice(self, message, options):
        self.questions += 1
        return self._reply(self.menu)

    async def prompt(self, text):
        return self._reply(self.typed)

    @staticmethod
    def _reply(value):
        if isinstance(value, type):
            raise value
        return value


def _harness(ui: _UI, auto: bool = False) -> BaseHarness:
    harness = BaseHarness.__new__(BaseHarness)
    harness.ui = ui
    harness._settings = KaderSettings(auto_install_tool_deps=auto)
    harness._declined_installs = set()
    return harness


@pytest.mark.parametrize(
    ("menu", "typed", "approved"),
    [
        ("yes", "", True),
        ("no", "yes", False),
        (None, "y", True),
        (None, " YES ", True),
        (None, "", False),
        (None, "sure", False),
        (KeyboardInterrupt, "", False),
        (None, EOFError, False),
    ],
)
def test_only_a_clear_yes_installs(menu, typed, approved):
    harness = _harness(_UI(menu, typed))

    assert harness._approve_tool_install("report", PACKAGES) is approved


def test_the_question_names_the_tool_and_every_package(capsys):
    _harness(_UI("no"))._approve_tool_install("report", PACKAGES)

    shown = capsys.readouterr().out
    assert "'report'" in shown
    for package in PACKAGES:
        assert f" {package}\n" in shown


def test_works_inside_a_running_loop():
    """Changing the model reloads the tools from async code."""

    async def reload() -> bool:
        return _harness(_UI("yes"))._approve_tool_install("report", PACKAGES)

    assert asyncio.run(reload()) is True


def test_a_refusal_is_remembered_for_the_session():
    ui = _UI("no")
    harness = _harness(ui)

    for _ in range(2):
        assert harness._approve_tool_install("report", PACKAGES) is False
    assert ui.questions == 1

    harness._approve_tool_install("report", ["other"])
    assert ui.questions == 2


def test_nobody_there_means_no_without_asking():
    ui = _UI("yes", someone_there=False)

    assert _harness(ui)._approve_tool_install("report", PACKAGES) is False
    assert ui.questions == 0


def test_the_setting_installs_without_asking():
    ui = _UI("no", someone_there=False)

    assert _harness(ui, auto=True)._approve_tool_install("report", PACKAGES) is True
    assert ui.questions == 0


@pytest.mark.parametrize("value", ["nonsense", None, []])
def test_a_bad_setting_does_not_turn_it_on(value):
    settings = KaderSettings.from_dict({"auto_install_tool_deps": value})

    assert settings.auto_install_tool_deps is False

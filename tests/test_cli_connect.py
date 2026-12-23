"""Tests for the ``kader connect`` subcommand (Tavily + provider flows)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from kader.cli.app import app
from kader.harness.commands.connect import SERVICES, connect_entries
from kader.providers import LLMProviderFactory

runner = CliRunner()

TAVILY_INDEX = len(LLMProviderFactory.PROVIDERS) + 1  # 1-based menu position


def _scripted_input(answers: list[str]):
    """Return an ``input`` replacement that yields ``answers`` in order."""

    def _input(prompt: str = "") -> str:
        if not answers:
            raise EOFError
        return answers.pop(0)

    return _input


@pytest.fixture
def env_file(tmp_path: Path):
    return tmp_path / ".env"


def _invoke(
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
    answers: list[str],
    env_file: Path,
):
    """Run ``kader connect ...`` with a scripted stdin and a stubbed save."""
    monkeypatch.setattr("builtins.input", _scripted_input(answers))
    with (
        patch("kader.cli.app.ENV_FILE_PATH", env_file),
        patch("kader.cli.app.save_env_var", return_value=True) as save,
    ):
        result = runner.invoke(app, ["connect", *args])
    return result, save


class TestConnectNonInteractive:
    def test_p_tavily_saves_the_web_search_key(
        self, monkeypatch, env_file: Path
    ) -> None:
        result, save = _invoke(
            monkeypatch, ["-p", "tavily"], ["tvly-test-key"], env_file
        )

        assert result.exit_code == 0, result.output
        save.assert_called_once_with(env_file, "TAVILY_API_KEY", "tvly-test-key")
        assert "Tavily connected successfully" in result.output
        assert "web_search / web_fetch now use Tavily" in result.output
        assert "kader model" not in result.output

    def test_p_provider_flow_is_unchanged(self, monkeypatch, env_file: Path) -> None:
        result, save = _invoke(monkeypatch, ["-p", "openai"], ["sk-test-key"], env_file)

        assert result.exit_code == 0, result.output
        save.assert_called_once_with(env_file, "OPENAI_API_KEY", "sk-test-key")
        assert "kader model" in result.output
        assert "Tavily" not in result.output

    def test_p_is_case_insensitive(self, monkeypatch, env_file: Path) -> None:
        result, save = _invoke(
            monkeypatch, ["-p", "TAVILY"], ["tvly-test-key"], env_file
        )

        assert result.exit_code == 0, result.output
        save.assert_called_once_with(env_file, "TAVILY_API_KEY", "tvly-test-key")

    def test_empty_key_is_not_saved(self, monkeypatch, env_file: Path) -> None:
        result, save = _invoke(monkeypatch, ["-p", "tavily"], [""], env_file)

        assert result.exit_code == 0, result.output
        save.assert_not_called()
        assert "No API key entered" in result.output


class TestConnectInteractiveMenu:
    def test_menu_lists_tavily_as_a_service(self, monkeypatch, env_file: Path) -> None:
        result, _ = _invoke(
            monkeypatch, [], [str(TAVILY_INDEX), "tvly-test-key"], env_file
        )

        assert result.exit_code == 0, result.output
        assert "Tavily — TAVILY_API_KEY (web search service)" in result.output
        assert "[{}] Tavily".format(TAVILY_INDEX) in result.output

    def test_selecting_tavily_saves_the_key(self, monkeypatch, env_file: Path) -> None:
        result, save = _invoke(
            monkeypatch, [], [str(TAVILY_INDEX), "tvly-test-key"], env_file
        )

        assert result.exit_code == 0, result.output
        save.assert_called_once_with(env_file, "TAVILY_API_KEY", "tvly-test-key")
        assert "web_search / web_fetch now use Tavily" in result.output

    def test_selecting_a_provider_keeps_the_models_hint(
        self, monkeypatch, env_file: Path
    ) -> None:
        openai_index = list(LLMProviderFactory.PROVIDERS).index("openai") + 1
        result, save = _invoke(
            monkeypatch, [], [str(openai_index), "sk-test-key"], env_file
        )

        assert result.exit_code == 0, result.output
        save.assert_called_once_with(env_file, "OPENAI_API_KEY", "sk-test-key")
        assert "kader model" in result.output

    def test_invalid_selection_exits_with_error(
        self, monkeypatch, env_file: Path
    ) -> None:
        result, save = _invoke(monkeypatch, [], ["999"], env_file)

        assert result.exit_code == 1
        save.assert_not_called()
        assert "Invalid selection" in result.output

    def test_cancelled_selection_exits_cleanly(
        self, monkeypatch, env_file: Path
    ) -> None:
        result, save = _invoke(monkeypatch, [], [], env_file)

        assert result.exit_code == 0
        save.assert_not_called()
        assert "Selection cancelled" in result.output


class TestConnectRegistry:
    def test_services_are_reachable_through_the_shared_list(self) -> None:
        names = [name for name, _, _ in connect_entries()]

        for name in SERVICES:
            assert name in names

    def test_tavily_stays_out_of_the_provider_factory(self) -> None:
        assert "tavily" not in LLMProviderFactory.PROVIDERS

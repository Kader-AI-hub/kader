"""Tests for the ``/connect`` command and the shared connect entry list."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from kader.config import save_env_var
from kader.harness.commands.connect import (
    SERVICES,
    ConnectCommand,
    connect_entries,
    resolve_env_key,
)
from kader.providers import LLMProviderFactory

TAVILY_INDEX = len(LLMProviderFactory.PROVIDERS) + 1  # 1-based menu position


class _FakeUI:
    """Minimal ``HarnessUI`` with scripted inputs and recorded output."""

    def __init__(self, choice_value: str | None = None, prompt_value: str = "") -> None:
        self.choice_value = choice_value
        self.prompt_value = prompt_value
        self.printed: list[str] = []
        self.system_messages: list[str] = []
        self.choice_calls: list[tuple[str, list[tuple[str, str]]]] = []
        self.prompt_calls: list[str] = []

    def print_raw(self, *args, **kwargs) -> None:
        self.printed.append(" ".join(str(arg) for arg in args))

    def print_system_message(self, message: str, style: str = "kader.info") -> None:
        self.system_messages.append(message)

    async def choice(self, message: str, options) -> str | None:
        self.choice_calls.append((message, list(options)))
        return self.choice_value

    async def prompt(self, text: str) -> str:
        self.prompt_calls.append(text)
        return self.prompt_value

    @property
    def output(self) -> str:
        return "\n".join(self.printed)


class _FakeApp:
    """Stand-in for a harness: ``BaseCommand`` only reads ``app.ui``."""

    def __init__(self, ui: _FakeUI) -> None:
        self.ui = ui


async def _execute(ui: _FakeUI, env_file: Path, *, result: bool = True) -> None:
    """Run ``ConnectCommand`` against a temp ``.env`` with a stubbed save."""
    with (
        patch("kader.harness.commands.connect.ENV_FILE_PATH", env_file),
        patch("kader.harness.commands.connect.save_env_var", return_value=result),
    ):
        await ConnectCommand(_FakeApp(ui)).execute()


# ── Shared entry list ─────────────────────────────────────────────────


class TestConnectEntries:
    def test_providers_come_first_then_services(self) -> None:
        names = [name for name, _, _ in connect_entries()]

        assert names[: len(LLMProviderFactory.PROVIDERS)] == list(
            LLMProviderFactory.PROVIDERS
        )
        assert names[len(LLMProviderFactory.PROVIDERS) :] == list(SERVICES)

    def test_tavily_entry_is_labelled_as_a_service(self) -> None:
        name, env_key, suffix = next(
            item for item in connect_entries() if item[0] == "tavily"
        )

        assert env_key == "TAVILY_API_KEY"
        assert "web search service" in suffix

    def test_tavily_is_not_a_model_provider(self) -> None:
        # It must not enter the factory: that would make "tavily:foo" a model.
        assert "tavily" not in LLMProviderFactory.PROVIDERS
        with pytest.raises(ValueError):
            LLMProviderFactory.get_provider_env_key("tavily")

    def test_resolve_env_key_handles_both_kinds(self) -> None:
        assert resolve_env_key("tavily") == "TAVILY_API_KEY"
        assert resolve_env_key("openai") == "OPENAI_API_KEY"
        assert resolve_env_key("GOOGLE") == "GEMINI_API_KEY"

    def test_resolve_env_key_rejects_unknown_names(self) -> None:
        with pytest.raises(ValueError):
            resolve_env_key("not-a-provider")


# ── /connect menu and saving ──────────────────────────────────────────


class TestConnectCommand:
    async def test_tavily_is_offered_and_saved(self, tmp_path: Path) -> None:
        ui = _FakeUI(choice_value="tavily", prompt_value="tvly-test-key")
        env_file = tmp_path / ".env"

        with patch(
            "kader.harness.commands.connect.save_env_var", return_value=True
        ) as save:
            with patch("kader.harness.commands.connect.ENV_FILE_PATH", env_file):
                await ConnectCommand(_FakeApp(ui)).execute()

        save.assert_called_once_with(env_file, "TAVILY_API_KEY", "tvly-test-key")
        assert ui.prompt_calls == ["  TAVILY_API_KEY> "]

    async def test_tavily_menu_label_is_distinguished(self, tmp_path: Path) -> None:
        ui = _FakeUI(choice_value="tavily", prompt_value="tvly-test-key")

        await _execute(ui, tmp_path / ".env")

        _, options = ui.choice_calls[0]
        assert ("tavily", "Tavily — TAVILY_API_KEY (web search service)") in options
        assert TAVILY_INDEX == len(options)

    async def test_tavily_success_mentions_web_tools_not_models(
        self, tmp_path: Path
    ) -> None:
        ui = _FakeUI(choice_value="tavily", prompt_value="tvly-test-key")

        await _execute(ui, tmp_path / ".env")

        assert "web_search / web_fetch now use Tavily" in ui.output
        assert "/models" not in ui.output
        assert "connected successfully" in ui.output

    async def test_provider_success_still_suggests_models(self, tmp_path: Path) -> None:
        ui = _FakeUI(choice_value="openai", prompt_value="sk-test-key")

        with patch(
            "kader.harness.commands.connect.save_env_var", return_value=True
        ) as save:
            with patch(
                "kader.harness.commands.connect.ENV_FILE_PATH", tmp_path / ".env"
            ):
                await ConnectCommand(_FakeApp(ui)).execute()

        save.assert_called_once_with(tmp_path / ".env", "OPENAI_API_KEY", "sk-test-key")
        assert "/models" in ui.output
        assert "Tavily" not in ui.output

    async def test_empty_input_cancels_without_saving(self, tmp_path: Path) -> None:
        ui = _FakeUI(choice_value="tavily", prompt_value="   ")

        with patch(
            "kader.harness.commands.connect.save_env_var", return_value=True
        ) as save:
            await ConnectCommand(_FakeApp(ui)).execute()

        save.assert_not_called()
        assert any("No API key entered" in msg for msg in ui.system_messages)

    async def test_cancelled_selection_does_not_prompt(self, tmp_path: Path) -> None:
        ui = _FakeUI(choice_value=None)

        with patch(
            "kader.harness.commands.connect.save_env_var", return_value=True
        ) as save:
            await ConnectCommand(_FakeApp(ui)).execute()

        save.assert_not_called()
        assert ui.prompt_calls == []
        assert any("cancelled" in msg for msg in ui.system_messages)

    async def test_save_failure_is_reported(self, tmp_path: Path) -> None:
        ui = _FakeUI(choice_value="tavily", prompt_value="tvly-test-key")

        await _execute(ui, tmp_path / ".env", result=False)

        assert any("Failed to save" in msg for msg in ui.system_messages)


# ── Persistence ───────────────────────────────────────────────────────


class TestEnvPersistence:
    def test_existing_tavily_line_is_updated_in_place(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        # Record the current value so the fixture restores it afterwards.
        monkeypatch.setenv("TAVILY_API_KEY", os.environ.get("TAVILY_API_KEY", ""))
        env_file = tmp_path / ".env"
        env_file.write_text(
            "# Kader Configuration\nTAVILY_API_KEY=''\nGEMINI_API_KEY=''\n",
            encoding="utf-8",
        )

        assert save_env_var(env_file, "TAVILY_API_KEY", "tvly-test-key")

        content = env_file.read_text(encoding="utf-8")
        assert content.count("TAVILY_API_KEY") == 1
        assert "TAVILY_API_KEY='tvly-test-key'" in content
        assert "GEMINI_API_KEY=''" in content
        assert os.environ["TAVILY_API_KEY"] == "tvly-test-key"

    def test_missing_tavily_line_is_appended_once(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setenv("TAVILY_API_KEY", os.environ.get("TAVILY_API_KEY", ""))
        env_file = tmp_path / ".env"
        env_file.write_text("GEMINI_API_KEY=''\n", encoding="utf-8")

        assert save_env_var(env_file, "TAVILY_API_KEY", "tvly-test-key")
        assert save_env_var(env_file, "TAVILY_API_KEY", "tvly-other-key")

        content = env_file.read_text(encoding="utf-8")
        assert content.count("TAVILY_API_KEY") == 1
        assert "TAVILY_API_KEY='tvly-other-key'" in content

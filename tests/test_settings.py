"""Tests for Kader CLI settings module."""

import json
from pathlib import Path

import pytest

from cli.settings.settings import (
    AgentModelSpec,
    KaderSettings,
    load_settings,
    migrate_settings,
    save_settings,
)

# ── KaderSettings dataclass ──────────────────────────────────────────


class TestKaderSettingsDefaults:
    """Test that default values are correct."""

    def test_default_values(self) -> None:
        settings = KaderSettings()
        assert settings.main_agent_provider == "ollama"
        assert settings.sub_agent_provider == "ollama"
        assert settings.main_agent_model == "glm-5:cloud"
        assert settings.sub_agent_model == "glm-5:cloud"
        assert settings.use_persistence is False
        assert settings.interrupt_before_tool is True


class TestKaderSettingsValidation:
    """Test provider validation logic."""

    def test_valid_provider(self) -> None:
        settings = KaderSettings(main_agent_provider="google")
        assert settings.main_agent_provider == "google"

    def test_invalid_main_provider_raises(self) -> None:
        with pytest.raises(ValueError, match="Invalid provider"):
            KaderSettings(main_agent_provider="nonexistent")

    def test_invalid_sub_provider_raises(self) -> None:
        with pytest.raises(ValueError, match="Invalid provider"):
            KaderSettings(sub_agent_provider="bad_provider")

    def test_all_known_providers_accepted(self) -> None:
        for provider in KaderSettings.VALID_PROVIDERS:
            settings = KaderSettings(
                main_agent_provider=provider, sub_agent_provider=provider
            )
            assert settings.main_agent_provider == provider


# ── to_dict / from_dict ──────────────────────────────────────────────


class TestKaderSettingsSerialisation:
    """Test JSON key mapping round-trip."""

    def test_to_dict_uses_nested_agent_blocks(self) -> None:
        settings = KaderSettings()
        d = settings.to_dict()
        assert d["main-agent"] == {"provider": "ollama", "model": "glm-5:cloud"}
        assert d["sub-agent"] == {"provider": "ollama", "model": "glm-5:cloud"}
        # The legacy flat keys are never written
        assert "main-agent-provider" not in d
        assert "sub-agent-model" not in d

    def test_to_dict_includes_thinking_effort_when_set(self) -> None:
        settings = KaderSettings(
            main_agent=AgentModelSpec(
                provider="google", model="gemini-4-neon", thinking_effort="high"
            )
        )
        d = settings.to_dict()
        assert d["main-agent"] == {
            "provider": "google",
            "model": "gemini-4-neon",
            "thinking-effort": "high",
        }

    def test_from_dict_with_hyphenated_keys(self) -> None:
        data = {
            "main-agent-provider": "google",
            "sub-agent-provider": "mistral",
            "main-agent-model": "gemini-flash",
            "sub-agent-model": "mistral-sm",
        }
        settings = KaderSettings.from_dict(data)
        assert settings.main_agent_provider == "google"
        assert settings.sub_agent_provider == "mistral"
        assert settings.main_agent_model == "gemini-flash"
        assert settings.sub_agent_model == "mistral-sm"

    def test_from_dict_missing_keys_use_defaults(self) -> None:
        settings = KaderSettings.from_dict({"main-agent-provider": "anthropic"})
        assert settings.main_agent_provider == "anthropic"
        assert settings.sub_agent_provider == "ollama"  # default

    def test_from_dict_ignores_unknown_keys(self) -> None:
        settings = KaderSettings.from_dict({"unknown-key": "value"})
        assert settings.main_agent_provider == "ollama"

    def test_from_dict_coerces_bool_strings(self) -> None:
        settings = KaderSettings.from_dict(
            {"use_persistence": "true", "interrupt_before_tool": "FALSE"}
        )
        assert settings.use_persistence is True
        assert settings.interrupt_before_tool is False

    def test_from_dict_coerces_bool_numbers(self) -> None:
        settings = KaderSettings.from_dict(
            {"use_persistence": 1, "interrupt_before_tool": 0}
        )
        assert settings.use_persistence is True
        assert settings.interrupt_before_tool is False

    def test_from_dict_invalid_bool_uses_default(self) -> None:
        settings = KaderSettings.from_dict(
            {"use_persistence": None, "interrupt_before_tool": []}
        )
        assert settings.use_persistence is False
        assert settings.interrupt_before_tool is True

    def test_from_dict_missing_runtime_flags_use_defaults(self) -> None:
        settings = KaderSettings.from_dict({"main-agent-provider": "google"})
        assert settings.use_persistence is False
        assert settings.interrupt_before_tool is True

    def test_runtime_flags_round_trip(self, tmp_path: Path) -> None:
        path = tmp_path / "settings.json"
        original = KaderSettings(use_persistence=True, interrupt_before_tool=False)
        save_settings(original, path)

        loaded = load_settings(path)
        assert loaded.use_persistence is True
        assert loaded.interrupt_before_tool is False

    def test_round_trip(self) -> None:
        original = KaderSettings(
            main_agent_provider="google",
            sub_agent_provider="anthropic",
            main_agent_model="gemini-pro",
            sub_agent_model="claude-3",
        )
        restored = KaderSettings.from_dict(original.to_dict())
        assert restored.main_agent_provider == original.main_agent_provider
        assert restored.sub_agent_provider == original.sub_agent_provider
        assert restored.main_agent_model == original.main_agent_model
        assert restored.sub_agent_model == original.sub_agent_model


# ── Model string helpers ─────────────────────────────────────────────


class TestModelStringHelpers:
    """Test get_main_model_string / get_sub_model_string."""

    def test_main_model_string(self) -> None:
        settings = KaderSettings(
            main_agent_provider="google", main_agent_model="gemini-flash"
        )
        assert settings.get_main_model_string() == "google:gemini-flash"

    def test_sub_model_string_default(self) -> None:
        settings = KaderSettings()
        assert settings.get_sub_model_string() == "ollama:glm-5:cloud"


# ── load_settings / save_settings ─────────────────────────────────────


class TestLoadSaveSettings:
    """Test file I/O round-trip."""

    def test_save_and_load(self, tmp_path: Path) -> None:
        path = tmp_path / "settings.json"
        original = KaderSettings(
            main_agent_provider="google",
            main_agent_model="gemini-pro",
        )
        save_settings(original, path)

        loaded = load_settings(path)
        assert loaded.main_agent_provider == "google"
        assert loaded.main_agent_model == "gemini-pro"

    def test_load_missing_file_returns_defaults(self, tmp_path: Path) -> None:
        path = tmp_path / "no_such_file.json"
        settings = load_settings(path)
        assert settings.main_agent_provider == "ollama"
        assert settings.main_agent_model == "glm-5:cloud"

    def test_load_corrupt_json_returns_defaults(self, tmp_path: Path) -> None:
        path = tmp_path / "settings.json"
        path.write_text("{invalid json!!", encoding="utf-8")
        settings = load_settings(path)
        assert settings.main_agent_provider == "ollama"

    def test_save_creates_parent_dirs(self, tmp_path: Path) -> None:
        path = tmp_path / "nested" / "deep" / "settings.json"
        save_settings(KaderSettings(), path)
        assert path.exists()
        data = json.loads(path.read_text(encoding="utf-8"))
        assert "main-agent" in data

    def test_saved_json_format(self, tmp_path: Path) -> None:
        path = tmp_path / "settings.json"
        save_settings(KaderSettings(), path)
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
        expected_keys = {
            "main-agent",
            "sub-agent",
            "auto-update",
            "callbacks",
            "tools",
            "subagents",
            "use_persistence",
            "interrupt_before_tool",
            "max_turns",
            "max_tool_calls",
            "auto_install_tool_deps",
        }
        assert set(data.keys()) == expected_keys
        assert data["max_turns"] == 10
        assert data["max_tool_calls"] == 50
        assert data["auto_install_tool_deps"] is False


# ── AgentModelSpec (the per-agent block) ─────────────────────────────


class TestAgentModelSpec:
    """Test the provider/model/thinking-effort block."""

    def test_defaults_are_empty(self) -> None:
        spec = AgentModelSpec()
        assert spec.provider is None
        assert spec.model is None
        assert spec.thinking_effort is None
        assert spec.model_string is None

    def test_model_string(self) -> None:
        spec = AgentModelSpec(provider="google", model="gemini-4-neon")
        assert spec.model_string == "google:gemini-4-neon"

    def test_invalid_provider_raises(self) -> None:
        with pytest.raises(ValueError, match="Invalid provider"):
            AgentModelSpec(provider="nonexistent")

    def test_invalid_effort_raises(self) -> None:
        with pytest.raises(ValueError, match="thinking_effort"):
            AgentModelSpec(thinking_effort="ultra")

    def test_every_documented_effort_is_accepted(self) -> None:
        from kader.providers.base import REASONING_EFFORT_LADDER

        for effort in REASONING_EFFORT_LADDER:
            assert AgentModelSpec(thinking_effort=effort).thinking_effort == effort

    def test_overlay_prefers_override_fields(self) -> None:
        base = AgentModelSpec(
            provider="ollama", model="glm-5:cloud", thinking_effort="low"
        )
        merged = base.overlay(AgentModelSpec(model="llama3.2"))

        assert merged.provider == "ollama"  # kept: override did not set it
        assert merged.model == "llama3.2"  # replaced
        assert merged.thinking_effort == "low"  # kept

    def test_overlay_with_none_returns_a_copy(self) -> None:
        base = AgentModelSpec(provider="ollama", model="glm-5:cloud")
        merged = base.overlay(None)

        assert merged == base
        assert merged is not base

    def test_json_round_trip(self) -> None:
        spec = AgentModelSpec(
            provider="google", model="gemini-4-neon", thinking_effort="medium"
        )
        restored = AgentModelSpec.from_json_dict(spec.to_json_dict())

        assert restored == spec
        # The effort key is hyphenated in JSON
        assert spec.to_json_dict()["thinking-effort"] == "medium"

    def test_json_dict_omits_unset_fields(self) -> None:
        assert AgentModelSpec(provider="ollama", model="m").to_json_dict() == {
            "provider": "ollama",
            "model": "m",
        }

    def test_from_json_dict_ignores_unknown_sub_keys(self) -> None:
        spec = AgentModelSpec.from_json_dict(
            {"provider": "ollama", "model": "m", "temperature": 0.5}
        )
        assert spec.provider == "ollama"

    def test_from_json_dict_rejects_non_mapping(self) -> None:
        with pytest.raises(ValueError, match="must be a mapping"):
            AgentModelSpec.from_json_dict(["ollama", "glm-5"])


# ── Agent blocks in KaderSettings ────────────────────────────────────


class TestAgentBlocksInSettings:
    """Test nested blocks plus the legacy flat accessors."""

    def test_from_dict_reads_nested_blocks(self) -> None:
        settings = KaderSettings.from_dict(
            {
                "main-agent": {
                    "provider": "google",
                    "model": "gemini-4-neon",
                    "thinking-effort": "medium",
                },
                "sub-agent": {"provider": "ollama", "model": "glm-5:cloud"},
            }
        )

        assert settings.main_agent.provider == "google"
        assert settings.main_agent.model == "gemini-4-neon"
        assert settings.main_agent.thinking_effort == "medium"
        assert settings.sub_agent.thinking_effort is None

    def test_from_dict_accepts_legacy_flat_keys(self) -> None:
        settings = KaderSettings.from_dict(
            {
                "main-agent-provider": "google",
                "main-agent-model": "gemini-pro",
                "sub-agent-provider": "anthropic",
            }
        )

        assert settings.main_agent.provider == "google"
        assert settings.main_agent.model == "gemini-pro"
        assert settings.sub_agent.provider == "anthropic"
        # Untouched parts keep their defaults
        assert settings.sub_agent.model == "glm-5:cloud"

    def test_nested_block_wins_over_flat_keys(self) -> None:
        settings = KaderSettings.from_dict(
            {
                "main-agent": {"provider": "google", "model": "gemini-4-neon"},
                "main-agent-provider": "ollama",
                "main-agent-model": "glm-5:cloud",
            }
        )

        assert settings.main_agent.provider == "google"
        assert settings.main_agent.model == "gemini-4-neon"

    def test_flat_accessors_read_the_block(self) -> None:
        settings = KaderSettings(
            main_agent=AgentModelSpec(
                provider="google", model="gemini-4-neon", thinking_effort="high"
            )
        )

        assert settings.main_agent_provider == "google"
        assert settings.main_agent_model == "gemini-4-neon"
        # Reading a flat accessor never loses the effort
        assert settings.main_agent.thinking_effort == "high"

    def test_flat_setters_write_into_the_block(self) -> None:
        settings = KaderSettings()
        settings.main_agent_provider = "google"
        settings.main_agent_model = "gemini-4-neon"
        settings.sub_agent_provider = "mistral"

        assert settings.main_agent.provider == "google"
        assert settings.main_agent.model == "gemini-4-neon"
        assert settings.sub_agent.provider == "mistral"
        assert settings.get_main_model_string() == "google:gemini-4-neon"

    def test_flat_setters_validate(self) -> None:
        settings = KaderSettings()
        with pytest.raises(ValueError, match="Invalid provider"):
            settings.main_agent_provider = "nonexistent"

    def test_constructor_accepts_block_and_flat_values(self) -> None:
        settings = KaderSettings(
            main_agent=AgentModelSpec(provider="google", model="gemini-4-neon"),
            sub_agent_model="llama3.2",
        )

        assert settings.main_agent.provider == "google"
        # Flat constructor values overlay the block they belong to
        assert settings.sub_agent.model == "llama3.2"
        assert settings.sub_agent.provider == "ollama"

    def test_invalid_block_value_raises(self) -> None:
        with pytest.raises(ValueError, match="thinking_effort"):
            KaderSettings(
                main_agent=AgentModelSpec(provider="google", thinking_effort="warp")
            )

    def test_effort_survives_a_round_trip(self, tmp_path: Path) -> None:
        path = tmp_path / "settings.json"
        original = KaderSettings(
            main_agent=AgentModelSpec(
                provider="google", model="gemini-4-neon", thinking_effort="medium"
            ),
            sub_agent=AgentModelSpec(
                provider="ollama", model="glm-5:cloud", thinking_effort="low"
            ),
        )
        save_settings(original, path)

        loaded = load_settings(path)

        assert loaded.main_agent.thinking_effort == "medium"
        assert loaded.sub_agent.thinking_effort == "low"
        assert loaded.get_main_model_string() == "google:gemini-4-neon"


# ── Migration of the legacy flat keys ────────────────────────────────


class TestMigrateAgentBlocks:
    """Test settings.json migration from flat keys to agent blocks."""

    @staticmethod
    def _write(path: Path, data: dict) -> None:
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def test_migrates_flat_keys_into_blocks(self, tmp_path: Path) -> None:
        path = tmp_path / "settings.json"
        self._write(
            path,
            {
                "main-agent-provider": "google",
                "main-agent-model": "gemini-pro",
                "sub-agent-provider": "anthropic",
                "sub-agent-model": "claude-3",
            },
        )

        settings = migrate_settings(path)
        data = json.loads(path.read_text(encoding="utf-8"))

        # The block carries the user's values over
        assert data["main-agent"] == {"provider": "google", "model": "gemini-pro"}
        assert data["sub-agent"] == {"provider": "anthropic", "model": "claude-3"}
        # The flat keys are gone
        assert "main-agent-provider" not in data
        assert "sub-agent-provider" not in data
        assert "main-agent-model" not in data
        assert "sub-agent-model" not in data
        # And the migrated settings object agrees
        assert settings.main_agent.provider == "google"
        assert settings.main_agent.model == "gemini-pro"
        assert settings.sub_agent.provider == "anthropic"

    def test_migration_is_idempotent(self, tmp_path: Path) -> None:
        path = tmp_path / "settings.json"
        self._write(path, {"main-agent-provider": "google"})

        first = json.loads(migrate_settings(path) and path.read_text(encoding="utf-8"))
        second = json.loads(migrate_settings(path) and path.read_text(encoding="utf-8"))

        assert first == second

    def test_migration_keeps_existing_blocks(self, tmp_path: Path) -> None:
        path = tmp_path / "settings.json"
        self._write(
            path,
            {
                "main-agent": {
                    "provider": "google",
                    "model": "gemini-4-neon",
                    "thinking-effort": "high",
                },
                "main-agent-provider": "ollama",
            },
        )

        migrate_settings(path)
        data = json.loads(path.read_text(encoding="utf-8"))

        # Nested wins, the stray flat key is dropped
        assert data["main-agent"]["provider"] == "google"
        assert data["main-agent"]["thinking-effort"] == "high"
        assert "main-agent-provider" not in data

    def test_load_settings_reads_legacy_file_as_is(self, tmp_path: Path) -> None:
        """Reading a legacy file works without migrating it first."""
        path = tmp_path / "settings.json"
        self._write(
            path,
            {"main-agent-provider": "google", "main-agent-model": "gemini-pro"},
        )

        settings = load_settings(path)

        assert settings.main_agent.provider == "google"
        assert settings.main_agent.model == "gemini-pro"
        # Nothing was written back
        assert "main-agent-provider" in json.loads(path.read_text(encoding="utf-8"))

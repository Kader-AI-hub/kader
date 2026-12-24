"""Tests for ``kader.config`` and the owner-only permissions of ~/.kader."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from kader.config import (
    ENV_FILE_MODE,
    KADER_DIR_MODE,
    ensure_env_file,
    ensure_kader_directory,
    initialize_kader_config,
    save_env_var,
    tighten_permissions,
)

needs_posix = pytest.mark.skipif(
    sys.platform.startswith("win"),
    reason="POSIX permission bits are not meaningful on Windows",
)


def _mode(path: Path) -> int:
    """Return the permission bits of ``path``."""
    return path.stat().st_mode & 0o777


# ── tighten_permissions ───────────────────────────────────────────────


class TestTightenPermissions:
    @needs_posix
    def test_tightens_loose_file(self, tmp_path: Path) -> None:
        target = tmp_path / ".env"
        target.write_text("KEY='v'\n", encoding="utf-8")
        target.chmod(0o644)

        assert tighten_permissions(target, ENV_FILE_MODE) is True
        assert _mode(target) == 0o600

    @needs_posix
    @pytest.mark.parametrize("legacy_mode", [0o644, 0o744, 0o664])
    def test_tightens_legacy_modes(self, tmp_path: Path, legacy_mode: int) -> None:
        """Modes older Kader versions produced are all fixed."""
        target = tmp_path / ".env"
        target.write_text("KEY='v'\n", encoding="utf-8")
        target.chmod(legacy_mode)

        assert tighten_permissions(target, ENV_FILE_MODE) is True
        assert _mode(target) == 0o600

    @needs_posix
    def test_never_loosens_an_already_restrictive_file(self, tmp_path: Path) -> None:
        target = tmp_path / ".env"
        target.write_text("KEY='v'\n", encoding="utf-8")
        original = 0o500  # owner read+exec only, no group/other bits
        target.chmod(original)

        assert tighten_permissions(target, ENV_FILE_MODE) is True
        applied = _mode(target)
        # Tightening may only ever remove bits, never grant new ones.
        assert applied & ~original == 0
        assert applied & ~ENV_FILE_MODE == 0

    @needs_posix
    def test_missing_path_returns_false(self, tmp_path: Path) -> None:
        assert tighten_permissions(tmp_path / "nope", ENV_FILE_MODE) is False

    @needs_posix
    def test_chmod_failure_returns_false_without_raising(self, tmp_path: Path) -> None:
        target = tmp_path / ".env"
        target.write_text("KEY='v'\n", encoding="utf-8")
        target.chmod(0o644)

        with patch("os.chmod", side_effect=PermissionError("not owner")):
            assert tighten_permissions(target, ENV_FILE_MODE) is False

        # Untouched, but nothing blew up
        assert _mode(target) == 0o644


# ── ensure_env_file ───────────────────────────────────────────────────


class TestEnsureEnvFile:
    @needs_posix
    def test_creates_env_file_owner_only(self, tmp_path: Path) -> None:
        env_file = ensure_env_file(tmp_path)

        assert env_file == tmp_path / ".env"
        assert _mode(env_file) == 0o600
        assert "OLLAMA_API_KEY" in env_file.read_text(encoding="utf-8")

    @needs_posix
    @pytest.mark.parametrize("legacy_mode", [0o644, 0o744])
    def test_tightens_existing_env_file(self, tmp_path: Path, legacy_mode: int) -> None:
        """Existing installs (issue #161) are fixed without losing content."""
        env_file = tmp_path / ".env"
        env_file.write_text("OPENAI_API_KEY='sk-secret'\n", encoding="utf-8")
        env_file.chmod(legacy_mode)

        assert ensure_env_file(tmp_path) == env_file
        assert _mode(env_file) == 0o600
        assert env_file.read_text(encoding="utf-8") == ("OPENAI_API_KEY='sk-secret'\n")

    @needs_posix
    def test_existing_content_is_never_rewritten(self, tmp_path: Path) -> None:
        env_file = tmp_path / ".env"
        original = "# custom config\nCUSTOM_KEY='value'\n"
        env_file.write_text(original, encoding="utf-8")
        env_file.chmod(0o644)

        ensure_env_file(tmp_path)

        assert env_file.read_text(encoding="utf-8") == original

    @needs_posix
    def test_is_idempotent(self, tmp_path: Path) -> None:
        ensure_env_file(tmp_path)
        first = ensure_env_file(tmp_path).read_text(encoding="utf-8")

        second = ensure_env_file(tmp_path).read_text(encoding="utf-8")

        assert second == first
        assert _mode(tmp_path / ".env") == 0o600

    @needs_posix
    def test_chmod_failure_does_not_abort(self, tmp_path: Path) -> None:
        """A legacy file we cannot tighten must not break startup."""
        env_file = tmp_path / ".env"
        env_file.write_text("OPENAI_API_KEY='sk-legacy'\n", encoding="utf-8")
        env_file.chmod(0o644)

        with patch("os.chmod", side_effect=PermissionError("not owner")):
            result = ensure_env_file(tmp_path)

        assert result == env_file
        assert env_file.read_text(encoding="utf-8") == ("OPENAI_API_KEY='sk-legacy'\n")


# ── ensure_kader_directory ────────────────────────────────────────────


class TestEnsureKaderDirectory:
    @needs_posix
    def test_creates_directory_owner_only(self) -> None:
        kader_dir = ensure_kader_directory()

        assert kader_dir == Path.home() / ".kader"
        assert _mode(kader_dir) == KADER_DIR_MODE

    @needs_posix
    def test_tightens_existing_loose_directory(self) -> None:
        kader_dir = Path.home() / ".kader"
        kader_dir.mkdir(parents=True, exist_ok=True)
        kader_dir.chmod(0o755)

        assert ensure_kader_directory() == kader_dir
        assert _mode(kader_dir) == KADER_DIR_MODE

    @needs_posix
    def test_never_loosens_a_user_tightened_directory(self) -> None:
        kader_dir = Path.home() / ".kader"
        kader_dir.mkdir(parents=True, exist_ok=True)
        kader_dir.chmod(0o500)

        ensure_kader_directory()

        assert _mode(kader_dir) == 0o500


# ── save_env_var ──────────────────────────────────────────────────────


class TestSaveEnvVarPermissions:
    @needs_posix
    def test_creates_env_file_owner_only(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        env_file = tmp_path / ".env"

        assert save_env_var(env_file, "OPENAI_API_KEY", "sk-test") is True
        assert _mode(env_file) == 0o600
        assert env_file.read_text(encoding="utf-8") == "OPENAI_API_KEY='sk-test'\n"
        assert os.environ.get("OPENAI_API_KEY") == "sk-test"

    @needs_posix
    @pytest.mark.parametrize("legacy_mode", [0o644, 0o744])
    def test_tightens_existing_file_before_writing_key(
        self, tmp_path: Path, legacy_mode: int, monkeypatch
    ) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        env_file = tmp_path / ".env"
        env_file.write_text("# keep me\nTAVILY_API_KEY='tvly-old'\n", encoding="utf-8")
        env_file.chmod(legacy_mode)

        assert save_env_var(env_file, "OPENAI_API_KEY", "sk-test") is True
        assert _mode(env_file) == 0o600

        content = env_file.read_text(encoding="utf-8")
        assert "# keep me" in content
        assert "TAVILY_API_KEY='tvly-old'" in content
        assert content.count("OPENAI_API_KEY") == 1

    @needs_posix
    def test_repeated_save_keeps_owner_only_mode(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        env_file = tmp_path / ".env"

        save_env_var(env_file, "OPENAI_API_KEY", "sk-one")
        env_file.chmod(0o644)  # simulate someone else loosening it
        save_env_var(env_file, "OPENAI_API_KEY", "sk-two")

        assert _mode(env_file) == 0o600
        content = env_file.read_text(encoding="utf-8")
        assert content.count("OPENAI_API_KEY") == 1
        assert "OPENAI_API_KEY='sk-two'" in content

    def test_unwritable_path_returns_false(self, tmp_path: Path) -> None:
        missing = tmp_path / "does-not-exist" / ".env"

        assert save_env_var(missing, "OPENAI_API_KEY", "sk-test") is False


# ── initialize_kader_config (the startup path from issue #161) ───────


class TestInitializeKaderConfig:
    @needs_posix
    def test_startup_creates_owner_only_config(self, monkeypatch) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        kader_dir, success = initialize_kader_config()

        assert success is True
        assert _mode(kader_dir) == KADER_DIR_MODE
        assert _mode(kader_dir / ".env") == ENV_FILE_MODE
        assert (kader_dir / "settings.json").exists()

    @needs_posix
    def test_startup_tightens_a_legacy_env_file(self, monkeypatch) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        kader_dir = Path.home() / ".kader"
        kader_dir.mkdir(parents=True, exist_ok=True)
        legacy = kader_dir / ".env"
        legacy.write_text("OPENAI_API_KEY='sk-legacy'\n", encoding="utf-8")
        legacy.chmod(0o644)

        _, success = initialize_kader_config()

        assert success is True
        assert _mode(legacy) == ENV_FILE_MODE
        assert legacy.read_text(encoding="utf-8") == "OPENAI_API_KEY='sk-legacy'\n"

    @needs_posix
    def test_chmod_failure_still_initializes(self) -> None:
        """A chmod that raises must not break KADER_DIR / ENV_FILE_PATH."""
        kader_dir = Path.home() / ".kader"
        kader_dir.mkdir(parents=True, exist_ok=True)
        legacy = kader_dir / ".env"
        legacy.write_text("OPENAI_API_KEY='sk-legacy'\n", encoding="utf-8")
        legacy.chmod(0o644)

        with patch("os.chmod", side_effect=PermissionError("not owner")):
            _, success = initialize_kader_config()

        assert success is True
        assert legacy.exists()

    @needs_posix
    def test_existing_restrictive_permissions_are_kept(self, monkeypatch) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        kader_dir = Path.home() / ".kader"
        kader_dir.mkdir(parents=True, exist_ok=True)
        kader_dir.chmod(0o700)
        env_file = kader_dir / ".env"
        env_file.write_text("OPENAI_API_KEY='sk-existing'\n", encoding="utf-8")
        env_file.chmod(0o600)

        initialize_kader_config()

        assert _mode(kader_dir) == 0o700
        assert _mode(env_file) == 0o600

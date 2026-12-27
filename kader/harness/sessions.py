"""Sessions metadata management for Kader harnesses.

Provides functionality to build and maintain a sessions metadata lock file
that tracks all harness sessions with their titles and metadata.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Iterable

from loguru import logger

#: Agent ids considered valid by the Kader CLI harness (kept for compatibility).
DEFAULT_VALID_AGENT_IDS: frozenset[str] = frozenset({"kader_cli", "kader_cli_planner"})


class SessionsMetadataManager:
    """Manages the sessions metadata lock file.

    The lock file is stored at ``~/.kader/memory/sessions.json.lock`` and
    contains metadata for all valid harness sessions.

    A session is considered valid if:

    - It has a ``conversation.json`` file
    - Its ``agent_id`` is one of ``valid_agent_ids``

    Attributes:
        memory_dir: Path to the memory directory.
        sessions_dir: Path to the sessions directory.
        lock_file: Path to the metadata lock file.
        valid_agent_ids: Agent ids accepted when scanning sessions.
    """

    def __init__(
        self,
        memory_dir: Path | None = None,
        valid_agent_ids: Iterable[str] | None = None,
    ) -> None:
        """Initialize the sessions metadata manager.

        Args:
            memory_dir: Path to the memory directory. Defaults to
                ``~/.kader/memory``.
            valid_agent_ids: Agent ids treated as valid. Defaults to
                :data:`DEFAULT_VALID_AGENT_IDS` (the Kader CLI harness ids).
        """
        self.memory_dir = memory_dir or Path.home() / ".kader" / "memory"
        self.sessions_dir = self.memory_dir / "sessions"
        self.lock_file = self.memory_dir / "sessions.json.lock"
        self.valid_agent_ids = set(
            valid_agent_ids if valid_agent_ids is not None else DEFAULT_VALID_AGENT_IDS
        )

    def build_metadata(self) -> dict[str, dict[str, Any]]:
        """Build sessions metadata from all session directories.

        Returns:
            Dictionary mapping session_id to session metadata
        """
        metadata: dict[str, dict[str, Any]] = {}

        if not self.sessions_dir.exists():
            return metadata

        for session_dir in self.sessions_dir.iterdir():
            if not session_dir.is_dir():
                continue

            session_file = session_dir / "session.json"
            conversation_file = session_dir / "conversation.json"

            if not session_file.exists() or not conversation_file.exists():
                continue

            try:
                session_data = json.loads(session_file.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue

            agent_id = session_data.get("agent_id", "")
            if agent_id not in self.valid_agent_ids:
                continue

            session_id = session_data.get("session_id", session_dir.name)

            metadata[session_id] = {
                "session-title": session_data.get("title", ""),
                "creation-date": session_data.get("created_at", ""),
                "update-date": session_data.get("updated_at", ""),
                "session-directory": str(session_dir),
            }

        return metadata

    def save_metadata(self, metadata: dict[str, dict[str, Any]]) -> None:
        """Save metadata to the lock file.

        Args:
            metadata: Dictionary mapping session_id to session metadata
        """
        try:
            self.memory_dir.mkdir(parents=True, exist_ok=True)
            self.lock_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        except OSError as e:
            logger.error(f"Failed to save sessions metadata: {e}")

    def update(self) -> None:
        """Build and save sessions metadata."""
        metadata = self.build_metadata()
        self.save_metadata(metadata)

    def read_metadata(self) -> dict[str, dict[str, Any]]:
        """Read the lock file, returning an empty dict when unavailable."""
        if not self.lock_file.exists():
            return {}

        try:
            data = json.loads(self.lock_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}

        return data if isinstance(data, dict) else {}

    def get_session_title(self, session_id: str) -> str | None:
        """Get the title of a specific session.

        Args:
            session_id: The session identifier

        Returns:
            The session title or None if not found
        """
        return self.read_metadata().get(session_id, {}).get("session-title")


async def aupdate_sessions_metadata(
    memory_dir: Path | None = None,
    valid_agent_ids: Iterable[str] | None = None,
) -> None:
    """Asynchronously update the sessions metadata lock file.

    Args:
        memory_dir: Path to the memory directory. Defaults to ``~/.kader/memory``
        valid_agent_ids: Agent ids treated as valid. Defaults to the Kader CLI
            harness ids.
    """
    manager = SessionsMetadataManager(memory_dir, valid_agent_ids)
    await asyncio.to_thread(manager.update)


__all__ = [
    "DEFAULT_VALID_AGENT_IDS",
    "SessionsMetadataManager",
    "aupdate_sessions_metadata",
]

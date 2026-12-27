"""Session titles in any language, whatever encoding the system prefers."""

from __future__ import annotations

from pathlib import Path

import pytest

from kader.harness.sessions import SessionsMetadataManager
from kader.memory import FileSessionManager, MemoryConfig, save_json


@pytest.fixture
def windows_encoding(monkeypatch):
    """Read and write text as Windows does when no encoding is given."""
    read, write = Path.read_text, Path.write_text
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda self, encoding=None, errors=None: read(
            self, encoding=encoding or "cp1252", errors=errors
        ),
    )
    monkeypatch.setattr(
        Path,
        "write_text",
        lambda self, data, encoding=None, **kwargs: write(
            self, data, encoding=encoding or "cp1252", **kwargs
        ),
    )


@pytest.mark.parametrize("title", ["Sales report", "Résumé", "تقرير", "ملف الصيانة"])
def test_titles_are_listed_as_they_were_saved(windows_encoding, tmp_path, title):
    """The list of sessions shows the title and does not fail on it."""
    sessions = FileSessionManager(MemoryConfig(memory_dir=tmp_path))
    session = sessions.create_session("kader_cli")
    sessions.save_conversation(
        session.session_id, [{"role": "user", "content": "hello"}]
    )
    session.title = title
    save_json(sessions._session_file(session.session_id), session.to_dict())

    manager = SessionsMetadataManager(tmp_path)
    manager.update()

    [listed] = manager.read_metadata().values()
    assert listed["session-title"] == title

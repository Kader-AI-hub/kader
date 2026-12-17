"""
Tests for the append-only JSON Lines conversation storage.

Covers the JSONL reader/writer itself, the lazy migration of legacy
``{"messages": [...]}`` files, and the session-manager integration.
"""

import json
from pathlib import Path

import pytest

from kader.memory.jsonl import (
    aload_conversation_messages,
    load_conversation_messages,
    save_conversation_messages,
)
from kader.memory.session import AsyncFileSessionManager, FileSessionManager
from kader.memory.types import MemoryConfig
from kader.utils.checkpointer import Checkpointer

MESSAGES = [
    {"role": "user", "content": "hello"},
    {"role": "assistant", "content": "hi"},
    {"role": "user", "content": "bye"},
]


def _write_legacy(path: Path, messages: list[dict]) -> None:
    """Write a legacy pretty-printed conversation file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"messages": messages}, indent=2), encoding="utf-8")


# --- JSONL reader/writer ----------------------------------------------------


def test_saves_append_one_line_per_message(tmp_path: Path) -> None:
    path = tmp_path / "conversation.json"

    save_conversation_messages(path, MESSAGES[:1])
    first_inode = path.stat().st_ino
    save_conversation_messages(path, MESSAGES[:2])
    save_conversation_messages(path, MESSAGES)

    # Same inode: later saves appended instead of rewriting via tmp + replace.
    assert path.stat().st_ino == first_inode

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == '{"v": 2}'
    assert len(lines) == 1 + len(MESSAGES)
    assert load_conversation_messages(path) == MESSAGES


def test_resaving_identical_history_does_not_touch_file(tmp_path: Path) -> None:
    path = tmp_path / "conversation.json"
    save_conversation_messages(path, MESSAGES)

    before = path.stat()
    save_conversation_messages(path, MESSAGES)
    after = path.stat()

    assert before.st_ino == after.st_ino
    assert before.st_mtime_ns == after.st_mtime_ns


def test_missing_file_returns_empty(tmp_path: Path) -> None:
    assert load_conversation_messages(tmp_path / "missing.json") == []


def test_bytes_content_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "conversation.json"
    messages = [{"role": "tool", "content": b"\x00\x01binary"}]

    save_conversation_messages(path, messages)

    assert load_conversation_messages(path) == messages


# --- Legacy migration -------------------------------------------------------


def test_legacy_file_migrates_in_place(tmp_path: Path) -> None:
    path = tmp_path / "conversation.json"
    _write_legacy(path, MESSAGES)
    legacy_inode = path.stat().st_ino

    assert load_conversation_messages(path) == MESSAGES

    raw = path.read_text(encoding="utf-8")
    assert raw.startswith('{"v": 2}\n')
    assert len(raw.splitlines()) == 1 + len(MESSAGES)
    # Atomic migration: new inode, no temporary file left behind.
    assert path.stat().st_ino != legacy_inode
    assert not (tmp_path / "conversation.json.tmp").exists()

    # Reads after migration and appends after migration both work.
    assert load_conversation_messages(path) == MESSAGES
    save_conversation_messages(path, MESSAGES + [{"role": "user", "content": "more"}])
    assert load_conversation_messages(path) == MESSAGES + [
        {"role": "user", "content": "more"}
    ]


def test_legacy_file_is_migrated_by_async_load(tmp_path: Path) -> None:
    path = tmp_path / "conversation.json"
    _write_legacy(path, MESSAGES)

    import asyncio

    loaded = asyncio.run(aload_conversation_messages(path))

    assert loaded == MESSAGES
    assert path.read_text(encoding="utf-8").startswith('{"v": 2}\n')


# --- Crash recovery ---------------------------------------------------------


def test_torn_last_line_is_dropped_and_healed(tmp_path: Path) -> None:
    path = tmp_path / "conversation.json"
    save_conversation_messages(path, MESSAGES)

    # Simulate a crash mid-append: a partial line at the end of the file.
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"role": "assistant", "content": "torn')

    assert load_conversation_messages(path) == MESSAGES
    assert "torn" not in path.read_text(encoding="utf-8")

    # The next append still lands on a clean line boundary.
    extended = MESSAGES + [{"role": "user", "content": "after the crash"}]
    save_conversation_messages(path, extended)
    assert load_conversation_messages(path) == extended


def test_corrupt_middle_line_is_dropped_with_a_warning(tmp_path: Path) -> None:
    path = tmp_path / "conversation.json"
    save_conversation_messages(path, MESSAGES)

    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    lines.insert(2, '{"role": "user", "content": "damag')
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    loaded = load_conversation_messages(path)

    # Only the damaged line is dropped, every other message survives.
    assert loaded == MESSAGES
    # The damaged line is healed away so later appends stay aligned.
    assert "damag" not in path.read_text(encoding="utf-8")


# --- Divergence -------------------------------------------------------------


def test_trimmed_history_falls_back_to_full_rewrite(tmp_path: Path) -> None:
    path = tmp_path / "conversation.json"
    save_conversation_messages(path, MESSAGES)

    # Memory was trimmed (sliding window / summarisation): no longer a prefix.
    trimmed = MESSAGES[:2]
    save_conversation_messages(path, trimmed)
    assert load_conversation_messages(path) == trimmed

    # Appending resumes normally after the rewrite.
    extended = trimmed + [{"role": "assistant", "content": "more"}]
    save_conversation_messages(path, extended)
    assert load_conversation_messages(path) == extended


def test_external_modification_falls_back_to_full_rewrite(tmp_path: Path) -> None:
    path = tmp_path / "conversation.json"
    save_conversation_messages(path, MESSAGES)

    # Another writer touched the file; our in-memory state is stale.
    _write_legacy(path, MESSAGES[:1])
    save_conversation_messages(path, MESSAGES)

    assert load_conversation_messages(path) == MESSAGES


# --- Session manager integration --------------------------------------------


def test_file_session_manager_roundtrip_is_append_only(tmp_path: Path) -> None:
    manager = FileSessionManager(config=MemoryConfig(memory_dir=tmp_path))
    session = manager.create_session("agent-x")

    manager.save_conversation(session.session_id, MESSAGES)
    conversation_file = manager._conversation_file(session.session_id)
    first_inode = conversation_file.stat().st_ino

    assert manager.load_conversation(session.session_id) == MESSAGES

    extended = MESSAGES + [{"role": "assistant", "content": "more"}]
    manager.save_conversation(session.session_id, extended)

    assert conversation_file.stat().st_ino == first_inode
    assert manager.load_conversation(session.session_id) == extended


@pytest.mark.asyncio
async def test_async_session_manager_roundtrip(tmp_path: Path) -> None:
    manager = AsyncFileSessionManager(config=MemoryConfig(memory_dir=tmp_path))
    session = await manager.async_create_session("agent-x")

    await manager.async_save_conversation(session.session_id, MESSAGES)
    assert await manager.async_load_conversation(session.session_id) == MESSAGES

    extended = MESSAGES + [{"role": "assistant", "content": "more"}]
    await manager.async_save_conversation(session.session_id, extended)
    assert await manager.async_load_conversation(session.session_id) == extended


# --- Checkpointer integration ------------------------------------------------


def test_checkpointer_reads_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "conversation.json"
    save_conversation_messages(path, MESSAGES)

    checkpointer = Checkpointer(provider=None)

    assert checkpointer._extract_messages(checkpointer._load_memory(path)) == MESSAGES


def test_checkpointer_reads_legacy_and_migrates(tmp_path: Path) -> None:
    path = tmp_path / "conversation.json"
    _write_legacy(path, MESSAGES)

    checkpointer = Checkpointer(provider=None)
    extracted = checkpointer._extract_messages(checkpointer._load_memory(path))

    assert extracted == MESSAGES
    assert path.read_text(encoding="utf-8").startswith('{"v": 2}\n')

"""
Append-only JSON Lines storage for conversation histories.

``conversation.json`` files are stored as JSON Lines - one message object per
line - instead of a single pretty-printed JSON document, so persisting a turn
costs one small append instead of a full rewrite of the whole history.

Format::

    {"v": 2}
    {"role": "user", "content": "..."}
    {"role": "assistant", "content": "...", "tool_calls": [...]}

- The first line is a version header, written when a file is created or when a
  legacy file is migrated.
- Legacy files (``{"messages": [...]}``) are detected by sniffing the first
  bytes on read and migrated in place through a temporary file and
  ``os.replace()``.
- A torn final line (a crash mid-write) is dropped with a warning instead of
  failing session resume, and the file is healed on the next load.
- Writes append when the in-memory history still extends what is on disk and
  fall back to an atomic full rewrite when it does not (trimmed, compressed or
  summarised memory, or an external modification).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger

from .types import decode_bytes_values, encode_bytes_values

JSONL_VERSION = 2

# First line of every JSONL conversation file.
_HEADER = json.dumps({"v": JSONL_VERSION}, ensure_ascii=False)

# Legacy files start with {"messages": ...} or {"conversation": ...}.
_LEGACY_SNIFF = re.compile(rb'^\{\s*"(?:messages|conversation)"')
_SNIFF_BYTES = 64


@dataclass
class _AppendState:
    """Bookkeeping for the last successful write to a conversation file."""

    size: int
    line_count: int
    last_message: str


# Per-file write state so saves can append instead of rewriting.
# Keyed by path, guarded by _LOCK (sync saves may run in worker threads).
_APPEND_STATES: dict[str, _AppendState] = {}
_LOCK = threading.Lock()


def _encode(message: Any) -> str:
    """Serialize a single message dict to one compact JSON line."""
    return json.dumps(
        encode_bytes_values(message), ensure_ascii=False, separators=(",", ":")
    )


def _record_state(path: Path, size: int, messages: list[dict[str, Any]]) -> None:
    """Remember what is currently on disk for ``path``."""
    _APPEND_STATES[str(path)] = _AppendState(
        size=size,
        line_count=len(messages),
        last_message=_encode(messages[-1]) if messages else "",
    )


def _file_unchanged(path: Path, state: _AppendState) -> bool:
    """Check that ``path`` is byte-for-byte what we last wrote to it."""
    try:
        return path.stat().st_size == state.size
    except OSError:
        return False


def _rewrite(path: Path, messages: list[dict[str, Any]]) -> None:
    """Atomically replace ``path`` with a JSONL dump of ``messages``."""
    lines = [_HEADER + "\n"]
    lines.extend(_encode(message) + "\n" for message in messages)

    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(lines)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    _record_state(path, path.stat().st_size, messages)


def _append(path: Path, state: _AppendState, messages: list[dict[str, Any]]) -> None:
    """Append only the messages that are not on disk yet."""
    payload = "".join(
        _encode(message) + "\n" for message in messages[state.line_count :]
    )
    if state.size == 0:
        # Empty file: seed it with the version header first.
        payload = _HEADER + "\n" + payload
    data = payload.encode("utf-8")

    # Single O_APPEND write: atomic at line scale, no read-modify-write.
    # O_BINARY stops Windows from turning "\n" into "\r\n", which would break
    # the size bookkeeping below.
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags, 0o644)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)

    state.size += len(data)
    state.line_count = len(messages)
    state.last_message = _encode(messages[-1])


def _save_locked(path: Path, messages: list[dict[str, Any]]) -> None:
    """Append when possible, otherwise rewrite the whole file."""
    state = _APPEND_STATES.get(str(path))

    if state is not None and _file_unchanged(path, state):
        if len(messages) == state.line_count:
            # Nothing new to persist (or history was rewritten in place).
            if state.line_count == 0 or _encode(messages[-1]) == state.last_message:
                return
        elif len(messages) > state.line_count and (
            state.line_count == 0
            or _encode(messages[state.line_count - 1]) == state.last_message
        ):
            # The on-disk prefix is still the head of the in-memory history.
            _append(path, state, messages)
            return

    _rewrite(path, messages)


def _load_legacy(f: Any) -> list[dict[str, Any]]:
    """Parse a legacy ``{"messages": [...]}`` file."""
    data = json.load(f)
    if isinstance(data, dict):
        return data.get("messages") or data.get("conversation") or []
    return []


def _read_jsonl(f: Any) -> tuple[list[dict[str, Any]], bool]:
    """Parse JSONL lines, returning ``(messages, had_unreadable_lines)``."""
    messages: list[dict[str, Any]] = []
    corrupted = False

    for index, raw in enumerate(f.readlines()):
        line = raw.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
        except ValueError:
            # Torn tail from a crash mid-write, or a damaged line.
            corrupted = True
            logger.warning(
                f"Dropping unreadable line {index + 1} from conversation file"
            )
            continue

        if data == {"v": JSONL_VERSION}:
            continue
        if not isinstance(data, dict):
            corrupted = True
            logger.warning(
                f"Dropping non-object line {index + 1} from conversation file"
            )
            continue

        messages.append(decode_bytes_values(data))

    return messages, corrupted


def save_conversation_messages(path: Path, messages: list[dict[str, Any]]) -> None:
    """Persist ``messages`` to a JSONL conversation file.

    Appends only the new messages when the file still matches what was
    previously written; otherwise rewrites the file atomically.

    Args:
        path: Path of the conversation file.
        messages: Full list of message dictionaries for the conversation.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        _save_locked(path, messages)


def load_conversation_messages(path: Path) -> list[dict[str, Any]]:
    """Load messages from a JSONL conversation file.

    Legacy ``{"messages": [...]}`` files are migrated to JSONL in place on
    first read. Unreadable lines are dropped with a warning instead of
    failing the load.

    Args:
        path: Path of the conversation file.

    Returns:
        List of message dictionaries (empty if the file does not exist).
    """
    with _LOCK:
        if not path.exists():
            return []

        with open(path, "rb") as f:
            head = f.read(_SNIFF_BYTES)
            f.seek(0)

            legacy = _LEGACY_SNIFF.match(head.lstrip()) is not None
            if legacy:
                messages, corrupted = _load_legacy(f), False
            else:
                messages, corrupted = _read_jsonl(f)

        # Rewrite only after closing: Windows cannot replace an open file.
        if legacy or corrupted:
            # Migrate, or heal the file so the next save can append cleanly.
            _rewrite(path, messages)
        else:
            _record_state(path, path.stat().st_size, messages)

        return messages


async def asave_conversation_messages(
    path: Path, messages: list[dict[str, Any]]
) -> None:
    """Async wrapper for :func:`save_conversation_messages`."""
    await asyncio.to_thread(save_conversation_messages, path, messages)


async def aload_conversation_messages(path: Path) -> list[dict[str, Any]]:
    """Async wrapper for :func:`load_conversation_messages`."""
    return await asyncio.to_thread(load_conversation_messages, path)

"""File/directory stats tool for the example harness (project-level custom tool).

Read-only: measures a file or a directory (line counts, file counts, sizes,
largest files, extension breakdown) without opening every file by hand.
"""

from __future__ import annotations

import asyncio
import os
from datetime import datetime, timezone
from pathlib import Path

from kader.tools.base import BaseTool, ParameterSchema

# Never walk into these (also keeps the numbers meaningful).
_SKIP_DIRS = {".git", "__pycache__", ".venv", "node_modules", ".mypy_cache"}
# Safety cap so a huge tree cannot hang the agent.
_MAX_FILES = 2000
_CHUNK = 1 << 20


def _count_lines(path: Path) -> int:
    """Count lines by reading in chunks (memory-safe, works on big files)."""
    lines = 0
    last_byte = b""
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            lines += chunk.count(b"\n")
            last_byte = chunk[-1:]
    if path.stat().st_size and last_byte != b"\n":
        lines += 1
    return lines


def _human_size(size: int) -> str:
    """Render a byte count as a short human-readable string."""
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:,.1f} {unit}" if unit != "B" else f"{int(value):,} B"
        value /= 1024
    return f"{size:,} B"


class FileStatsTool(BaseTool[str]):
    """Size and structure metrics for a file or a directory."""

    def __init__(self) -> None:
        super().__init__(
            name="file_stats_tool",
            description=(
                "Report size and structure metrics for a file or a directory: "
                "line counts, file counts, size on disk, the largest files and "
                "an extension breakdown. Read-only — use it instead of opening "
                "every file to measure a codebase."
            ),
            parameters=[
                ParameterSchema(
                    name="path",
                    type="string",
                    description=(
                        "File or directory to measure. Relative paths resolve "
                        "against the working directory."
                    ),
                ),
                ParameterSchema(
                    name="top",
                    type="integer",
                    description=(
                        "How many entries to list under 'largest files' and "
                        "'extensions' (default 10, max 50)."
                    ),
                    required=False,
                    default=10,
                    minimum=1,
                    maximum=50,
                ),
            ],
        )

    def execute(self, path: str, top: int = 10) -> str:
        """Measure *path* and return a short report.

        Args:
            path: File or directory to measure.
            top: Number of entries to list in the ranked sections.

        Returns:
            A plain-text report, or an error message when the path is missing.
        """
        target = Path(str(path)).expanduser()
        if not target.is_absolute():
            target = Path.cwd() / target

        if not target.exists():
            return f"Path not found: {path}"

        try:
            limit = max(1, min(int(top or 10), 50))
        except (TypeError, ValueError):
            limit = 10

        if target.is_file():
            return self._file_stats(target)
        if target.is_dir():
            return self._dir_stats(target, limit)
        return f"Not a regular file or directory: {path}"

    async def aexecute(self, path: str, top: int = 10) -> str:
        """Async version of :meth:`execute`."""
        return await asyncio.to_thread(self.execute, path, top)

    def get_interruption_message(self, path: str, **kwargs: object) -> str:
        """Message shown before the tool runs."""
        return f"execute file_stats_tool: {path}"

    # ── Internals ────────────────────────────────────────────────────

    def _file_stats(self, target: Path) -> str:
        try:
            stat = target.stat()
            lines = _count_lines(target)
        except OSError as exc:
            return f"Cannot read {target}: {exc}"

        modified = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
        return "\n".join(
            [
                f"path      : {target}",
                f"size      : {_human_size(stat.st_size)} ({stat.st_size:,} bytes)",
                f"lines     : {lines:,}",
                f"modified  : {modified.isoformat(timespec='seconds')}",
            ]
        )

    def _dir_stats(self, root: Path, top: int) -> str:
        sizes: list[tuple[int, Path]] = []
        by_ext: dict[str, list[int]] = {}
        total_bytes = 0
        total_lines = 0
        truncated = False

        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
            for name in filenames:
                if len(sizes) >= _MAX_FILES:
                    truncated = True
                    break

                file_path = Path(dirpath) / name
                try:
                    size = file_path.stat().st_size
                    lines = _count_lines(file_path)
                except OSError:
                    continue

                total_bytes += size
                total_lines += lines
                sizes.append((size, file_path))

                bucket = by_ext.setdefault(file_path.suffix.lower() or "(none)", [0, 0])
                bucket[0] += 1
                bucket[1] += lines

            if truncated:
                break

        if not sizes:
            return f"path      : {root}\nfiles     : 0 (no readable files)"

        largest = sorted(sizes, reverse=True)[:top]
        extensions = sorted(by_ext.items(), key=lambda kv: kv[1][1], reverse=True)[:top]

        lines_out = [
            f"path      : {root}",
            f"files     : {len(sizes):,}",
            f"lines     : {total_lines:,}",
            f"size      : {_human_size(total_bytes)} ({total_bytes:,} bytes)",
            "",
            f"Largest files (top {len(largest)}):",
        ]
        lines_out += [
            f"  {_human_size(size):>10}  {file.relative_to(root)}"
            for size, file in largest
        ]
        lines_out += ["", f"Extensions by lines (top {len(extensions)}):"]
        lines_out += [
            f"  {ext:<12} {count:>5} files / {lines:>7,} lines"
            for ext, (count, lines) in extensions
        ]
        if truncated:
            lines_out.append(
                f"note      : stopped after {_MAX_FILES:,} files (cap reached)"
            )
        return "\n".join(lines_out)

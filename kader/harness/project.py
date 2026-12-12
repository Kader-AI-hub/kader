"""Project directory resolution for harnesses.

A harness lives in a project, and that project's ``.kader`` directory holds
the project-level subagents, skills, commands, custom tools and callbacks the
planner may use. Discovery is anchored on the harness' ``project_dir``
instead of the process CWD, so a harness can be started from anywhere —
``kader run --yaml path/to/harness.yaml`` — and still see its own project
content.
"""

from __future__ import annotations

from pathlib import Path

__all__ = ["find_closest_kader_dir", "resolve_project_kader_dir"]


def find_closest_kader_dir(anchor: Path | None = None) -> Path | None:
    """Return the closest ``.kader`` directory at or above *anchor*.

    Args:
        anchor: Directory to start from (defaults to the current directory).

    Returns:
        The first ``<dir>/.kader`` found walking upwards, or ``None`` when no
        ancestor has one.
    """
    current = (anchor or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        kader_dir = candidate / ".kader"
        if kader_dir.is_dir():
            return kader_dir
    return None


def resolve_project_kader_dir(project_dir: Path, *, walk_up: bool = False) -> Path:
    """Return the ``.kader`` directory belonging to *project_dir*.

    Args:
        project_dir: Root of the harness' project.
        walk_up: When True, use the closest ancestor ``.kader`` (the project
            may live in a sub-folder of its ``.kader``). Otherwise
            ``project_dir/.kader`` exactly, even when it does not exist.

    Returns:
        The resolved directory; it may not exist yet.
    """
    if walk_up:
        found = find_closest_kader_dir(project_dir)
        if found is not None:
            return found
    return project_dir / ".kader"

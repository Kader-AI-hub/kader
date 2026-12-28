"""Report on custom tools and their packages without running or changing them."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..settings.settings import KaderSettings
from . import _is_enabled
from .loader import ToolLoader
from .venv import (
    ToolVenv,
    ToolVenvError,
    clean_text,
    project_venv_dir,
    read_requirements,
    requirements_file,
    user_venv_dir,
)


@dataclass(frozen=True)
class ToolStatus:
    """What is known about one custom tool.

    Attributes:
        name: Name of the tool.
        scope: ``"project"`` or ``"user"``.
        state: Short description of its state.
        ok: Whether nothing needs the user's attention.
    """

    name: str
    scope: str
    state: str
    ok: bool = True


def _package_status(
    name: str, scope: str, tool_file: Path, venv: ToolVenv
) -> ToolStatus:
    """Compare a tool's requirements with what its environment has."""
    requirements = requirements_file(tool_file)
    name = clean_text(name)
    try:
        packages = read_requirements(requirements) if requirements.is_file() else []
        if not packages:
            return ToolStatus(name, scope, "no packages declared")
        if venv.is_installed(requirements):
            return ToolStatus(name, scope, "packages installed")
    except (ToolVenvError, OSError) as e:
        return ToolStatus(name, scope, clean_text(str(e)), ok=False)
    missing = f"packages not installed: {', '.join(packages)}"
    return ToolStatus(name, scope, missing, ok=False)


def check_tools(settings: KaderSettings, project_kader_dir: Path) -> list[ToolStatus]:
    """
    Check every custom tool of a project and of the user.

    Args:
        settings: The user's settings, which list the user-level tools
        project_kader_dir: The project's ``.kader`` directory

    Returns:
        One entry per tool, project tools first
    """
    statuses: dict[tuple[str, str], ToolStatus] = {}

    venv = ToolVenv(project_venv_dir(project_kader_dir))
    loader = ToolLoader(tools_dirs=[project_kader_dir / "custom" / "tools"])
    for name, tool_file in loader.iter_tool_files():
        statuses.setdefault(
            ("project", name), _package_status(name, "project", tool_file, venv)
        )

    venv = ToolVenv(user_venv_dir())
    loader = ToolLoader(tools_dirs=[Path.home() / ".kader" / "custom" / "tools"])
    for config in settings.tools:
        if not isinstance(config, dict) or not config.get("name"):
            continue
        name = str(config["name"])
        if not _is_enabled(config):
            status = ToolStatus(name, "user", "disabled in settings.json")
        elif (tool_file := loader.find_tool_file(name)) is None:
            status = ToolStatus(name, "user", "file not found", ok=False)
        else:
            status = _package_status(name, "user", tool_file, venv)
        statuses[("user", name)] = status

    return list(statuses.values())


__all__ = ["ToolStatus", "check_tools"]

"""The surface a harness command is allowed to depend on.

Commands used to be coupled to the concrete ``cli.app.KaderApp`` class. They now
depend on this protocol, so any harness (terminal, TUI, web, headless) can run
the built-in commands.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from .ui import HarnessUI


@runtime_checkable
class HarnessContext(Protocol):
    """Attributes and methods harness commands may rely on."""

    # UI
    ui: HarnessUI
    console: Any

    # Agent / session state
    _workflow: Any
    _settings: Any
    _current_model: str
    _current_sub_model: str
    _current_session_id: str | None
    _subagent_tracker: Any

    def print_system_message(self, message: str, style: str = "kader.info") -> None:
        """Display a system/info message."""
        ...

    def _refresh_settings(self) -> None:
        """Reload settings and recreate the workflow."""
        ...


__all__ = ["HarnessContext"]

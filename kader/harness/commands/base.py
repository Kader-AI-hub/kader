"""Base command class for Kader harness commands.

Provides common patterns and infrastructure for harness commands.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Tuple

from ..context import HarnessContext
from ..ui import HarnessUI


class BaseCommand(ABC):
    """Abstract base class for harness commands.

    Provides common infrastructure including:
    - Harness dependency injection via constructor (any :class:`HarnessContext`)
    - Access to the harness UI
    - Tool confirmation callback for agent-based commands
    - Abstract execute method for command implementation
    """

    def __init__(self, app: HarnessContext) -> None:
        """Initialize the command handler.

        Args:
            app: The harness instance to interact with.
        """
        self.app = app

    @property
    def ui(self) -> HarnessUI:
        """Return the harness user interface."""
        return self.app.ui

    def _tool_confirmation_callback(self, message: str) -> Tuple[bool, Optional[str]]:
        """Callback for tool confirmation from agent.

        This default implementation auto-approves all tools.
        Subclasses can override this to implement custom confirmation logic.

        Args:
            message: The tool execution message.

        Returns:
            Tuple of (should_execute, additional_context).
        """
        return (True, None)

    @abstractmethod
    async def execute(self) -> None:
        """Execute the command.

        This method must be implemented by subclasses to provide
        the command's main logic.

        Raises:
            NotImplementedError: If not implemented by subclass.
        """
        pass


__all__ = ["BaseCommand"]

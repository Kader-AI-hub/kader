"""Refresh command for Kader harnesses.

Refreshes settings and reloads callbacks without restarting the harness.
"""

from __future__ import annotations

from loguru import logger

from .base import BaseCommand


class RefreshCommand(BaseCommand):
    """Handles the /refresh command.

    Reloads settings and callbacks, recreates the workflow with new
    configuration.
    """

    async def execute(self) -> None:
        """Execute the refresh command."""
        try:
            self.app._refresh_settings()
            self.ui.print_raw(
                r"  [kader.green]\[+][/kader.green] Settings and callbacks refreshed successfully"
            )
        except Exception as e:
            logger.error(f"Failed to refresh settings: {e}")
            self.ui.print_raw(rf"  [kader.red]\[-] Failed to refresh: {e}")


__all__ = ["RefreshCommand"]

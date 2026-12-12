"""Shared visual theme and banner for Kader harnesses.

Single source of truth for the Kader brand styling so every harness (terminal,
TUI, web, ...) renders consistently instead of redefining its own theme.
"""

from __future__ import annotations

from rich.theme import Theme

# Custom Rich theme matching the Kader brand
KADER_THEME = Theme(
    {
        "kader.primary": "bold magenta",
        "kader.cyan": "bold cyan",
        "kader.yellow": "bold yellow",
        "kader.green": "bold green",
        "kader.red": "bold red",
        "kader.orange": "bold dark_orange",
        "kader.muted": "dim",
        "kader.user": "bold magenta",
        "kader.assistant": "bold cyan",
        "kader.success": "bold green",
        "kader.error": "bold red",
        "kader.info": "bold yellow",
    }
)

WELCOME_BANNER = """\
[bold magenta]
  _  __    _    ____  _____ ____
 | |/ /   / \\  |  _ \\| ____|  _ \\
 | ' /   / _ \\ | | | |  _| | |_) |
 | . \\  / ___ \\| |_| | |___|  _ <
 |_|\\_\\/_/   \\_\\____/|_____|_| \\_\\
[/bold magenta]"""

__all__ = ["KADER_THEME", "WELCOME_BANNER"]

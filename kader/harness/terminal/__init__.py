"""Thin re-export of the terminal (Rich + prompt_toolkit) Kader harness.

The terminal harness implementation lives in the top-level ``cli`` package
(``cli.app.KaderApp``). This module only re-exports it so every harness can be
imported from a single namespace::

    from kader.harness.terminal import KaderApp

Importing this module pulls in ``cli.app`` (and therefore Rich and
prompt_toolkit); :mod:`kader.harness` itself stays UI-agnostic and does not
import it.
"""

from __future__ import annotations

from cli.app import (
    KaderApp,
    enter_fullscreen,
    exit_fullscreen,
    format_plan_display,
    main,
)

from ..theme import KADER_THEME, WELCOME_BANNER

#: Alias making the terminal harness discoverable by role.
TerminalHarness = KaderApp

__all__ = [
    "KaderApp",
    "TerminalHarness",
    "main",
    "enter_fullscreen",
    "exit_fullscreen",
    "format_plan_display",
    "KADER_THEME",
    "WELCOME_BANNER",
]

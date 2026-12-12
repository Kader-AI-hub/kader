"""Utility constants and helpers for Kader CLI (compatibility shim).

The implementation moved to :mod:`kader.harness.utils`.
"""

from kader.harness.utils import (
    ALL_COMMANDS,
    COMMAND_NAMES,
    COMMANDS,
    DEFAULT_MODEL,
    HELP_TEXT,
    SPECIAL_COMMANDS,
    CLICommand,
    get_commands_text,
    get_models_text,
    get_special_commands,
)

__all__ = [
    "ALL_COMMANDS",
    "COMMANDS",
    "COMMAND_NAMES",
    "CLICommand",
    "DEFAULT_MODEL",
    "HELP_TEXT",
    "SPECIAL_COMMANDS",
    "get_commands_text",
    "get_models_text",
    "get_special_commands",
]

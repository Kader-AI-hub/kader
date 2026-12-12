"""CLI commands package (compatibility shim).

The built-in commands now live in :mod:`kader.harness.commands`.
"""

from kader.harness.commands import (
    BaseCommand,
    ConnectCommand,
    InitializeCommand,
    RefreshCommand,
    UpdateCommand,
    check_outdated,
)

__all__ = [
    "BaseCommand",
    "ConnectCommand",
    "InitializeCommand",
    "RefreshCommand",
    "UpdateCommand",
    "check_outdated",
]

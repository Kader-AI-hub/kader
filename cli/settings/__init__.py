"""Kader CLI Settings module (compatibility shim).

Settings now live in :mod:`kader.harness.settings`. This module re-exports them
so existing imports such as ``from cli.settings import load_settings`` keep
working.
"""

from kader.harness.settings import (
    KaderSettings,
    ensure_settings_file,
    get_settings_path,
    load_settings,
    migrate_settings,
    save_settings,
)

__all__ = [
    "KaderSettings",
    "get_settings_path",
    "load_settings",
    "save_settings",
    "ensure_settings_file",
    "migrate_settings",
]

"""Kader harness settings module.

Manages persistent user settings stored in ``~/.kader/settings.json``. Shared by
every harness so model/provider preferences, callbacks, tools and subagents are
configured in one place.
"""

from .settings import (
    VALID_REASONING_EFFORTS,
    AgentModelSpec,
    KaderSettings,
    ensure_settings_file,
    get_settings_path,
    load_settings,
    migrate_settings,
    save_settings,
)

__all__ = [
    "AgentModelSpec",
    "KaderSettings",
    "VALID_REASONING_EFFORTS",
    "get_settings_path",
    "load_settings",
    "save_settings",
    "ensure_settings_file",
    "migrate_settings",
]

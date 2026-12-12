"""Kader CLI settings implementation (compatibility shim).

The implementation moved to :mod:`kader.harness.settings.settings`. Private
helpers are re-exported as well because they are imported directly by tests.
"""

from kader.harness.settings.settings import (
    _DEFAULT_MAIN_MODEL,
    _DEFAULT_PROVIDER,
    _DEFAULT_SUB_MODEL,
    _FIELD_KEY_MAP,
    _JSON_KEY_MAP,
    VALID_PROVIDERS,
    VALID_REASONING_EFFORTS,
    AgentModelSpec,
    KaderSettings,
    _migrate_user_callbacks,
    _migrate_user_subagents,
    _migrate_user_tools,
    ensure_settings_file,
    get_settings_path,
    load_settings,
    migrate_settings,
    save_settings,
)

__all__ = [
    "AgentModelSpec",
    "KaderSettings",
    "VALID_PROVIDERS",
    "VALID_REASONING_EFFORTS",
    "get_settings_path",
    "load_settings",
    "save_settings",
    "ensure_settings_file",
    "migrate_settings",
    "_JSON_KEY_MAP",
    "_FIELD_KEY_MAP",
    "_DEFAULT_PROVIDER",
    "_DEFAULT_MAIN_MODEL",
    "_DEFAULT_SUB_MODEL",
    "_migrate_user_callbacks",
    "_migrate_user_tools",
    "_migrate_user_subagents",
]

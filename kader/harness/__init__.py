"""Kader harness — the reusable runtime shell around a Kader agent.

A harness owns everything an agent needs to be usable by a human: settings,
session persistence, the planner/executor workflow, command handling and the
conversation loop. All user interaction is delegated to a
:class:`~kader.harness.ui.HarnessUI` implementation, so the same harness logic
backs the terminal CLI, and can back a TUI, a web/API server or a headless
runner.

Quick start::

    from kader.harness import BaseHarness

    class MyHarness(BaseHarness):
        name = "my_harness"

        def __init__(self, session_id=None):
            self.ui = MyUI()      # implements HarnessUI
            super().__init__(session_id)

The terminal implementation is available from
:mod:`kader.harness.terminal` (a thin re-export of ``cli.app.KaderApp``).
"""

from __future__ import annotations

from typing import Any

from .base import BaseHarness
from .callbacks import SubagentTrackerCallback, load_callbacks_from_settings
from .commands import (
    SERVICES,
    BaseCommand,
    ConnectCommand,
    InitializeCommand,
    RefreshCommand,
    ServiceSpec,
    UpdateCommand,
    check_outdated,
    connect_entries,
    resolve_env_key,
)
from .context import HarnessContext
from .project import find_closest_kader_dir, resolve_project_kader_dir
from .sessions import (
    DEFAULT_VALID_AGENT_IDS,
    SessionsMetadataManager,
    aupdate_sessions_metadata,
)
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
from .theme import KADER_THEME, WELCOME_BANNER
from .tools import load_tools_from_settings
from .tools.loader import ToolLoader, load_tool_from_directory
from .ui import HarnessUI
from .utils import (
    ALL_COMMANDS,
    COMMAND_NAMES,
    COMMANDS,
    HELP_TEXT,
    SPECIAL_COMMANDS,
    CLICommand,
    get_commands_text,
    get_models_text,
    get_special_commands,
)
from .yaml_harness import (
    HarnessConfig,
    HarnessConfigError,
    PlainUI,
    YamlHarness,
    build_yaml_harness,
    load_harness_config,
    run_harness_loop,
    run_yaml_harness,
)

__all__ = [
    # Core
    "BaseHarness",
    "HarnessUI",
    "HarnessContext",
    # Settings
    "AgentModelSpec",
    "VALID_REASONING_EFFORTS",
    "KaderSettings",
    "get_settings_path",
    "load_settings",
    "save_settings",
    "ensure_settings_file",
    "migrate_settings",
    # Commands
    "SERVICES",
    "BaseCommand",
    "ConnectCommand",
    "InitializeCommand",
    "RefreshCommand",
    "ServiceSpec",
    "UpdateCommand",
    "check_outdated",
    "connect_entries",
    "resolve_env_key",
    # Callbacks
    "SubagentTrackerCallback",
    "load_callbacks_from_settings",
    # Tools
    "ToolLoader",
    "load_tool_from_directory",
    "load_tools_from_settings",
    # Sessions
    "DEFAULT_VALID_AGENT_IDS",
    "SessionsMetadataManager",
    "aupdate_sessions_metadata",
    # Theme / command metadata
    "KADER_THEME",
    "WELCOME_BANNER",
    "CLICommand",
    "COMMANDS",
    "SPECIAL_COMMANDS",
    "ALL_COMMANDS",
    "COMMAND_NAMES",
    "HELP_TEXT",
    "get_commands_text",
    "get_models_text",
    "get_special_commands",
    # YAML harness
    "HarnessConfig",
    "HarnessConfigError",
    "PlainUI",
    "YamlHarness",
    "build_yaml_harness",
    "load_harness_config",
    "run_harness_loop",
    "run_yaml_harness",
    # Project directory
    "find_closest_kader_dir",
    "resolve_project_kader_dir",
]

_TERMINAL_EXPORTS = {"KaderApp", "TerminalHarness", "main"}


def __getattr__(name: str) -> Any:
    """Lazily expose the terminal harness without importing ``cli`` eagerly."""
    if name in _TERMINAL_EXPORTS:
        from . import terminal

        return getattr(terminal, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

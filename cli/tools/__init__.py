"""CLI tools integration (compatibility shim).

The implementation moved to :mod:`kader.harness.tools`.
"""

from kader.harness.tools import (
    _load_project_tool_agent_config,
    _parse_agent_target,
    load_tools_from_settings,
)

__all__ = [
    "load_tools_from_settings",
    "_parse_agent_target",
    "_load_project_tool_agent_config",
]

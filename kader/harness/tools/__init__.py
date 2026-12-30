"""Harness tools integration for Kader.

Provides functionality to load custom tools from user and project directories
and split them between planner and executor agents.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from loguru import logger

from kader.tools.base import BaseTool

from ..settings.settings import KaderSettings
from .loader import ToolLoader
from .venv import ToolVenv, project_venv_dir, user_venv_dir


def _parse_agent_target(agent_str: str | None) -> list[str]:
    """
    Parse agent target string to list of target agents.

    Args:
        agent_str: Agent target string ("planner", "executor", "both" or
            "subagent")

    Returns:
        List of target agents, e.g. ["planner"], ["both"] or ["subagent"]
    """
    if agent_str is None:
        return ["both"]

    agent_str = agent_str.lower()
    if agent_str == "both":
        return ["both"]
    elif agent_str in ("planner", "executor", "subagent"):
        return [agent_str]
    else:
        logger.warning(f"Unknown agent target '{agent_str}', defaulting to 'both'")
        return ["both"]


def _is_enabled(config: dict[str, Any]) -> bool:
    """Whether a tool entry of settings.json is enabled (the default)."""
    enabled = config.get("enabled", "true")
    if isinstance(enabled, str):
        return enabled.lower() == "true"
    return bool(enabled)


def _route_tool(
    instance: BaseTool,
    agent_targets: list[str],
    planner_tools: list[BaseTool],
    executor_tools: list[BaseTool],
    subagent_tools: list[BaseTool],
) -> None:
    """
    Place *instance* into the buckets selected by *agent_targets*.

    "subagent" tools are kept out of the planner and executor registries on
    purpose: they only exist so sub-agents can reference them by name.
    """
    if "both" in agent_targets:
        planner_tools.append(instance)
        executor_tools.append(instance)
    elif "planner" in agent_targets:
        planner_tools.append(instance)
    elif "executor" in agent_targets:
        executor_tools.append(instance)
    elif "subagent" in agent_targets:
        subagent_tools.append(instance)


def _load_project_tool_agent_config(tool_dir: Path) -> list[str]:
    """
    Load agent config from tool directory's agent.json file.

    Args:
        tool_dir: Path to the tool directory

    Returns:
        List of target agents, defaults to ["both"] if not found
    """
    agent_config_file = tool_dir / "agent.json"
    if not agent_config_file.exists():
        return ["both"]

    try:
        config = json.loads(agent_config_file.read_text(encoding="utf-8"))
        agent_str = config.get("agent")
        return _parse_agent_target(agent_str)
    except Exception as e:
        logger.warning(f"Failed to load agent.json for {tool_dir.name}: {e}")
        return ["both"]


def load_tools_from_settings(
    settings: KaderSettings,
    project_kader_dir: Path | None = None,
    on_warning: Callable[[str], None] | None = None,
    approve_install: Callable[[str, list[str]], bool] | None = None,
) -> tuple[list[BaseTool], list[BaseTool], list[BaseTool]]:
    """
    Load custom tools based on settings configuration.

    Loading order (user-level takes priority over project-level):
    1. Project-level tools from <project>/.kader/custom/tools (always enabled)
    2. User-level tools from settings.json (controlled by 'enabled' field)

    Agent targeting:
    - Project-level: Uses optional agent.json in tool directory
    - User-level: Uses 'agent' field in settings config
    - Values: "planner", "executor", "both" (default) or "subagent"

    Args:
        settings: KaderSettings containing tool configuration
        project_kader_dir: The project's ``.kader`` directory. Defaults to
            ``./.kader`` (the current directory) so existing callers are
            unchanged; harnesses pass their own project directory.
        on_warning: Called with a plain-text message for the user each time a
            tool is skipped because it could not be imported or created.
        approve_install: Called with a tool's name and its requirements before
            they are installed; returns whether to go ahead. Without it,
            nothing is installed and tools with missing packages are skipped.

    Returns:
        Tuple of ``(planner_tools, executor_tools, subagent_tools)`` — lists
        of instantiated tool objects. Tools targeted at ``"subagent"`` are
        never handed to the planner or the executors; they are only offered to
        sub-agents that name them in their ``tools`` list.
    """
    planner_tools: list[BaseTool] = []
    executor_tools: list[BaseTool] = []
    subagent_tools: list[BaseTool] = []

    project_kader_dir = project_kader_dir or Path.cwd() / ".kader"
    project_tools_dir = project_kader_dir / "custom" / "tools"
    user_tools_dir = Path.home() / ".kader" / "custom" / "tools"

    project_loader = ToolLoader(
        tools_dirs=[project_tools_dir],
        on_warning=on_warning,
        venv=ToolVenv(project_venv_dir(project_kader_dir)),
        approve_install=approve_install,
    )
    user_loader = ToolLoader(
        tools_dirs=[user_tools_dir],
        priority_dir=user_tools_dir,
        on_warning=on_warning,
        venv=ToolVenv(user_venv_dir()),
        approve_install=approve_install,
    )

    project_tool_classes = project_loader.list_tools()
    project_tool_names: set[str] = set()

    for tool_class in project_tool_classes:
        try:
            instance = tool_class()
            if not isinstance(instance, BaseTool):
                logger.warning(
                    f"Project tool {tool_class.__name__} is not a BaseTool instance"
                )
                continue

            # agent.json lives in the tool's directory: the registered tool
            # name matches the package directory by convention, with the class
            # name kept as a fallback for setups that named it after the class.
            tool_dir = project_tools_dir / instance.name
            if not tool_dir.exists():
                legacy_dir = project_tools_dir / tool_class.__name__
                if legacy_dir.exists():
                    tool_dir = legacy_dir
            agent_targets = _load_project_tool_agent_config(tool_dir)
            _route_tool(
                instance, agent_targets, planner_tools, executor_tools, subagent_tools
            )

            project_tool_names.add(tool_class.__name__.lower())
            logger.info(
                f"Loaded project tool: {tool_class.__name__} (agents: {agent_targets})"
            )
        except Exception as e:
            logger.warning(
                f"Failed to instantiate project tool {tool_class.__name__}: {e}"
            )
            project_loader.report_failure(tool_class.__module__, e, tool_class)

    tool_configs = settings.tools or []
    for config in tool_configs:
        if not isinstance(config, dict):
            continue

        name = config.get("name")
        if not name:
            continue

        if not _is_enabled(config):
            logger.debug(f"Skipping disabled tool: {name}")
            continue

        tool_class = user_loader.load_tool(name)
        if tool_class is None:
            logger.debug(f"User tool not found: {name}")
            continue

        try:
            instance = tool_class()
            if not isinstance(instance, BaseTool):
                logger.warning(f"User tool {name} is not a BaseTool instance")
                continue

            agent_str = config.get("agent")
            agent_targets = _parse_agent_target(agent_str)
            _route_tool(
                instance, agent_targets, planner_tools, executor_tools, subagent_tools
            )

            logger.info(f"Loaded user tool: {name} (agents: {agent_targets})")
        except Exception as e:
            logger.warning(f"Failed to instantiate user tool {name}: {e}")
            user_loader.report_failure(name, e, tool_class)

    return planner_tools, executor_tools, subagent_tools


__all__ = ["load_tools_from_settings"]

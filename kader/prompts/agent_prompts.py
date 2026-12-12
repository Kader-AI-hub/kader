from datetime import datetime
from pathlib import Path
from typing import Any

from .base import PromptBase


class BasicAssistancePrompt(PromptBase):
    """Basic assistance prompt with date context."""

    def __init__(self, **kwargs: Any) -> None:
        template = "You are a helpful AI assistant. Today is {{ date }}."
        kwargs.setdefault("date", datetime.now().strftime("%Y-%m-%d"))
        super().__init__(template=template, **kwargs)


class ReActAgentPrompt(PromptBase):
    """Prompt for ReAct Agent."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(template_path="react_agent.j2", **kwargs)


class PlanningAgentPrompt(PromptBase):
    """Prompt for Planning Agent."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(template_path="planning_agent.j2", **kwargs)


class KaderPlannerPrompt(PromptBase):
    """
    Prompt for Kader Planner Agent.

    Enhanced planning prompt with specific instructions for:
    - Using Agent as a Tool with proper task/context parameters
    - Tracking completed actions to avoid repetition
    - Available sub-agents with their objectives (for routing decisions)
    """

    def __init__(self, **kwargs: Any) -> None:
        kader_md_path = Path(".kader/KADER.md")
        kwargs.setdefault("kader_md_exists", kader_md_path.exists())
        kwargs.setdefault("subagents", [])
        # Whether the built-in general-purpose "executor" sub-agent is part of
        # the planner's tool registry; kept in sync with the workflow so the
        # prompt never points at a tool the planner does not have.
        kwargs.setdefault("default_executor", True)
        super().__init__(template_path="kader_planner.j2", **kwargs)


class ExecutorAgentPrompt(PromptBase):
    """
    Prompt for Executor Agent (sub-agents in PlannerExecutorWorkflow).

    Emphasizes:
    - Careful thinking before each action
    - Safe execution with error handling
    - Detailed step-by-step reporting of what was done
    - Structured final answer with files created, summary, and issues
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(template_path="executor_agent.j2", **kwargs)


class CommandAgentPrompt(PromptBase):
    """
    Prompt for Special Command Agents.

    Used when executing special commands via /<command-name>.
    The command's CONTENT.md is injected as instructions, and the
    user task is provided separately.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(template_path="command_agent.j2", **kwargs)


class SessionTitlePrompt(PromptBase):
    """Prompt for generating session titles."""

    def __init__(self, query: str, **kwargs: Any) -> None:
        super().__init__(template_path="session_title.j2", query=query, **kwargs)

"""
Agent Tool - Use a ReActAgent as a callable tool.

Allows spawning sub-agents to execute specific tasks with isolated memory contexts.
"""

import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional, Tuple

from loguru import logger

from kader.memory import (
    HierarchicalConversationManager,
    SlidingWindowConversationManager,
)
from kader.memory.compression import CompressionConfig, ToolOutputCompressor
from kader.memory.jsonl import save_conversation_messages
from kader.memory.types import aread_text
from kader.providers.base import BaseLLMProvider, Message
from kader.utils import Checkpointer, ContextAggregator

from .base import (
    BaseTool,
    ParameterSchema,
    ToolCategory,
    ToolExecutionRejected,
    ToolRegistry,
)

if TYPE_CHECKING:
    from kader.agent.agents import ReActAgent


def get_cached_default_registry():
    """Thin wrapper around kader.tools.get_cached_default_registry.

    Defined at module level so tests can patch it via
    ``kader.tools.agent.get_cached_default_registry`` without triggering
    circular imports (the real function lives in __init__.py which imports
    AgentTool from this very module).
    """
    from kader.tools import get_cached_default_registry as _fn

    return _fn()


class PersistentSlidingWindowConversationManager(SlidingWindowConversationManager):
    """
    SlidingWindowConversationManager with JSON persistence.

    Saves the entire message history (dict format) to a JSON file
    after every add_message(s) call.
    """

    def __init__(self, file_path: Path, window_size: int = 20) -> None:
        """
        Initialize with a file path for persistence.
        """
        super().__init__(window_size=window_size)
        self.file_path = file_path

    def _save(self) -> None:
        """Append the message history to the JSONL file."""
        try:
            # We want to save plain dicts
            messages_dicts = [msg.message for msg in self._messages]
            # Ensure parent temp-directory exists is done by caller usually,
            # but best effort here:
            self.file_path.parent.mkdir(parents=True, exist_ok=True)
            save_conversation_messages(self.file_path, messages_dicts)
        except Exception:
            # Best effort save
            pass

    def add_message(self, message: Any) -> Any:
        # Call super
        result = super().add_message(message)
        # Save
        self._save()
        return result

    def add_messages(self, messages: list[Any]) -> list[Any]:
        # Call super
        result = super().add_messages(messages)
        # Save
        self._save()
        return result


class PersistentHierarchicalConversationManager(HierarchicalConversationManager):
    """
    HierarchicalConversationManager with JSON persistence.

    Saves the entire message history (dict format) to a JSON file
    after every add_message(s) call.
    """

    def __init__(
        self,
        file_path: Path,
        window_size: int = 20,
        full_context_window: int = 5,
        provider: Any = None,
    ) -> None:
        """
        Initialize with a file path for persistence.
        """
        super().__init__(
            window_size=window_size,
            full_context_window=full_context_window,
            provider=provider,
        )
        self.file_path = file_path

    def _save(self) -> None:
        """Append the message history to the JSONL file."""
        try:
            messages_dicts = [msg.message for msg in self._messages]
            self.file_path.parent.mkdir(parents=True, exist_ok=True)
            save_conversation_messages(self.file_path, messages_dicts)
        except Exception:
            pass

    def add_message(self, message: Any) -> Any:
        result = super().add_message(message)
        self._save()
        return result

    def add_messages(self, messages: list[Any]) -> list[Any]:
        result = super().add_messages(messages)
        self._save()
        return result


class AgentTool(BaseTool[str]):
    """
    Tool that spawns a ReActAgent to execute a specific task.

    Creates an agent with its own memory context and default tools
    (filesystem, web, command executor) to complete the given task.

    When `interrupt_before_tool=True`, the agent will pause before each tool
    execution and use the `tool_confirmation_callback` to get user confirmation.

    Example:
        # Autonomous execution (no interrupts)
        tool = AgentTool(name="research_agent", interrupt_before_tool=False)
        result = tool.execute(task="Find the current stock price of AAPL")

        # Interactive execution with tool confirmation
        def my_callback(tool_info: str) -> Tuple[bool, Optional[str]]:
            user_input = input(f"Execute {tool_info}? [y/n]: ")
            return (user_input.lower() == 'y', None)

        tool = AgentTool(
            name="research_agent",
            interrupt_before_tool=True,
            tool_confirmation_callback=my_callback
        )
        result = tool.execute(task="Find info about topic X")
    """

    def __init__(
        self,
        name: str,
        description: str = "Execute a specific task using an AI agent",
        provider: Optional[BaseLLMProvider] = None,
        model_name: str = "qwen3-coder:480b-cloud",
        interrupt_before_tool: bool = True,
        tool_confirmation_callback: Optional[
            Callable[..., Tuple[bool, Optional[str]]]
        ] = None,
        direct_execution_callback: Optional[Callable[..., None]] = None,
        tool_execution_result_callback: Optional[Callable[..., None]] = None,
        enable_compression: bool = True,
        compression_config: Optional[CompressionConfig] = None,
        memory_manager_type: str = "hierarchical",
        skills_dirs: list[Path] | None = None,
        priority_dir: Path | None = None,
        custom_system_prompt: Optional[str] = None,
        callbacks: Optional[list] = None,
        custom_tools: Optional[list[BaseTool]] = None,
        restrict_tools: bool = False,
        skill_names: Optional[list[str]] = None,
        max_turns: Optional[int] = None,
        max_tool_calls: Optional[int] = None,
    ) -> None:
        """
        Initialize the AgentTool.

        Args:
            name: Name of the agent tool (used as identifier).
            description: Description of what this agent does.
            provider: Optional LLM provider (uses OllamaProvider by default).
            model_name: Model to use for the agent.
            interrupt_before_tool: If True, pause before tool execution for user
                confirmation. The task will only complete when the agent returns
                its final response.
            tool_confirmation_callback: Callback function for tool confirmation.
                Should return (should_execute: bool, additional_context: Optional[str]).
                If not provided and interrupt_before_tool=True, uses stdin prompts.
            enable_compression: If True, compresses sub-agent outputs to reduce token usage (default: True).
            compression_config: Optional custom compression configuration. If None, uses default rules.
            memory_manager_type: Type of memory manager ("sliding_window" or "hierarchical").
            skills_dirs: Optional list of custom skill directories for sub-agents.
                        If None, uses default directories (~/.kader/skills,
                        ./.kader/skills, ~/.agents/skills and ./.agents/skills).
            priority_dir: Optional directory checked first (higher priority) for skills.
            custom_system_prompt: Optional custom system prompt to use instead of default ExecutorAgentPrompt.
            callbacks: List of callbacks for agent lifecycle events.
            custom_tools: Custom tools to add to the sub-agent.
            restrict_tools: When True the agent only gets ``custom_tools`` —
                the standard tool set (filesystem, shell, web) is withheld.
                Set for sub-agents that declare a non-empty ``tools``
                allowlist, so a narrow sub-agent cannot read or write files.
            skill_names: Which skills the agent may load. ``None`` exposes
                every discovered skill (general-purpose agents), an empty
                list exposes none, and a list restricts the skills tool to
                those names. Skills are configured here, not through
                ``custom_tools``.
            max_turns: Turn budget for the sub-agent's tool loop. ``None``
                keeps the agent default (``DEFAULT_MAX_TURNS``).
            max_tool_calls: Tool calls one sub-agent run may execute. ``None``
                keeps the agent default (``DEFAULT_MAX_TOOL_CALLS``).
        """
        super().__init__(
            name=name,
            description=description,
            parameters=[
                ParameterSchema(
                    name="task",
                    type="string",
                    description="The specific task for the agent to execute",
                    required=True,
                ),
                ParameterSchema(
                    name="context",
                    type="string",
                    description="Context to provide to the agent before executing the task",
                    required=True,
                ),
            ],
            category=ToolCategory.UTILITY,
            direct_execution=True,
        )
        self._provider = provider
        self._model_name = model_name
        self._interrupt_before_tool = interrupt_before_tool
        self._tool_confirmation_callback = tool_confirmation_callback
        self._direct_execution_callback = direct_execution_callback
        self._tool_execution_result_callback = tool_execution_result_callback
        self._memory_manager_type = memory_manager_type
        self._skills_dirs = skills_dirs
        self._priority_dir = priority_dir
        self._custom_system_prompt = custom_system_prompt
        self._callbacks = callbacks or []
        self._custom_tools = custom_tools or []
        self._restrict_tools = restrict_tools
        self._skill_names = list(skill_names) if skill_names is not None else None
        self._max_turns = max_turns
        self._max_tool_calls = max_tool_calls

        # Compression Configuration
        self._enable_compression = enable_compression
        if enable_compression:
            if compression_config:
                self._compressor = ToolOutputCompressor()
                for tool_name in ToolOutputCompressor.COMPRESSION_RULES:
                    self._compressor.set_config(tool_name, compression_config)
            else:
                self._compressor = ToolOutputCompressor()
        else:
            self._compressor = None

        # Rejection context (set when user rejects tool execution)
        self._last_rejection_context: str | None = None

    def _load_aggregated_context(self, main_session_id: str) -> str | None:
        """
        Load the aggregated checkpoint from executors directory if it exists.

        Args:
            main_session_id: The main session ID

        Returns:
            Content of the aggregated checkpoint, or None if not found
        """
        if main_session_id == "standalone":
            return None

        home = Path.home()
        aggregated_path = (
            home
            / ".kader"
            / "memory"
            / "sessions"
            / main_session_id
            / "executors"
            / "checkpoint.md"
        )

        if aggregated_path.exists():
            try:
                return aggregated_path.read_text(encoding="utf-8")
            except Exception:
                return None
        return None

    async def _aload_aggregated_context(self, main_session_id: str) -> str | None:
        """
        Asynchronously load the aggregated checkpoint from executors directory.

        Args:
            main_session_id: The main session ID

        Returns:
            Content of the aggregated checkpoint, or None if not found
        """
        if main_session_id == "standalone":
            return None

        home = Path.home()
        aggregated_path = (
            home
            / ".kader"
            / "memory"
            / "sessions"
            / main_session_id
            / "executors"
            / "checkpoint.md"
        )

        if aggregated_path.exists():
            try:
                return await aread_text(aggregated_path)
            except Exception:
                return None
        return None

    def _build_tool_registry(self) -> ToolRegistry:
        """Build this agent's own tool registry.

        The registry is always a fresh copy: the cached default registry is
        only ever read from, so custom tools attached to one agent can never
        leak into the shared registry and become visible to other agents.

        With ``restrict_tools`` (the agent declared a ``tools`` allowlist)
        only the resolved allowlist is registered — no standard tools at all.
        Skills are configured separately through ``skill_names`` and are
        injected regardless of the allowlist.
        """
        from kader.tools.skills import SkillsTool

        registry = ToolRegistry()

        def _register(tool: BaseTool) -> None:
            try:
                registry.register(tool)
            except ValueError:
                pass  # already registered

        if self._restrict_tools:
            for custom_tool in self._custom_tools:
                _register(custom_tool)
        else:
            for standard_tool in get_cached_default_registry().tools:
                _register(standard_tool)

        # Skills are configured, never inherited from the standard set.
        registry.unregister("skills_tool")
        skills_tool = SkillsTool(
            self._skills_dirs,
            self._priority_dir,
            allowed_skills=self._skill_names,
        )
        if skills_tool.available_skill_names:
            _register(skills_tool)

        return registry

    def _propagate_session_to_tools(
        self, registry: ToolRegistry, session_id: str
    ) -> None:
        """Propagate session ID to the worker registry's tools.

        Mirrors ``BaseAgent._propagate_session_to_tools`` for sub-agent workers,
        which are built without persistence and never call ``_load_session``.
        """
        for tool in registry.tools:
            if hasattr(tool, "set_session_id"):
                tool.set_session_id(session_id)

    def _build_agent(
        self,
        tools: ToolRegistry,
        system_prompt: Any,
        memory: Any = None,
    ) -> "ReActAgent":
        """Build the sub-agent worker for *tools*.

        The registry handed in is the one :meth:`_build_tool_registry` built and
        is used exactly as given: ``inject_skills=False`` stops ``BaseAgent``
        from putting an unrestricted skills tool back on top of a registry
        where skills were deliberately withheld or restricted, and
        ``skills_dirs`` keeps the agent's view of the skills in step with the
        tool it builds.

        Args:
            tools: The registry this agent is allowed to use.
            system_prompt: Prompt for the worker (executor or command prompt).
            memory: Isolated memory for this execution. ``None`` builds a fresh
                sliding-window manager.

        Returns:
            A worker agent that has not been given anything extra.
        """
        # Imported here to avoid a circular import (kader.agent imports
        # kader.tools, which imports this module).
        from kader.agent.agents import ReActAgent
        from kader.agent.base import DEFAULT_MAX_TOOL_CALLS, DEFAULT_MAX_TURNS

        return ReActAgent(
            name=f"{self.name}_worker",
            tools=tools,
            system_prompt=system_prompt,
            provider=self._provider,
            memory=memory,
            model_name=self._model_name,
            interrupt_before_tool=self._interrupt_before_tool,
            tool_confirmation_callback=self._tool_confirmation_callback,
            direct_execution_callback=self._direct_execution_callback,
            tool_execution_result_callback=self._tool_execution_result_callback,
            skills_dirs=self._skills_dirs,
            inject_skills=False,
            callbacks=self._callbacks,
            # None means "no override declared" — fall back to the agent
            # default so settings/harness/sub-agent YAML stay the only
            # sources of a budget.
            max_turns=(
                self._max_turns if self._max_turns is not None else DEFAULT_MAX_TURNS
            ),
            max_tool_calls=(
                self._max_tool_calls
                if self._max_tool_calls is not None
                else DEFAULT_MAX_TOOL_CALLS
            ),
        )

    def execute(self, task: str, context: str) -> str:
        """
        Execute a task using a ReActAgent with isolated memory.

        When interrupt_before_tool is True, the agent will pause before each tool
        execution for user confirmation. The task only ends when the agent returns
        its final response.

        Args:
            task: The task to execute.
            context: Context to add to memory before the task.

        Returns:
            A summary of what the agent accomplished.
        """
        # Create a fresh memory manager for isolated context
        # Persistence: ~/.kader/memory/sessions/<main-session-id>/executors/<agent-name>-<id>.json
        execution_id = str(uuid.uuid4())
        # Use propagated session ID or 'standalone' if not set
        main_session_id = self._session_id if self._session_id else "standalone"

        home = Path.home()
        memory_dir = (
            home
            / ".kader"
            / "memory"
            / "sessions"
            / main_session_id
            / "executors"
            / f"{self.name}-{execution_id}"
        )
        memory_file = memory_dir / "conversation.json"

        if self._memory_manager_type == "hierarchical":
            memory = PersistentHierarchicalConversationManager(
                file_path=memory_file,
                window_size=20,
                full_context_window=5,
                provider=self._provider,
            )
        else:
            memory = PersistentSlidingWindowConversationManager(
                file_path=memory_file, window_size=20
            )

        # Load aggregated context from previous executors
        aggregated_context = self._load_aggregated_context(main_session_id)
        if aggregated_context:
            full_context = f"## Previous Executor Context\n{aggregated_context}\n\n## Current Task Context\n{context}"
        else:
            full_context = context

        # Add context to memory as user message
        memory.add_message(Message.user(full_context))

        # Build this agent's own registry (never the shared cached one)
        tools = self._build_tool_registry()
        # Worker agents have no session manager of their own, so forward this
        # agent's session ID (or "standalone") to their tools. Without this,
        # tools using session-scoped state (e.g. background task logs) would
        # fall back to the standalone bucket even inside a real session.
        self._propagate_session_to_tools(tools, main_session_id)

        # Create system prompt - use custom if provided, otherwise use default ExecutorAgentPrompt
        if self._custom_system_prompt:
            from kader.prompts import CommandAgentPrompt

            tool_names = [t.name for t in tools.tools]
            system_prompt = CommandAgentPrompt(
                command_name=self.name,
                command_description=self.description,
                command_content=self._custom_system_prompt,
                user_task=context or "(no context provided)",
                tools=tools.tools,
                tool_names=", ".join(tool_names),
            )
        else:
            from kader.prompts import ExecutorAgentPrompt

            system_prompt = ExecutorAgentPrompt(tools=tools.tools)

        # Create the ReActAgent with separate memory and executor prompt
        agent = self._build_agent(tools, system_prompt, memory)

        try:
            # Invoke the agent with the task
            # The agent will handle tool interruptions internally
            response = agent.invoke(task)

            # Generate checkpoint and aggregate it
            try:
                checkpointer = Checkpointer(provider=agent.provider)
                checkpoint_path = checkpointer.generate_checkpoint(str(memory_file))
                checkpoint_content = Path(checkpoint_path).read_text(encoding="utf-8")

                # Aggregate the checkpoint into the main executors checkpoint
                if main_session_id != "standalone":
                    aggregator = ContextAggregator(
                        session_id=main_session_id, provider=agent.provider
                    )
                    # Use relative path from executors directory
                    relative_path = f"{self.name}-{execution_id}/checkpoint.md"
                    aggregator.aggregate(relative_path, subagent_name=self.name)

                # Append the agent's response to the checkpoint content. The
                # agent always produces an answer — an exhausted run ends with
                # a summary of what was accomplished — so any content here is
                # a real final answer and is surfaced to the caller.
                response_content = None
                if response is None:
                    response_content = "[no response produced]"
                elif hasattr(response, "content"):
                    response_content = str(response.content)
                elif isinstance(response, dict):
                    response_content = str(response.get("content", str(response)))
                else:
                    response_content = str(response)

                if response_content:
                    checkpoint_content += f"\n\nResponse:\n{response_content}"

                # Compress output if compression is enabled
                if self._compressor:
                    checkpoint_content = self._compressor.compress(
                        tool_name="executor",
                        output=checkpoint_content,
                    )

                return checkpoint_content
            except Exception:
                # Fallback to raw response if checkpointing fails
                result = ""
                if hasattr(response, "content"):
                    result = str(response.content)
                elif isinstance(response, dict):
                    result = str(response.get("content", str(response)))
                else:
                    result = str(response)

                # Compress output if compression is enabled
                if self._compressor:
                    result = self._compressor.compress(
                        tool_name="executor",
                        output=result,
                    )
                return result

        except ToolExecutionRejected as exc:
            # Store user context for the planner to pick up
            self._last_rejection_context = exc.user_context
            return (
                "[REJECTED] The user rejected the tool execution for this "
                "sub-agent. The execution has been stopped. Please wait for "
                "additional context from the user before proceeding."
            )

        except Exception as e:
            return f"Agent execution failed: {str(e)}"

    async def aexecute(self, task: str, context: str) -> str:
        """
        Asynchronously execute a task using a ReActAgent.

        When interrupt_before_tool is True, the agent will pause before each tool
        execution for user confirmation. The task only ends when the agent returns
        its final response.

        Args:
            task: The task to execute.
            context: Context to add to memory before the task.

        Returns:
            A summary of what the agent accomplished.
        """
        # Create a fresh memory manager for isolated context
        # Persistence: ~/.kader/memory/sessions/<main-session-id>/executors/<agent-name>-<id>.json
        execution_id = str(uuid.uuid4())
        # Use propagated session ID or 'standalone' if not set
        main_session_id = self._session_id if self._session_id else "standalone"

        home = Path.home()
        memory_dir = (
            home
            / ".kader"
            / "memory"
            / "sessions"
            / main_session_id
            / "executors"
            / f"{self.name}-{execution_id}"
        )
        memory_file = memory_dir / "conversation.json"

        if self._memory_manager_type == "hierarchical":
            memory = PersistentHierarchicalConversationManager(
                file_path=memory_file,
                window_size=20,
                full_context_window=5,
                provider=self._provider,
            )
        else:
            memory = PersistentSlidingWindowConversationManager(
                file_path=memory_file, window_size=20
            )

        # Load aggregated context from previous executors (async)
        aggregated_context = await self._aload_aggregated_context(main_session_id)
        if aggregated_context:
            full_context = f"## Previous Executor Context\n{aggregated_context}\n\n## Current Task Context\n{context}"
        else:
            full_context = context

        # Add context to memory as user message
        memory.add_message(Message.user(full_context))

        # Build this agent's own registry (never the shared cached one)
        tools = self._build_tool_registry()
        # Worker agents have no session manager of their own, so forward this
        # agent's session ID (or "standalone") to their tools. Without this,
        # tools using session-scoped state (e.g. background task logs) would
        # fall back to the standalone bucket even inside a real session.
        self._propagate_session_to_tools(tools, main_session_id)

        # Create system prompt - use custom if provided, otherwise use default ExecutorAgentPrompt
        if self._custom_system_prompt:
            from kader.prompts import CommandAgentPrompt

            tool_names = [t.name for t in tools.tools]
            system_prompt = CommandAgentPrompt(
                command_name=self.name,
                command_description=self.description,
                command_content=self._custom_system_prompt,
                user_task=context or "(no context provided)",
                tools=tools.tools,
                tool_names=", ".join(tool_names),
            )
        else:
            from kader.prompts import ExecutorAgentPrompt

            system_prompt = ExecutorAgentPrompt(tools=tools.tools)

        # Create the ReActAgent with separate memory and executor prompt
        agent = self._build_agent(tools, system_prompt, memory)

        try:
            # Invoke the agent asynchronously
            # The agent will handle tool interruptions internally
            response = await agent.ainvoke(task)

            # Generate checkpoint and aggregate it
            try:
                checkpointer = Checkpointer(provider=agent.provider)
                checkpoint_path = await checkpointer.agenerate_checkpoint(
                    str(memory_file)
                )
                checkpoint_content = await aread_text(Path(checkpoint_path))

                # Aggregate the checkpoint into the main executors checkpoint
                if main_session_id != "standalone":
                    aggregator = ContextAggregator(
                        session_id=main_session_id, provider=agent.provider
                    )
                    # Use relative path from executors directory
                    relative_path = f"{self.name}-{execution_id}/checkpoint.md"
                    await aggregator.aaggregate(relative_path, subagent_name=self.name)

                # Append the agent's response to the checkpoint content. The
                # agent always produces an answer — an exhausted run ends with
                # a summary of what was accomplished — so any content here is
                # a real final answer and is surfaced to the caller.
                response_content = None
                if response is None:
                    response_content = "[no response produced]"
                elif hasattr(response, "content"):
                    response_content = str(response.content)
                elif isinstance(response, dict):
                    response_content = str(response.get("content", str(response)))
                else:
                    response_content = str(response)

                if response_content:
                    checkpoint_content += f"\n\nResponse:\n{response_content}"

                # Compress output if compression is enabled
                if self._compressor:
                    checkpoint_content = self._compressor.compress(
                        tool_name="executor",
                        output=checkpoint_content,
                    )

                return checkpoint_content
            except Exception:
                # Fallback to raw response if checkpointing fails
                result = ""
                if hasattr(response, "content"):
                    result = str(response.content)
                elif isinstance(response, dict):
                    result = str(response.get("content", str(response)))
                else:
                    result = str(response)

                # Compress output if compression is enabled
                if self._compressor:
                    result = self._compressor.compress(
                        tool_name="executor",
                        output=result,
                    )
                return result

        except ToolExecutionRejected as exc:
            # Store user context for the planner to pick up
            self._last_rejection_context = exc.user_context
            return (
                "[REJECTED] The user rejected the tool execution for this "
                "sub-agent. The execution has been stopped. Please wait for "
                "additional context from the user before proceeding."
            )

        except Exception as e:
            return f"Agent execution failed: {str(e)}"

    @classmethod
    def from_subagent_config(
        cls,
        name: str,
        objective: str,
        system_prompt: str,
        tool_names: list[str],
        provider: Optional[BaseLLMProvider] = None,
        model_name: str = "qwen3-coder:480b-cloud",
        interrupt_before_tool: bool = True,
        tool_confirmation_callback: Optional[
            Callable[..., Tuple[bool, Optional[str]]]
        ] = None,
        direct_execution_callback: Optional[Callable[..., None]] = None,
        tool_execution_result_callback: Optional[Callable[..., None]] = None,
        memory_manager_type: str = "hierarchical",
        skills_dirs: list[Path] | None = None,
        priority_dir: Path | None = None,
        callbacks: Optional[list] = None,
        available_tools: Optional[list[BaseTool]] = None,
        skill_names: Optional[list[str]] = None,
        max_turns: Optional[int] = None,
        max_tool_calls: Optional[int] = None,
    ) -> "AgentTool":
        """
        Create an AgentTool from a SubagentConfig.

        Resolves tool names to BaseTool instances from the default cached
        registry first, then from *available_tools* (custom tools known to the
        caller, e.g. project-level tools). Names found in neither are skipped
        with a warning.

        Args:
            name: Name of the subagent (used as tool name and agent identifier).
            objective: Description of what the subagent does (used as tool description).
            system_prompt: Custom system prompt for the subagent.
            tool_names: List of tool name strings to resolve. When non-empty
                this is a strict allowlist, except that ``execute_command``
                also pulls in ``check_task`` for polling background tasks.
            provider: LLM provider for the subagent.
            model_name: Model name for the subagent.
            interrupt_before_tool: Whether to pause before tool execution.
            tool_confirmation_callback: Callback for tool confirmation.
            direct_execution_callback: Callback for direct execution display.
            tool_execution_result_callback: Callback for tool execution results.
            memory_manager_type: Type of memory manager.
            skills_dirs: Optional list of custom skill directories.
            priority_dir: Optional priority directory for skills.
            callbacks: List of callbacks for agent lifecycle events.
            available_tools: Extra tools that *tool_names* may resolve to, in
                addition to the default registry (project custom tools).
            skill_names: Skills the sub-agent may load. Absent/empty means no
                skills at all; only agents built directly (the general
                executor, ``/command`` agents) get every skill automatically.
            max_turns: Turn budget declared in the sub-agent's YAML. ``None``
                means the sub-agent inherits the workflow/harness budget.
            max_tool_calls: Tool-call budget declared in the sub-agent's YAML,
                with the same rule.

        Returns:
            Configured AgentTool instance.
        """
        custom_tools: list[BaseTool] = []
        seen: set[str] = set()

        if tool_names:
            from kader.tools.background_tasks import companion_tool_names

            registry = get_cached_default_registry()
            extras = {t.name: t for t in (available_tools or [])}
            # execute_command inherits background companion tools (check_task).
            resolved_names = companion_tool_names(list(tool_names))

            for t_name in resolved_names:
                tool = registry.get(t_name) or extras.get(t_name)
                if tool is None:
                    logger.warning(
                        f"Subagent '{name}' references unknown tool '{t_name}' "
                        "(not in the default registry and not an available tool)"
                    )
                    continue
                if tool.name in seen:
                    continue
                custom_tools.append(tool)
                seen.add(tool.name)

        if tool_names and not custom_tools:
            logger.warning(
                f"Subagent '{name}' declared tools {list(tool_names)} but none "
                "resolved — the sub-agent will have no tools at all"
            )

        return cls(
            name=name,
            description=objective,
            provider=provider,
            model_name=model_name,
            interrupt_before_tool=interrupt_before_tool,
            tool_confirmation_callback=tool_confirmation_callback,
            direct_execution_callback=direct_execution_callback,
            tool_execution_result_callback=tool_execution_result_callback,
            memory_manager_type=memory_manager_type,
            skills_dirs=skills_dirs,
            priority_dir=priority_dir,
            custom_system_prompt=system_prompt,
            callbacks=callbacks or [],
            custom_tools=custom_tools,
            # A non-empty tool_names list is an allowlist: the sub-agent gets
            # exactly those tools and nothing else.
            restrict_tools=bool(tool_names),
            skill_names=skill_names or [],
            max_turns=max_turns,
            max_tool_calls=max_tool_calls,
        )

    def get_interruption_message(self, task: str, **kwargs: Any) -> str:
        """
        Get a message describing the agent action for user confirmation.

        Args:
            task: The task the agent will execute.

        Returns:
            A formatted string describing the action.
        """
        # Truncate long tasks for readability
        task_preview = task[:100] + "..." if len(task) > 100 else task
        return f"execute {self.name}: {task_preview}"

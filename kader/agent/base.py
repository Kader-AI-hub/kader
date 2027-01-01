"""
Base Agent Implementation.

Defines the BaseAgent class which serves as the foundation for creating specific agents
with tools, memory, and LLM provider integration.
"""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, AsyncIterator, Iterator, Optional, Union

import yaml
from loguru import logger
from tenacity import RetryError, stop_after_attempt, wait_exponential

from kader.callbacks import BaseCallback, CallbackContext, CallbackEvent
from kader.memory import (
    AsyncFileSessionManager,
    CompressionConfig,
    ConversationManager,
    SlidingWindowConversationManager,
    ToolOutputCompressor,
)
from kader.prompts.base import PromptBase
from kader.providers.base import (
    BaseLLMProvider,
    LLMResponse,
    Message,
    ModelConfig,
    StreamChunk,
    Usage,
)
from kader.providers.google import GoogleProvider
from kader.providers.ollama import OllamaProvider
from kader.tools import BaseTool, ToolRegistry, ToolResult
from kader.tools.skills import SkillLoader

from .logger import agent_logger

#: Default number of LLM iterations the tool loop runs before a run counts
#: as exhausted. Config layers (``settings.json``, harness YAML, sub-agent
#: YAML) may override it per agent.
DEFAULT_MAX_TURNS = 10

#: Default number of tool calls one run may execute. One turn can hold several
#: calls, so ``max_turns`` alone does not bound the work a run can do.
DEFAULT_MAX_TOOL_CALLS = 50


def _positive_int(name: str, value: Any) -> int:
    """Return *value* as an int of at least 1.

    Only ints and digit strings are accepted: config layers (settings.json,
    harness YAML, sub-agent YAML) coerce and validate before they reach here.

    Raises:
        ValueError: If *value* is anything else; the message names *name*.
    """
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    try:
        number = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer, got {value!r}") from exc
    if number < 1:
        raise ValueError(f"{name} must be >= 1, got {value!r}")
    return number


class BaseAgent:
    """
    Base class for Agents.

    Combines tools, memory, and an LLM provider to perform tasks.
    Supports synchronous and asynchronous invocation and streaming.
    Includes built-in retry logic using tenacity.
    Supports session persistence via FileSessionManager.
    """

    def __init__(
        self,
        name: str,
        system_prompt: Union[str, PromptBase],
        tools: Union[list[BaseTool], ToolRegistry, None] = None,
        provider: Optional[BaseLLMProvider] = None,
        memory: Optional[ConversationManager] = None,
        retry_attempts: int = 3,
        retry_wait_min: int = 1,
        retry_wait_max: int = 5,
        model_name: str = "qwen3-coder:480b-cloud",
        session_id: Optional[str] = None,
        use_persistence: bool = False,
        interrupt_before_tool: bool = True,
        tool_confirmation_callback: Optional[callable] = None,
        direct_execution_callback: Optional[callable] = None,
        tool_execution_result_callback: Optional[callable] = None,
        enable_compression: bool = True,
        compression_config: Optional[CompressionConfig] = None,
        skills_dirs: Optional[list[Path]] = None,
        inject_skills: bool = True,
        callbacks: Optional[list[BaseCallback]] = None,
        max_turns: int = DEFAULT_MAX_TURNS,
        max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
    ) -> None:
        """
        Initialize the Base Agent.

        Args:
            name: Name of the agent.
            system_prompt: The system prompt definition.
            tools: List of tools or a ToolRegistry.
            provider: LLM provider instance. If None, uses OllamaProvider.
            memory: Conversation/Memory manager. If None, uses SlidingWindowConversationManager.
            retry_attempts: Number of retry attempts for LLM calls (default: 3).
            model_name: Default model name if creating a default Ollama provider.
            session_id: Optional session ID to load/resume.
            use_persistence: If True, enables session persistence (auto-enabled if session_id provided).
            interrupt_before_tool: If True, pauses and asks for user confirmation before executing tools.
            tool_confirmation_callback: Optional callback function for tool confirmation.
                Signature: (message: str) -> tuple[bool, Optional[str]]
                Returns (should_execute, user_elaboration_if_declined).
            enable_compression: If True, compresses tool outputs to reduce token usage (default: True).
            compression_config: Optional custom compression configuration. If None, uses default rules.
            inject_skills: Whether this agent adds its own skills tooling. When
                True (the default) a ``SkillsTool`` exposing every discovered
                skill is registered if the registry has none, and the skill
                list is appended to the system prompt. Set it to False when the
                caller has already decided this agent's skills — ``AgentTool``
                builds a sub-agent's registry itself — so that decision is not
                overridden here and the registry is used exactly as given.
            callbacks: Optional list of callback instances for tool execution events.
            max_turns: Maximum number of LLM iterations in the tool loop
                before the run is treated as exhausted (default: 10). Retries
                and tool executions do not count as turns. An exhausted run is
                closed with one extra tool-free request for a summary instead
                of returning ``None``.
            max_tool_calls: Maximum number of tool calls one ``invoke`` or
                ``ainvoke`` may execute (default: 50). A call over the budget
                does not run, and the run is closed with a summary, like an
                exhausted turn budget.
        """
        self.name = name
        self.system_prompt = system_prompt
        self.retry_attempts = retry_attempts
        self.retry_wait_min = retry_wait_min
        self.retry_wait_max = retry_wait_max
        self.interrupt_before_tool = interrupt_before_tool
        self.tool_confirmation_callback = tool_confirmation_callback
        self.direct_execution_callback = direct_execution_callback
        self.tool_execution_result_callback = tool_execution_result_callback
        self.callbacks = callbacks or []
        self._inject_skills = inject_skills

        # Budgets for the tool loop
        self.max_turns = _positive_int("max_turns", max_turns)
        self.max_tool_calls = _positive_int("max_tool_calls", max_tool_calls)
        self._reset_tool_budget()

        # Compression Configuration
        self.enable_compression = enable_compression
        if enable_compression:
            if compression_config:
                self._compressor = ToolOutputCompressor()
                for tool_name in ToolOutputCompressor.COMPRESSION_RULES:
                    self._compressor.set_config(tool_name, compression_config)
            else:
                self._compressor = ToolOutputCompressor()
        else:
            self._compressor = None

        # Persistence Configuration
        self.session_id = session_id
        self.use_persistence = use_persistence or (session_id is not None)
        self.session_manager = (
            AsyncFileSessionManager() if self.use_persistence else None
        )

        # Initialize Logger if agent uses persistence (logs only if there's a session)
        self.logger_id = None
        #: Why the last save of the conversation failed, ``None`` if it worked
        self.save_error: Optional[str] = None
        if self.use_persistence:
            # Only create logger if we have a session_id or if the session manager will create one
            session_id_for_logger = self.session_id
            if not session_id_for_logger and self.session_manager:
                # If no session_id yet but persistence is enabled, we'll get one during _load_session
                pass  # We'll set up the logger in _load_session if needed
            if session_id_for_logger:
                self.logger_id = agent_logger.setup_logger(
                    self.name, session_id_for_logger
                )

        # Initialize Provider
        if provider:
            self.provider = provider
        else:
            self.provider = OllamaProvider(model=model_name)

        # Initialize Memory
        if memory:
            self.memory = memory
        else:
            self.memory = SlidingWindowConversationManager()

        # Initialize Tools
        self._tool_registry = ToolRegistry()
        if tools:
            if isinstance(tools, ToolRegistry):
                self._tool_registry = tools
            elif isinstance(tools, list):
                for tool in tools:
                    self._tool_registry.register(tool)

        # Initialize Skills
        self._skill_loader = SkillLoader(skills_dirs)
        self._skills_description = self._skill_loader.get_description()

        # Add skills tool to registry if skills exist
        # Note: This is now handled in _inject_into_system_prompt

        # Inject tools and skills into system prompt
        self._inject_into_system_prompt()

        if self.use_persistence:
            self._load_session()

        # Propagate session to tools
        self._propagate_session_to_tools()

        # Update config with tools if provider supports it
        self._update_provider_tools()

    def _load_session(self) -> None:
        """Load conversation history from session storage."""
        if not self.session_manager:
            return

        if not self.session_id:
            session = self.session_manager.create_session(self.name)
            self.session_id = session.session_id

        # Initialize logger if we now have a session_id and logging hasn't been set up yet
        if self.use_persistence and not self.logger_id and self.session_id:
            self.logger_id = agent_logger.setup_logger(self.name, self.session_id)

        # Propagate session to tools
        self._propagate_session_to_tools()

        # Load conversation history
        try:
            # We don't check if session exists first because load_conversation
            # handles missing sessions by returning empty list (usually)
            # or we catch the error. FileSessionManager.load_conversation returns list[dict].
            history = self.session_manager.load_conversation(self.session_id)
            if history:
                # Add loaded messages to memory
                # ConversationManager supports adding dicts directly
                self.memory.add_messages(history)
        except Exception:
            # If session doesn't exist or error, we start fresh (or could log warning)
            # For now, we silently proceed with empty memory
            pass

    def _propagate_session_to_tools(self) -> None:
        """Propagate current session ID to all registered tools."""
        if not self.session_id:
            return

        for tool in self._tool_registry.tools:
            if hasattr(tool, "set_session_id"):
                tool.set_session_id(self.session_id)

    def _save_session(self) -> None:
        """Save current conversation history to session storage."""
        if not self.session_manager or not self.session_id:
            return

        try:
            # Get all messages from memory
            # Convert ConversationMessage to dict (using .message property)
            messages = [msg.message for msg in self.memory.get_messages()]
            self.session_manager.save_conversation(self.session_id, messages)
            self.save_error = None
        except Exception as exc:
            self._report_failed_save(exc)

    def _report_failed_save(self, error: Exception) -> None:
        """Say that the conversation is not on disk, without stopping the run."""
        self.save_error = str(error) or type(error).__name__
        logger.warning(
            f"Agent '{self.name}': the conversation could not be saved: "
            f"{self.save_error}"
        )

    async def _aload_session(self) -> None:
        """Load conversation history from session storage (async)."""
        if not self.session_manager:
            return

        if not self.session_id:
            session = await self.session_manager.async_create_session(self.name)
            self.session_id = session.session_id

        # Initialize logger if we now have a session_id and logging hasn't been set up yet
        if self.use_persistence and not self.logger_id and self.session_id:
            self.logger_id = agent_logger.setup_logger(self.name, self.session_id)

        # Propagate session to tools
        self._propagate_session_to_tools()

        # Load conversation history
        try:
            history = await self.session_manager.async_load_conversation(
                self.session_id
            )
            if history:
                self.memory.add_messages(history)
        except Exception:
            pass

    async def _asave_session(self) -> None:
        """Save current conversation history to session storage (async)."""
        if not self.session_manager or not self.session_id:
            return

        try:
            messages = [msg.message for msg in self.memory.get_messages()]
            await self.session_manager.async_save_conversation(
                self.session_id, messages
            )
            self.save_error = None
        except Exception as exc:
            self._report_failed_save(exc)

    @property
    def tools_map(self) -> dict[str, BaseTool]:
        """
        Get a dictionary mapping tool names to tool instances.

        Returns:
            Dictionary of {tool_name: tool_instance}
        """
        # Access private attribute of ToolRegistry if needed, or iterate
        # ToolRegistry has .tools property which returns a list
        return {tool.name: tool for tool in self._tool_registry.tools}

    def _update_provider_tools(self) -> None:
        """Update the provider's default config with registered tools."""
        if not self._tool_registry.tools:
            return

        # We need to update the default config of the provider to include these tools
        # Since we can't easily modify the internal default_config of the provider cleanly
        # from here without accessing protected members, strict encapsulation might prevent this.
        # However, for this implementation, we will pass tools during invoke if they exist.
        pass

    def _inject_into_system_prompt(self) -> None:
        """Inject skills info into the system prompt and register skills tool if needed.

        When ``inject_skills`` is False the caller has already decided this
        agent's skills tooling — ``AgentTool`` builds a sub-agent's registry
        itself, including the "no skills at all" case — so neither a tool nor
        the skills listing is added here. The registry is used exactly as
        given.
        """
        if not self._inject_skills:
            return

        # Register skills tool if skills exist and not already registered
        if (
            self._skills_description
            and self._skills_description != "No skills available."
            and "skills_tool" not in self._tool_registry
        ):
            from kader.tools.skills import SkillsTool

            skills_dir_paths = self._skill_loader.skills_dirs
            skills_tool = SkillsTool(skills_dir_paths)
            self._tool_registry.register(skills_tool)

        # Inject skills into system prompt if skills are available
        if (
            self._skills_description
            and self._skills_description != "No skills available."
        ):
            sys_prompt_content = (
                self.system_prompt.resolve_prompt()
                if isinstance(self.system_prompt, PromptBase)
                else str(self.system_prompt)
            )
            skills_prompt = f"\n\nYou have the following skills available which you can load with the skills_tool:\n{self._skills_description}"
            self.system_prompt = sys_prompt_content + skills_prompt

    def _get_run_config(
        self, config: Optional[ModelConfig] = None, include_tools: bool = True
    ) -> ModelConfig:
        """Prepare execution config with tools.

        Args:
            config: Base config to build on. ``None`` uses a fresh default.
            include_tools: When False the returned config carries no tools and
                no tool choice, so providers omit the tools parameter. Used by
                the tool-free wrap-up request sent on turn-limit exhaustion.
        """
        base_config = config or ModelConfig()

        if not include_tools:
            return replace(base_config, tools=None, tool_choice=None)

        # If tools are available and not explicitly disabled or overridden
        if self._tool_registry.tools and not base_config.tools:
            # Detect provider type to format tools correctly
            # Defaulting to 'openai' format as it's the de-facto standard
            provider_type = "openai"
            if isinstance(self.provider, OllamaProvider):
                provider_type = "ollama"
            elif isinstance(self.provider, GoogleProvider):
                provider_type = "google"

            # Copy everything else from the base config (reasoning_effort,
            # thinking_budget, presence_penalty, seed, response_format, ...)
            # so only the tools field is replaced.
            base_config = replace(
                base_config,
                tools=self._tool_registry.to_provider_format(provider_type),
            )

        return base_config

    def _prepare_messages(
        self, messages: Union[str, list[Message], list[dict]]
    ) -> list[Message]:
        """Prepare messages adding system prompt and history."""
        # Normalize input to list of Message objects
        input_msgs: list[Message] = []
        if isinstance(messages, str):
            input_msgs = [Message.user(messages)]
        elif isinstance(messages, list):
            if not messages:
                pass
            elif isinstance(messages[0], dict):
                # Convert dicts to Messages
                pass  # simplified for now, assuming user passes Message objects or string
                # But we should handle it better
                input_msgs = [
                    Message(**msg) if isinstance(msg, dict) else msg for msg in messages
                ]
            else:
                input_msgs = messages  # Assuming list[Message]

        # Add to memory
        for msg in input_msgs:
            self.memory.add_message(msg)

        # Retrieve context (system prompt + history)
        # 1. Start with System Prompt
        if isinstance(self.system_prompt, PromptBase):
            sys_prompt_content = self.system_prompt.resolve_prompt()
        else:
            sys_prompt_content = str(self.system_prompt)

        final_messages = [Message.system(sys_prompt_content)]

        # 2. Get history from memory (windowed)
        # memory.apply_window() returns list[dict], need to convert back to Message
        history_dicts = self.memory.apply_window()

        # We need to act smart here. invoke/stream usually take the *new* messages
        # plus history. Memory managers usually store everything.
        # If we added input_msgs to memory, apply_window should return them too if relevant.
        # So we just use what Memory gives us.

        for msg_dict in history_dicts:
            # Basic conversion from dict back to Message
            # Note: conversation.py Message support might be limited to dicts
            msg = Message(
                role=msg_dict.get("role"),
                content=msg_dict.get("content"),
                name=msg_dict.get("name"),
                tool_call_id=msg_dict.get("tool_call_id"),
                tool_calls=msg_dict.get("tool_calls"),
                reasoning_content=msg_dict.get("reasoning_content"),
            )
            final_messages.append(msg)

        return final_messages

    def _format_tool_call_for_display(self, tool_call_dict: dict) -> str:
        """
        Format a tool call for display to the user.

        Args:
            tool_call_dict: The tool call dictionary from LLM response.

        Returns:
            The tool's interruption message.
        """
        import json

        fn_info = tool_call_dict.get("function", {})
        if not fn_info and "name" in tool_call_dict:
            fn_info = tool_call_dict

        tool_name = fn_info.get("name", "unknown")
        arguments = fn_info.get("arguments", {})

        # Parse arguments if string
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                pass

        # Get the tool's interruption message if available
        tool = self._tool_registry.get(tool_name)
        if tool and isinstance(arguments, dict):
            return tool.get_interruption_message(**arguments)

        # Fallback for unknown tools
        return f"execute {tool_name}"

    def _confirm_tool_execution(
        self, tool_call_dict: dict, llm_content: Optional[str] = None
    ) -> tuple[bool, Optional[str]]:
        """
        Ask user for confirmation before executing a tool.

        Args:
            tool_call_dict: The tool call dictionary from LLM response.

        Returns:
            Tuple of (should_execute: bool, user_input: Optional[str]).
            If should_execute is False, user_input contains additional context.
        """
        display_str = self._format_tool_call_for_display(tool_call_dict)

        if llm_content and len(llm_content) > 0:
            display_str = f"{llm_content}\n\n{display_str}"

        # Extract tool name for direct execution check
        fn_info = tool_call_dict.get("function", {})
        if not fn_info and "name" in tool_call_dict:
            fn_info = tool_call_dict
        tool_name = fn_info.get("name", "")

        # Tools flagged as direct_execution skip confirmation (e.g. TodoTool,
        # AgentTool/executor) - applies regardless of the hardcoded allowlist
        tool = self._tool_registry.get(tool_name) if self._tool_registry else None
        if tool is not None and tool.direct_execution:
            self._handle_direct_execution(display_str, tool_name, tool_call_dict)
            return True, None

        # List of tools to execute directly (show message but don't ask for confirmation)
        direct_execution_tools = {
            "read_file",
            "glob",
            "grep",
            "read_directory",
            "read_dir",
            "write_file",
            "edit_file",
            "web_search",
            "web_fetch",
            "skills_tool",
            "todo_tool",
        }

        # Direct execution for specific tools - applies regardless of callback
        if tool_name in direct_execution_tools:
            self._handle_direct_execution(display_str, tool_name, tool_call_dict)
            return True, None

        # Use callback if provided (e.g., for GUI/TUI)
        if self.tool_confirmation_callback:
            return self.tool_confirmation_callback(display_str)

        # Default: use console input
        print(display_str)

        while True:
            user_input = input("\nExecute this tool? (yes/no): ").strip().lower()

            if user_input in ("yes", "y"):
                return True, None
            elif user_input in ("no", "n"):
                elaboration = input(
                    "Please provide more context or instructions: "
                ).strip()
                return False, elaboration if elaboration else None
            else:
                print("Please enter 'yes' or 'no'.")

    def _handle_direct_execution(
        self, display_str: str, tool_name: str, tool_call_dict: dict
    ) -> None:
        """Handle direct (no-confirmation) tool execution display."""
        # Extract tool arguments for display purposes
        fn_info = tool_call_dict.get("function", {})
        raw_args = fn_info.get("arguments", {})
        if isinstance(raw_args, str):
            tool_args = json.loads(raw_args) if raw_args else {}
        else:
            tool_args = raw_args
        # Notify via direct_execution_callback if available (for CLI/TUI display)
        if self.direct_execution_callback:
            self.direct_execution_callback(display_str, tool_name, tool_args)
        else:
            # Fallback: print to console
            print(display_str)

    async def _aconfirm_tool_execution(
        self, tool_call_dict: dict, llm_content: Optional[str] = None
    ) -> tuple[bool, Optional[str]]:
        """
        Async version - Ask user for confirmation before executing a tool.

        Note: This uses synchronous input() as async stdin is complex.
        For production use, consider using aioconsole or similar.

        Args:
            tool_call_dict: The tool call dictionary from LLM response.

        Returns:
            Tuple of (should_execute: bool, user_input: Optional[str]).
        """
        # For simplicity, we use the sync version in async context
        # In production, use asyncio.to_thread or aioconsole
        import asyncio

        return await asyncio.to_thread(
            self._confirm_tool_execution, tool_call_dict, llm_content
        )

    def _create_callback_context(self, event: CallbackEvent) -> CallbackContext:
        """Create a callback context for the current agent."""
        return CallbackContext(event=event, agent_name=self.name, extra={})

    def _invoke_agent_start_callbacks(self) -> None:
        """Invoke on_agent_start callbacks."""
        context = self._create_callback_context(CallbackEvent.AGENT_START)
        for callback in self.callbacks:
            if not callback.enabled:
                continue
            if hasattr(callback, "on_agent_start"):
                callback.on_agent_start(context)

    def _invoke_agent_end_callbacks(self) -> None:
        """Invoke on_agent_end callbacks."""
        context = self._create_callback_context(CallbackEvent.AGENT_END)
        for callback in self.callbacks:
            if not callback.enabled:
                continue
            if hasattr(callback, "on_agent_end"):
                callback.on_agent_end(context)

    async def _ainvoke_agent_start_callbacks(self) -> None:
        """Async version - invoke on_agent_start callbacks."""
        context = self._create_callback_context(CallbackEvent.AGENT_START)
        for callback in self.callbacks:
            if not callback.enabled:
                continue
            if hasattr(callback, "on_agent_start"):
                callback.on_agent_start(context)

    async def _ainvoke_agent_end_callbacks(self) -> None:
        """Async version - invoke on_agent_end callbacks."""
        context = self._create_callback_context(CallbackEvent.AGENT_END)
        for callback in self.callbacks:
            if not callback.enabled:
                continue
            if hasattr(callback, "on_agent_end"):
                callback.on_agent_end(context)

    # -------------------------------------------------------------------------
    # Tool-call budget
    # -------------------------------------------------------------------------

    def _reset_tool_budget(self) -> None:
        """Start counting tool calls from zero, once per run."""
        self._tool_calls_used = 0
        self._tool_budget_exceeded = False

    def _refuse_over_budget(self, tool_call_dict: dict) -> Optional[Message]:
        """Count one tool call against the budget of this run.

        Args:
            tool_call_dict: The tool call dictionary from the model response.

        Returns:
            ``None`` when the call may run. Otherwise the tool result that
            closes it: every call needs one, or providers reject the
            conversation on resume.
        """
        if self._tool_calls_used < self.max_tool_calls:
            self._tool_calls_used += 1
            return None
        self._tool_budget_exceeded = True
        return Message.tool(
            tool_call_id=tool_call_dict.get("id", ""),
            content=(
                f"Tool budget exhausted ({self._tool_calls_used} of "
                f"{self.max_tool_calls} used) — summarize current progress and "
                "finish."
            ),
        )

    # -------------------------------------------------------------------------
    # Max-turns exhaustion
    # -------------------------------------------------------------------------

    #: Instruction injected when the turn budget runs out: it asks for a
    #: summary instead of more tool work. Class attribute so applications can
    #: reword it per agent without editing the loop.
    MAX_TURNS_INSTRUCTION = (
        "You have reached the maximum number of turns allowed for this run "
        "({max_turns}). Do not call any tools. Summarise what you have "
        "accomplished so far and the current state of the work, state clearly "
        "that the maximum turn limit was reached, and tell the user they can "
        "continue the task if the plan is not yet complete."
    )

    #: The same instruction for a run that used up its tool calls instead.
    MAX_TOOL_CALLS_INSTRUCTION = (
        "You have reached the maximum number of tool calls allowed for this run "
        "({max_tool_calls}). Do not call any tools. Summarise what you have "
        "accomplished so far and the current state of the work, state clearly "
        "that the tool call limit was reached, and tell the user they can "
        "continue the task if the plan is not yet complete."
    )

    def _log_max_turns_reached(self) -> None:
        """Log which budget was exhausted, visibly and to the session."""
        if self._tool_budget_exceeded:
            logger.warning(
                f"Agent '{self.name}' reached the maximum number of tool calls "
                f"({self.max_tool_calls}) without a final answer; requesting a "
                "tool-free summary."
            )
            if self.logger_id:
                agent_logger.log_event(
                    self.logger_id,
                    "max_tool_calls_reached",
                    {
                        "agent": self.name,
                        "max_tool_calls": self.max_tool_calls,
                        "session_id": self.session_id,
                    },
                )
            return
        logger.warning(
            f"Agent '{self.name}' reached the maximum number of turns "
            f"({self.max_turns}) without a final answer; requesting a "
            "tool-free summary."
        )
        if self.logger_id:
            agent_logger.log_event(
                self.logger_id,
                "max_turns_reached",
                {
                    "agent": self.name,
                    "max_turns": self.max_turns,
                    "session_id": self.session_id,
                },
            )

    def _max_turns_instruction(self) -> Message:
        """Build the injected instruction that closes an exhausted run."""
        if self._tool_budget_exceeded:
            return Message.user(
                self.MAX_TOOL_CALLS_INSTRUCTION.format(
                    max_tool_calls=self.max_tool_calls
                )
            )
        return Message.user(self.MAX_TURNS_INSTRUCTION.format(max_turns=self.max_turns))

    def _fallback_max_turns_response(self) -> LLMResponse:
        """Build the response returned when the wrap-up request itself fails."""
        limit = (
            f"tool calls ({self.max_tool_calls})"
            if self._tool_budget_exceeded
            else f"turns ({self.max_turns})"
        )
        return LLMResponse(
            content=(
                f"Reached the maximum number of {limit} for "
                f"agent '{self.name}' without a final answer. The work "
                "completed so far is preserved in this session. You can "
                "continue the task if the plan is not yet complete."
            ),
            model=getattr(self.provider, "model", "") or "",
            usage=Usage(),
        )

    def _close_pending_tool_calls(self, response: LLMResponse) -> None:
        """Close tool calls the wrap-up response still contains.

        The wrap-up request runs without tools, but a model may emit tool
        calls anyway. They are never executed here: each pending call is
        closed with a synthetic tool result so the persisted conversation
        keeps the shape providers accept on resume — the same treatment the
        rejection path gives a declined tool call.
        """
        limit = "tool call" if self._tool_budget_exceeded else "turn"
        for pending_call in response.tool_calls or []:
            self.memory.add_message(
                Message.tool(
                    tool_call_id=pending_call.get("id", ""),
                    content=f"Tool execution skipped: the {limit} limit was reached.",
                )
            )

    def _record_llm_response(self, response: LLMResponse) -> None:
        """Log a model response with its token usage and estimated cost.

        No-op unless this agent has a session logger.
        """
        if not self.logger_id:
            return

        token_usage = None
        if hasattr(response, "usage"):
            token_usage = {
                "prompt_tokens": getattr(response.usage, "prompt_tokens", 0),
                "completion_tokens": getattr(response.usage, "completion_tokens", 0),
                "total_tokens": getattr(response.usage, "total_tokens", 0),
            }

        # Log the LLM response
        agent_logger.log_llm_response(self.logger_id, str(response.content))

        # Log token usage and calculate cost
        if token_usage:
            agent_logger.log_token_usage(
                self.logger_id,
                token_usage["prompt_tokens"],
                token_usage["completion_tokens"],
                token_usage["total_tokens"],
            )

            # estimate the cost...
            usage_obj = Usage(
                prompt_tokens=token_usage["prompt_tokens"],
                completion_tokens=token_usage["completion_tokens"],
                total_tokens=token_usage["total_tokens"],
            )
            estimated_cost = self.provider.estimate_cost(usage_obj)

            # Calculate and log cost
            agent_logger.calculate_cost(
                self.logger_id,
                estimated_cost.total_cost,
            )

    def _finalize_max_turns(
        self, config: Optional[ModelConfig], runner: Any
    ) -> LLMResponse:
        """Close an exhausted run with one tool-free wrap-up request.

        Injects :attr:`MAX_TURNS_INSTRUCTION` into memory, asks the model once
        more (with tools withheld) for a summary of the work done, persists
        that closing assistant message and returns it. Never returns ``None``:
        if the wrap-up request itself fails, a static response describing the
        limit is persisted and returned instead.

        Args:
            config: Config from the run, used as the base for the request.
            runner: The configured tenacity ``Retrying`` runner.

        Returns:
            The wrap-up response, or the static fallback response.
        """
        self._log_max_turns_reached()
        self.memory.add_message(self._max_turns_instruction())

        full_history = self._prepare_messages([])
        full_history, config = self._invoke_llm_callbacks(
            full_history, self._get_run_config(config, include_tools=False)
        )

        try:
            response = runner(self.provider.invoke, full_history, config)
        except Exception as exc:
            logger.error(
                f"Agent '{self.name}': max-turns summary request failed: {exc}"
            )
            response = self._fallback_max_turns_response()
            self.memory.add_message(response.to_message())
            if self.use_persistence:
                self._save_session()
            return response

        # Invoke LLM end callbacks - can modify response
        response = self._invoke_llm_response_callbacks(full_history, response)

        self.memory.add_message(response.to_message())
        self._record_llm_response(response)

        # A model may still emit tool calls without tools: never execute them
        # here — close them, then hand the caller a plain final answer.
        if response.has_tool_calls:
            self._close_pending_tool_calls(response)
            response = replace(response, tool_calls=None)

        # A response with no text (only tool calls, or an empty answer) leaves
        # the caller with nothing to show: fall back to the limit message.
        if not (response.content or "").strip():
            response = replace(
                response, content=self._fallback_max_turns_response().content
            )

        if self.use_persistence:
            self._save_session()

        return response

    async def _afinalize_max_turns(
        self, config: Optional[ModelConfig], runner: Any
    ) -> LLMResponse:
        """Async version of :meth:`_finalize_max_turns`."""
        self._log_max_turns_reached()
        self.memory.add_message(self._max_turns_instruction())

        full_history = self._prepare_messages([])
        full_history, config = await self._ainvoke_llm_callbacks(
            full_history, self._get_run_config(config, include_tools=False)
        )

        try:
            response = await runner(self.provider.ainvoke, full_history, config)
        except Exception as exc:
            logger.error(
                f"Agent '{self.name}': max-turns summary request failed: {exc}"
            )
            response = self._fallback_max_turns_response()
            self.memory.add_message(response.to_message())
            if self.use_persistence:
                await self._asave_session()
            return response

        # Invoke LLM end callbacks - can modify response
        response = await self._ainvoke_llm_response_callbacks(full_history, response)

        self.memory.add_message(response.to_message())
        self._record_llm_response(response)

        if response.has_tool_calls:
            self._close_pending_tool_calls(response)
            response = replace(response, tool_calls=None)

        if not (response.content or "").strip():
            response = replace(
                response, content=self._fallback_max_turns_response().content
            )

        if self.use_persistence:
            await self._asave_session()

        return response

    def _invoke_before_tool_callbacks(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        """Invoke before_tool_call callbacks and return modified arguments."""
        context = self._create_callback_context(CallbackEvent.TOOL_BEFORE)
        for callback in self.callbacks:
            if not callback.enabled:
                continue
            if hasattr(callback, "on_tool_before"):
                arguments = callback.on_tool_before(context, tool_name, arguments)
        return arguments

    def _invoke_after_tool_callbacks(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        tool_result: "ToolResult",
    ) -> "ToolResult":
        """Invoke after_tool_call callbacks and return modified result."""
        context = self._create_callback_context(CallbackEvent.TOOL_AFTER)
        for callback in self.callbacks:
            if not callback.enabled:
                continue
            if hasattr(callback, "on_tool_after"):
                tool_result = callback.on_tool_after(
                    context, tool_name, arguments, tool_result
                )
        return tool_result

    async def _ainvoke_before_tool_callbacks(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        """Async version - invoke before_tool_call callbacks."""
        context = self._create_callback_context(CallbackEvent.TOOL_BEFORE)
        for callback in self.callbacks:
            if not callback.enabled:
                continue
            if hasattr(callback, "on_tool_before"):
                arguments = callback.on_tool_before(context, tool_name, arguments)
        return arguments

    async def _ainvoke_after_tool_callbacks(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        tool_result: ToolResult,
    ) -> ToolResult:
        """Async version - invoke after_tool_call callbacks."""
        context = self._create_callback_context(CallbackEvent.TOOL_AFTER)
        for callback in self.callbacks:
            if not callback.enabled:
                continue
            if hasattr(callback, "on_tool_after"):
                tool_result = callback.on_tool_after(
                    context, tool_name, arguments, tool_result
                )
        return tool_result

    def _invoke_llm_callbacks(
        self,
        messages: list[Message],
        config: ModelConfig | None,
    ) -> tuple[list[Message], ModelConfig | None]:
        """Invoke on_llm_start callbacks and return modified messages and config."""
        context = self._create_callback_context(CallbackEvent.LLM_START)
        for callback in self.callbacks:
            if not callback.enabled:
                continue
            if hasattr(callback, "on_llm_start"):
                messages, config = callback.on_llm_start(context, messages, config)
        return messages, config

    def _invoke_llm_response_callbacks(
        self,
        messages: list[Message],
        response: LLMResponse,
    ) -> LLMResponse:
        """Invoke on_llm_end callbacks and return modified response."""
        context = self._create_callback_context(CallbackEvent.LLM_END)
        for callback in self.callbacks:
            if not callback.enabled:
                continue
            if hasattr(callback, "on_llm_end"):
                response = callback.on_llm_end(context, messages, response)
        return response

    async def _ainvoke_llm_callbacks(
        self,
        messages: list[Message],
        config: ModelConfig | None,
    ) -> tuple[list[Message], ModelConfig | None]:
        """Async version - invoke on_llm_start callbacks."""
        context = self._create_callback_context(CallbackEvent.LLM_START)
        for callback in self.callbacks:
            if not callback.enabled:
                continue
            if hasattr(callback, "on_llm_start"):
                messages, config = callback.on_llm_start(context, messages, config)
        return messages, config

    async def _ainvoke_llm_response_callbacks(
        self,
        messages: list[Message],
        response: LLMResponse,
    ) -> LLMResponse:
        """Async version - invoke on_llm_end callbacks."""
        context = self._create_callback_context(CallbackEvent.LLM_END)
        for callback in self.callbacks:
            if not callback.enabled:
                continue
            if hasattr(callback, "on_llm_end"):
                response = callback.on_llm_end(context, messages, response)
        return response

    def _process_tool_calls(
        self, response: LLMResponse
    ) -> Union[list[Message], tuple[bool, str]]:
        """
        Execute tool calls from response and return tool messages.

        Args:
            response: The LLM response containing tool calls.

        Returns:
            List of Message objects representing tool results, or
            Tuple of (False, user_input) if user declined tool execution.
        """
        tool_messages = []
        if response.has_tool_calls:
            for tool_call_dict in response.tool_calls:
                # Over the budget: close the call without running it. Checked
                # first, so the user is not asked about a call that won't run.
                refusal = self._refuse_over_budget(tool_call_dict)
                if refusal is not None:
                    tool_messages.append(refusal)
                    continue

                # Check for interrupt before tool execution
                if self.interrupt_before_tool:
                    should_execute, user_input = self._confirm_tool_execution(
                        tool_call_dict, response.content
                    )
                    if not should_execute:
                        # Return the user's elaboration to be processed
                        return (False, user_input)

                # Need to convert dict to ToolCall object or handle manually
                # ToolRegistry.run takes ToolCall
                from kader.tools.base import ToolCall

                # Create ToolCall object
                # Some providers might differ in specific dict keys, relying on normalization
                try:
                    fn_info = tool_call_dict.get("function", {})
                    raw_args = fn_info.get("arguments", {})
                    # Parse arguments if they are a JSON string
                    if isinstance(raw_args, str):
                        parsed_args = json.loads(raw_args) if raw_args else {}
                    else:
                        parsed_args = raw_args
                    tool_call = ToolCall(
                        id=tool_call_dict.get("id", ""),
                        name=fn_info.get("name", ""),
                        arguments=parsed_args,
                        raw_arguments=str(raw_args)
                        if isinstance(raw_args, str)
                        else json.dumps(raw_args),
                    )
                except Exception:
                    # Fallback or simplified parsing if structure differs
                    tool_call = ToolCall(
                        id=tool_call_dict.get("id", ""),
                        name=tool_call_dict.get("function", {}).get("name", ""),
                        arguments={},  # Error case
                    )

                # Invoke before_tool callbacks - can modify arguments
                modified_args = self._invoke_before_tool_callbacks(
                    tool_call.name, tool_call.arguments
                )
                tool_call.arguments = modified_args

                # Execute tool
                tool_result = self._tool_registry.run(tool_call)

                # Compress tool output if compression is enabled
                tool = self._tool_registry.get(tool_call.name)
                if self._compressor and getattr(tool, "compress_output", True):
                    compressed_content = self._compressor.compress(
                        tool_name=tool_call.name,
                        output=tool_result.content,
                    )
                    tool_result.content = compressed_content

                # Invoke after_tool callbacks - can modify result
                tool_result = self._invoke_after_tool_callbacks(
                    tool_call.name, tool_call.arguments, tool_result
                )

                # Notify about tool execution result if callback available
                if self.tool_execution_result_callback:
                    # Handle both enum and string status
                    status = tool_result.status
                    status_value = (
                        status.value if hasattr(status, "value") else str(status)
                    )
                    success = status_value == "success"
                    self.tool_execution_result_callback(
                        tool_call.name,
                        success,
                        tool_result.content,
                        tool_call.arguments,
                    )

                # add result to memory
                # But here we just return messages, caller handles memory add
                tool_msg = Message.tool(
                    tool_call_id=tool_result.tool_call_id, content=tool_result.content
                )
                tool_messages.append(tool_msg)

        return tool_messages

    async def _aprocess_tool_calls(
        self, response: LLMResponse
    ) -> Union[list[Message], tuple[bool, str]]:
        """
        Async version of _process_tool_calls.

        Returns:
            List of Message objects representing tool results, or
            Tuple of (False, user_input) if user declined tool execution.
        """
        tool_messages = []
        if response.has_tool_calls:
            for tool_call_dict in response.tool_calls:
                # Over the budget: close the call without running it. Checked
                # first, so the user is not asked about a call that won't run.
                refusal = self._refuse_over_budget(tool_call_dict)
                if refusal is not None:
                    tool_messages.append(refusal)
                    continue

                # Check for interrupt before tool execution
                if self.interrupt_before_tool:
                    should_execute, user_input = await self._aconfirm_tool_execution(
                        tool_call_dict, response.content
                    )
                    if not should_execute:
                        return (False, user_input)

                from kader.tools.base import ToolCall

                # Check structure - Ollama/OpenAI usually: {'id':..., 'type': 'function', 'function': {'name':.., 'arguments':..}}
                fn_info = tool_call_dict.get("function", {})
                if not fn_info and "name" in tool_call_dict:
                    # Handle flat structure if any
                    fn_info = tool_call_dict

                raw_args = fn_info.get("arguments", {})
                # Parse arguments if they are a JSON string
                if isinstance(raw_args, str):
                    parsed_args = json.loads(raw_args) if raw_args else {}
                else:
                    parsed_args = raw_args

                tool_call = ToolCall(
                    id=tool_call_dict.get("id", "call_default"),
                    name=fn_info.get("name", ""),
                    arguments=parsed_args,
                    raw_arguments=str(raw_args)
                    if isinstance(raw_args, str)
                    else json.dumps(raw_args),
                )

                # Invoke before_tool callbacks - can modify arguments
                modified_args = await self._ainvoke_before_tool_callbacks(
                    tool_call.name, tool_call.arguments
                )
                tool_call.arguments = modified_args

                # Execute tool async
                tool_result = await self._tool_registry.arun(tool_call)

                # Compress tool output if compression is enabled
                tool = self._tool_registry.get(tool_call.name)
                if self._compressor and getattr(tool, "compress_output", True):
                    compressed_content = self._compressor.compress(
                        tool_name=tool_call.name,
                        output=tool_result.content,
                    )
                    tool_result.content = compressed_content

                # Invoke after_tool callbacks - can modify result
                tool_result = await self._ainvoke_after_tool_callbacks(
                    tool_call.name, tool_call.arguments, tool_result
                )

                # Notify about tool execution result if callback available
                if self.tool_execution_result_callback:
                    # Handle both enum and string status
                    status = tool_result.status
                    status_value = (
                        status.value if hasattr(status, "value") else str(status)
                    )
                    success = status_value == "success"
                    self.tool_execution_result_callback(
                        tool_call.name,
                        success,
                        tool_result.content,
                        tool_call.arguments,
                    )

                tool_msg = Message.tool(
                    tool_call_id=tool_result.tool_call_id, content=tool_result.content
                )
                tool_messages.append(tool_msg)

        return tool_messages

    # -------------------------------------------------------------------------
    # Synchronous Methods
    # -------------------------------------------------------------------------

    def invoke(
        self, messages: Union[str, list[Message]], config: Optional[ModelConfig] = None
    ) -> LLMResponse:
        """
        Synchronously invoke the agent.

        Handles message preparation, LLM invocation with retries, and tool execution loop.
        """
        self._reset_tool_budget()

        # Invoke agent start callbacks
        self._invoke_agent_start_callbacks()

        # Retry decorator wrapper logic
        # Since tenacity decorators wrap functions, we define an inner function or use the decorator on a method
        # but we want dynamic retry attempts (from self) which decorators strictly speaking don't support easily without specialized usage.
        # We will use the functional API of tenacity for dynamic configuration.
        from tenacity import Retrying

        runner = Retrying(
            stop=stop_after_attempt(self.retry_attempts),
            wait=wait_exponential(
                multiplier=1, min=self.retry_wait_min, max=self.retry_wait_max
            ),
            reraise=True,
        )

        final_response = None

        # Main Agent Loop (bounded by self.max_turns to avoid infinite loops)
        current_turn = 0

        while current_turn < self.max_turns:
            current_turn += 1

            # Prepare full context
            full_history = self._prepare_messages(messages if current_turn == 1 else [])
            # Note: _prepare_messages adds input to memory. On subsequent turns (tools),
            # we don't re-add the user input. self.memory already has it + previous turns.

            # Invoke LLM start callbacks - can modify messages and config
            full_history, config = self._invoke_llm_callbacks(
                full_history, self._get_run_config(config)
            )

            # Call LLM with retry
            try:
                response = runner(self.provider.invoke, full_history, config)
            except RetryError as e:
                # Should not happen with reraise=True, but just in case
                raise e

            # Invoke LLM end callbacks - can modify response
            response = self._invoke_llm_response_callbacks(full_history, response)

            # Add assistant response to memory
            self.memory.add_message(response.to_message())

            # Log the interaction if logger is active
            self._record_llm_response(response)

            # Check for tool calls
            if response.has_tool_calls:
                tool_result = self._process_tool_calls(response)

                # Check if user declined tool execution
                if isinstance(tool_result, tuple) and tool_result[0] is False:
                    # User rejected - raise to stop the sub-agent
                    from kader.tools.base import ToolExecutionRejected

                    user_elaboration = tool_result[1]

                    # Persist the declined turn before raising: an assistant
                    # message with tool_calls and no tool results is rejected
                    # by every provider on resume, so close each pending call
                    # with a synthetic tool result first.
                    for rejected_call in response.tool_calls or []:
                        self.memory.add_message(
                            Message.tool(
                                tool_call_id=rejected_call.get("id", ""),
                                content="User rejected this tool execution.",
                            )
                        )
                    if user_elaboration:
                        self.memory.add_message(Message.user(user_elaboration))

                    if self.use_persistence:
                        self._save_session()

                    raise ToolExecutionRejected(
                        "User rejected the tool execution. "
                        "Please wait for additional context.",
                        user_context=user_elaboration,
                    )

                tool_msgs = tool_result

                # Add tool outputs to memory
                for tm in tool_msgs:
                    self.memory.add_message(tm)

                    # Log tool usage
                    if self.logger_id:
                        # Extract tool name and arguments
                        tool_name = "unknown"
                        arguments = {}
                        if hasattr(tm, "tool_call_id"):
                            # This is a tool message, need to find the tool name
                            # We'll check the original response to find the tool
                            for tool_call in response.tool_calls:
                                fn_info = tool_call.get("function", {})
                                if fn_info.get("name"):
                                    tool_name = fn_info.get("name", "unknown")
                                    arguments = fn_info.get("arguments", {})
                                    agent_logger.log_tool_usage(
                                        self.logger_id, tool_name, arguments
                                    )
                                    break

                # Check for pending rejection user context from AgentTool
                for tool_call_info in response.tool_calls:
                    fn_info = tool_call_info.get("function", {})
                    if not fn_info and "name" in tool_call_info:
                        fn_info = tool_call_info
                    called_tool_name = fn_info.get("name", "")
                    called_tool = self._tool_registry.get(called_tool_name)
                    if (
                        called_tool
                        and hasattr(called_tool, "_last_rejection_context")
                        and called_tool._last_rejection_context
                    ):
                        # Add user's rejection context as a user message
                        self.memory.add_message(
                            Message.user(called_tool._last_rejection_context)
                        )
                        called_tool._last_rejection_context = None

                # Save session update after tool results
                if self.use_persistence:
                    self._save_session()

                # A refused call ends the run: only the summary is left
                if self._tool_budget_exceeded:
                    break

                # Loop continues to feed tool outputs back to LLM
                continue
            else:
                # No tools, final response: persist the completed turn
                if self.use_persistence:
                    self._save_session()
                final_response = response
                break

        # No answer here means that the turn or tool-call budget ran out before
        # a no-tools answer arrived: close the run with one tool-free
        # summary request rather than returning None.
        if final_response is None:
            final_response = self._finalize_max_turns(config, runner)

        # Invoke agent end callbacks
        self._invoke_agent_end_callbacks()

        return final_response

    def stream(
        self, messages: Union[str, list[Message]], config: Optional[ModelConfig] = None
    ) -> Iterator[StreamChunk]:
        """
        Synchronously stream the agent response.

        Note: Tool execution breaks streaming flow typically.
        If tools are called, we consume the stream to execute tools, then stream the final answer.
        """
        # For simplicity in this base implementation, we'll only stream if there are no tool calls initially,
        # or we buffer if we detect tools. Logic can get complex.

        # Current simplified approach:
        # 1. Prepare messages
        full_history = self._prepare_messages(messages)

        # 2. Stream from provider
        # We need to handle retries for the *start* of the stream
        from tenacity import Retrying

        runner = Retrying(
            stop=stop_after_attempt(self.retry_attempts),
            wait=wait_exponential(
                multiplier=1, min=self.retry_wait_min, max=self.retry_wait_max
            ),
            reraise=True,
        )

        # We can't retry the *iteration* easily if it fails mid-stream without complex logic.
        # We will retry obtaining the iterator.
        stream_iterator = runner(
            self.provider.stream, full_history, self._get_run_config(config)
        )

        yield from stream_iterator

        # Update session at end if needed
        # Note: Streaming complicates memory/persistence because getting the full message
        # requires aggregating chunks. The current implementation of base.stream DOES NOT
        # auto-aggregate into memory (it just yields).
        # The USER of stream() is responsible for re-assembling the message and adding to memory
        # if they want history.
        # BUT, wait. _prepare_messages DOES add input messages to memory.
        # The RESPONSE is not added here.
        # TODO: A robust stream implementation should aggregate and save.
        # For now, we only save the input part since _prepare_messages called it.
        if self.use_persistence:
            self._save_session()

    # -------------------------------------------------------------------------
    # Asynchronous Methods
    # -------------------------------------------------------------------------

    async def ainvoke(
        self, messages: Union[str, list[Message]], config: Optional[ModelConfig] = None
    ) -> LLMResponse:
        """Asynchronous invocation with retries and tool loop."""
        self._reset_tool_budget()

        # Invoke agent start callbacks
        await self._ainvoke_agent_start_callbacks()

        from tenacity import AsyncRetrying

        runner = AsyncRetrying(
            stop=stop_after_attempt(self.retry_attempts),
            wait=wait_exponential(
                multiplier=1, min=self.retry_wait_min, max=self.retry_wait_max
            ),
            reraise=True,
        )

        current_turn = 0
        final_response = None

        while current_turn < self.max_turns:
            current_turn += 1
            full_history = self._prepare_messages(messages if current_turn == 1 else [])

            # Invoke LLM start callbacks - can modify messages and config
            full_history, config = await self._ainvoke_llm_callbacks(
                full_history, self._get_run_config(config)
            )

            response = await runner(self.provider.ainvoke, full_history, config)

            # Invoke LLM end callbacks - can modify response
            response = await self._ainvoke_llm_response_callbacks(
                full_history, response
            )

            self.memory.add_message(response.to_message())

            # Log the interaction if logger is active
            self._record_llm_response(response)

            if response.has_tool_calls:
                tool_result = await self._aprocess_tool_calls(response)

                # Check if user declined tool execution
                if isinstance(tool_result, tuple) and tool_result[0] is False:
                    # User rejected - raise to stop the sub-agent
                    from kader.tools.base import ToolExecutionRejected

                    user_elaboration = tool_result[1]

                    # Persist the declined turn before raising: an assistant
                    # message with tool_calls and no tool results is rejected
                    # by every provider on resume, so close each pending call
                    # with a synthetic tool result first.
                    for rejected_call in response.tool_calls or []:
                        self.memory.add_message(
                            Message.tool(
                                tool_call_id=rejected_call.get("id", ""),
                                content="User rejected this tool execution.",
                            )
                        )
                    if user_elaboration:
                        self.memory.add_message(Message.user(user_elaboration))

                    if self.use_persistence:
                        await self._asave_session()

                    raise ToolExecutionRejected(
                        "User rejected the tool execution. "
                        "Please wait for additional context.",
                        user_context=user_elaboration,
                    )

                tool_msgs = tool_result

                for tm in tool_msgs:
                    self.memory.add_message(tm)

                    # Log tool usage
                    if self.logger_id:
                        # Extract tool name and arguments
                        tool_name = "unknown"
                        arguments = {}
                        if hasattr(tm, "tool_call_id"):
                            # This is a tool message, need to find the tool name
                            # We'll check the original response to find the tool
                            for tool_call in response.tool_calls:
                                fn_info = tool_call.get("function", {})
                                if fn_info.get("name"):
                                    tool_name = fn_info.get("name", "unknown")
                                    arguments = fn_info.get("arguments", {})
                                    agent_logger.log_tool_usage(
                                        self.logger_id, tool_name, arguments
                                    )
                                    break

                # Check for pending rejection user context from AgentTool
                for tool_call_info in response.tool_calls:
                    fn_info = tool_call_info.get("function", {})
                    if not fn_info and "name" in tool_call_info:
                        fn_info = tool_call_info
                    called_tool_name = fn_info.get("name", "")
                    called_tool = self._tool_registry.get(called_tool_name)
                    if (
                        called_tool
                        and hasattr(called_tool, "_last_rejection_context")
                        and called_tool._last_rejection_context
                    ):
                        # Add user's rejection context as a user message
                        self.memory.add_message(
                            Message.user(called_tool._last_rejection_context)
                        )
                        called_tool._last_rejection_context = None

                # Save session update
                if self.use_persistence:
                    await self._asave_session()

                # A refused call ends the run: only the summary is left
                if self._tool_budget_exceeded:
                    break
                continue
            else:
                # No tools, final response: persist the completed turn
                if self.use_persistence:
                    await self._asave_session()
                final_response = response
                break

        # Same as the sync path: no answer means a budget was exhausted, so
        # close the run with a tool-free summary request.
        if final_response is None:
            final_response = await self._afinalize_max_turns(config, runner)

        # Invoke agent end callbacks
        await self._ainvoke_agent_end_callbacks()

        return final_response

    async def astream(
        self, messages: Union[str, list[Message]], config: Optional[ModelConfig] = None
    ) -> AsyncIterator[StreamChunk]:
        """Asynchronous streaming with memory aggregation."""
        # Prepare messages
        full_history = self._prepare_messages(messages)

        # Determine config
        run_config = self._get_run_config(config)

        # Get stream iterator directly (cannot use tenacity on async generator creation easily)
        stream_iterator = self.provider.astream(full_history, run_config)

        aggregated_content = ""
        aggregated_tool_calls = []
        aggregated_reasoning = None

        async for chunk in stream_iterator:
            aggregated_content += chunk.content
            if chunk.reasoning_content:
                aggregated_reasoning = chunk.reasoning_content
            if chunk.tool_calls:
                # TODO: robust tool call aggregation if streaming partial JSON
                # For now, assume provider yields complete tool calls in chunks or we just collect them
                aggregated_tool_calls.extend(chunk.tool_calls)
            yield chunk

        # Create Message and add to memory
        # Note: If no content and no tools, we don't add (or adds empty message)

        # If we have tool calls, we might need to properly format them
        final_msg = Message(
            role="assistant",
            content=aggregated_content,
            tool_calls=aggregated_tool_calls if aggregated_tool_calls else None,
            reasoning_content=aggregated_reasoning,
        )

        self.memory.add_message(final_msg)

        # Persist only complete states: an aggregated message that carries
        # tool_calls would be saved without its tool results, which providers
        # reject on resume.
        if self.use_persistence and not aggregated_tool_calls:
            await self._asave_session()

    # -------------------------------------------------------------------------
    # Serialization Methods
    # -------------------------------------------------------------------------

    def to_yaml(self, path: Union[str, Path]) -> None:
        """
        Serialize agent configuration to YAML.

        Args:
           path: File path to save YAML.
        """
        system_prompt_str = (
            self.system_prompt.resolve_prompt()
            if isinstance(self.system_prompt, PromptBase)
            else str(self.system_prompt)
        )
        data = {
            "name": self.name,
            "system_prompt": system_prompt_str,
            "retry_attempts": self.retry_attempts,
            "provider": {
                "model": self.provider.model,
                # Add other provider settings if possible
            },
            "tools": self._tool_registry.names,
            # Memory state could be saved here too, but usually configured separately
        }

        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)

        with open(path_obj, "w", encoding="utf-8") as f:
            yaml.dump(data, f, sort_keys=False, default_flow_style=False)

    @classmethod
    def from_yaml(
        cls, path: Union[str, Path], tool_registry: Optional[ToolRegistry] = None
    ) -> "BaseAgent":
        """
        Load agent from YAML configuration.

        Args:
            path: Path to YAML file.
            tool_registry: Registry containing *available* tools to re-hydrate the agent.
                           The agent's tools will be selected from this registry based on names in YAML.

        Returns:
            Instantiated BaseAgent.
        """
        path_obj = Path(path)
        with open(path_obj, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        name = data.get("name", "unnamed_agent")
        system_prompt = data.get("system_prompt", "")
        retry_attempts = data.get("retry_attempts", 3)
        provider_config = data.get("provider", {})
        model_name = provider_config.get("model", "qwen3-coder:480b-cloud")

        # Handle persistence parameter
        # If persistence key exists and is True, use_persistence is True
        # If persistence key exists and is False, use_persistence is False
        # If persistence key doesn't exist, use_persistence defaults to True
        use_persistence = data.get("persistence", True)

        # Reconstruct tools
        tools = []
        tool_names = data.get("tools", [])

        # Use provided registry or fallback to default
        registry = tool_registry
        if registry is None:
            # Lazy import to avoid circular dependencies if any
            try:
                from kader.tools import get_cached_default_registry

                registry = get_cached_default_registry()
            except ImportError:
                pass

        if tool_names and registry:
            for t_name in tool_names:
                t = registry.get(t_name)
                if t:
                    tools.append(t)

        return cls(
            name=name,
            system_prompt=system_prompt,
            tools=tools,
            retry_attempts=retry_attempts,
            model_name=model_name,
            use_persistence=use_persistence,
        )

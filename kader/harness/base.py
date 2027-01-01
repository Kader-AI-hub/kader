"""UI-agnostic harness base for Kader agents.

A *harness* is the runtime shell around an agent: it owns settings, session
persistence, the workflow (planner + executors), command handling and the
conversation loop. Everything a user would see or answer is delegated to a
:class:`~kader.harness.ui.HarnessUI` implementation, so the same harness logic
can drive a terminal app, a TUI, a web/API server or a headless runner.

Typical usage::

    class MyHarness(BaseHarness):
        name = "my_harness"

        def __init__(self, session_id=None):
            self.ui = MyUI()          # any HarnessUI implementation
            super().__init__(session_id)

        async def run(self):
            while True:
                message = await self.ui.prompt("> ")
                await self._handle_chat(message)

Subclasses may also implement the UI protocol themselves and rely on the
default ``self.ui = self``.
"""

from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version as get_version
from pathlib import Path
from typing import Any, Iterable, Optional

from loguru import logger
from rich.markup import escape
from tenacity import (
    AsyncRetrying,
    RetryError,
    stop_after_attempt,
    wait_fixed,
)

from kader.memory import AsyncFileSessionManager, MemoryConfig
from kader.providers import LLMProviderFactory, ModelConfig
from kader.utils import agenerate_session_title
from kader.workflows import PlannerExecutorWorkflow

from .callbacks import SubagentTrackerCallback, load_callbacks_from_settings
from .project import resolve_project_kader_dir
from .sessions import SessionsMetadataManager, aupdate_sessions_metadata
from .settings import AgentModelSpec, load_settings, save_settings
from .tools import load_tools_from_settings
from .ui import HarnessUI

# Settings-backed attributes a harness may override in code. ``None`` on the
# harness means "take the value from ~/.kader/settings.json". The two agent
# blocks (provider + model + thinking effort) live in one attribute each; the
# flat ``*_provider`` / ``*_model`` attributes remain as legacy shorthands.
_OVERRIDABLE_ATTRS: tuple[str, ...] = (
    "use_persistence",
    "interrupt_before_tool",
    "max_turns",
    "max_tool_calls",
    "main_agent",
    "sub_agent",
    "main_agent_provider",
    "main_agent_model",
    "sub_agent_provider",
    "sub_agent_model",
)


class BaseHarness:
    """Reusable harness around a :class:`PlannerExecutorWorkflow`.

    Class attributes act as harness identity/configuration and can be
    overridden by subclasses:

    Attributes:
        name: Workflow/agent name used for persistence and session metadata.
        executor_names: Names of the executor agents exposed to the planner.
        use_persistence: Whether conversations are persisted to disk.
            ``None`` (the default) means "take it from settings.json"; a bool
            set on a subclass or instance overrides the settings value.
        interrupt_before_tool: Whether tools require user confirmation.
            ``None`` (the default) means "take it from settings.json".
        max_turns: Turn budget for the agent tool loop. ``None`` (the default)
            means "take it from settings.json"; a value declared on the harness
            class or in harness YAML wins over settings.json and is given to
            the planner and to every sub-agent, which may still override it
            with their own YAML ``max_turns``.
        max_tool_calls: Tool calls one agent run may execute, resolved like
            ``max_turns``.
        main_agent_provider: Planner provider. ``None`` = from settings.json.
        main_agent_model: Planner model. ``None`` = from settings.json.
        sub_agent_provider: Executor provider. ``None`` = from settings.json.
        sub_agent_model: Executor model. ``None`` = from settings.json.
        main_agent: Full planner block — provider, model and thinking effort
            in one :class:`~kader.harness.settings.AgentModelSpec`. ``None``
            = from settings.json. Declared flat values (``main_agent_*``)
            win over the fields of this block.
        sub_agent: Full executor block, same rules as ``main_agent``.
        memory_dir: Memory directory (defaults to ``~/.kader/memory``).
        valid_agent_ids: Agent ids considered valid when scanning sessions.
            Defaults to the Kader CLI harness ids.
        project_dir: Root of the harness' project, used to discover
            project-level ``.kader`` content (subagents, skills, commands,
            custom tools, callbacks). ``None`` (the default) means the
            current directory.
        walk_up_project_dir: When True, the project's ``.kader`` is the
            closest ancestor ``.kader`` above :attr:`project_dir`; when False
            (the default) it is ``project_dir/.kader`` exactly.
        use_default_executor: Whether the planner gets the built-in
            general-purpose ``executor`` sub-agent. Set False to make the
            planner delegate only to the sub-agents the harness provides; if
            none are available the built-in executor is created anyway (with
            a warning) so the planner always has a delegation target.

    The settings-backed attributes (``use_persistence``,
    ``interrupt_before_tool``, the model blocks and their legacy flat
    shorthands) follow one rule: an explicit value on the harness class or
    instance wins, ``None`` means "take it from ``~/.kader/settings.json``".
    Values declared in code are never written back to the settings file, so
    ``/models`` and ``_refresh_settings()`` only ever affect
    settings-driven values.
    """

    name: str = "kader_harness"
    executor_names: list[str] = ["executor"]
    use_persistence: bool | None = None
    interrupt_before_tool: bool | None = None
    max_turns: int | None = None
    max_tool_calls: int | None = None
    main_agent_provider: str | None = None
    main_agent_model: str | None = None
    sub_agent_provider: str | None = None
    sub_agent_model: str | None = None
    main_agent: AgentModelSpec | None = None
    sub_agent: AgentModelSpec | None = None
    memory_dir: Path | None = None
    valid_agent_ids: Iterable[str] | None = None
    project_dir: Path | None = None
    walk_up_project_dir: bool = False
    use_default_executor: bool = True

    def __init__(self, session_id: str | None = None) -> None:
        """Initialize the harness state, session manager and workflow.

        Args:
            session_id: Optional session to load on startup.
        """
        # Subclasses may assign a dedicated UI object before calling super().
        if getattr(self, "ui", None) is None:
            self.ui: HarnessUI = self  # type: ignore[assignment]

        self._is_processing = False

        # Programmatic overrides (class or instance attribute). None means
        # "take the value from settings.json"; snapshots are kept so a later
        # settings refresh re-applies the same rule.
        for attr in _OVERRIDABLE_ATTRS:
            setattr(self, f"_declared_{attr}", getattr(self, attr))

        # Load persistent settings
        self._settings = load_settings()
        self._resolve_overrides()

        # Project directory: the anchor for every project-level .kader lookup
        self.project_dir = Path(self.project_dir or Path.cwd())
        self._project_kader_dir = resolve_project_kader_dir(
            self.project_dir, walk_up=self.walk_up_project_dir
        )

        self._current_session_id: str | None = None
        self._running = True
        self._session_title: Optional[str] = None

        # Initial session to load on startup (e.g. `kader sessions --resume`)
        self._initial_session_id = session_id

        # Session manager + sessions metadata lock file
        memory_dir = self.memory_dir or (Path.home() / ".kader" / "memory")
        self._session_manager = AsyncFileSessionManager(
            MemoryConfig(memory_dir=memory_dir)
        )
        self._sessions_metadata = SessionsMetadataManager(
            memory_dir=memory_dir,
            valid_agent_ids=self.valid_agent_ids,
        )

        # Update check state
        self._update_info: Optional[str] = None

        # Subagent tracking state for UI context
        self._subagent_tracker: SubagentTrackerCallback | None = None

        # Custom tool installs the user refused; not asked again this session
        self._declined_installs: set[tuple[str, ...]] = set()

        self._workflow = self._create_workflow(self._current_model)

    def _resolve_overrides(self) -> None:
        """Resolve runtime values: programmatic override, else settings.

        For each :data:`_OVERRIDABLE_ATTRS` attribute the value declared on the
        harness class or instance is kept; a ``None`` is filled from
        ``~/.kader/settings.json``.

        The two agent blocks are then resolved field by field — declared flat
        value first, then the declared block, then settings — and mirrored back
        onto the legacy flat attributes. The derived ``_current_model``
        (planner) / ``_current_sub_model`` (executor) strings and the
        ``_current_effort`` / ``_current_sub_effort`` reasoning efforts are
        refreshed from the resolved blocks.
        """
        for attr in _OVERRIDABLE_ATTRS:
            if getattr(self, f"_declared_{attr}") is None:
                setattr(self, attr, getattr(self._settings, attr))

        self.main_agent = self._settings.main_agent.overlay(
            self._declared_agent_spec("main")
        )
        self.sub_agent = self._settings.sub_agent.overlay(
            self._declared_agent_spec("sub")
        )

        # Legacy flat attributes mirror the resolved block so existing
        # callers (`/models`, subclasses) keep reading the effective values.
        self.main_agent_provider = self.main_agent.provider
        self.main_agent_model = self.main_agent.model
        self.sub_agent_provider = self.sub_agent.provider
        self.sub_agent_model = self.sub_agent.model

        self._current_model = self.main_agent.model_string or ""
        self._current_sub_model = self.sub_agent.model_string or ""
        self._current_effort = self.main_agent.thinking_effort
        self._current_sub_effort = self.sub_agent.thinking_effort

    def _declared_agent_spec(self, agent: str) -> AgentModelSpec:
        """Combine the declared flat and block values for *agent*.

        Flat declarations keep their historical precedence over the block, and
        the block's thinking effort survives either way.

        Args:
            agent: ``"main"`` for the planner, ``"sub"`` for the executor.

        Returns:
            The declared fields as a spec; unset fields stay unset so the
            settings block can fill them.
        """
        prefix = "main_agent" if agent == "main" else "sub_agent"
        block = getattr(self, f"_declared_{prefix}") or AgentModelSpec()
        flat = AgentModelSpec(
            provider=getattr(self, f"_declared_{prefix}_provider"),
            model=getattr(self, f"_declared_{prefix}_model"),
        )
        return block.overlay(flat)

    def _is_model_pinned(self, agent: str) -> bool:
        """Whether *agent* has its model pinned in code.

        Args:
            agent: ``"main"`` for the planner, ``"sub"`` for the executor.

        Returns:
            True when the agent's provider or model was declared on the
            harness — either as a flat attribute or inside its block — in
            which case ``/models`` and settings must not touch it.
        """
        prefix = "main_agent" if agent == "main" else "sub_agent"
        if any(
            getattr(self, f"_declared_{prefix}_{field}") is not None
            for field in ("provider", "model")
        ):
            return True
        block = getattr(self, f"_declared_{prefix}")
        return block is not None and (
            block.provider is not None or block.model is not None
        )

    # ── Project directories ──────────────────────────────────────────

    @property
    def project_kader_dir(self) -> Path:
        """Resolved ``.kader`` directory of this harness' project."""
        return self._project_kader_dir

    def _subagents_dirs(self) -> list[Path]:
        """User-level then project-level subagent directories."""
        return [
            Path.home() / ".kader" / "subagents",
            self._project_kader_dir / "subagents",
        ]

    def _skills_dirs(self) -> list[Path]:
        """User-level then project-level skills directories."""
        home = Path.home()
        return [
            home / ".kader" / "skills",
            self._project_kader_dir / "skills",
            home / ".agents" / "skills",
            self._project_kader_dir / ".agents" / "skills",
        ]

    def _commands_dirs(self) -> list[Path]:
        """User-level then project-level special-command directories."""
        return [
            Path.home() / ".kader" / "commands",
            self._project_kader_dir / "commands",
        ]

    # ── Workflow construction ────────────────────────────────────────

    def _warn_user(self, message: str) -> None:
        """Show a plain-text warning (escaped: UIs may render Rich markup)."""
        self.ui.print_system_message(escape(message), style="kader.yellow")

    def _approve_tool_install(self, name: str, packages: list[str]) -> bool:
        """Decide whether a custom tool's packages may be installed.

        ``auto_install_tool_deps`` in the user's settings approves everything.
        Otherwise the user is asked, once per session for the same packages;
        when no one can answer, the answer is no.

        Args:
            name: Name of the tool.
            packages: Lines of its requirements file.

        Returns:
            Whether to install them.
        """
        if not self._settings.auto_install_tool_deps:
            request = (name, *packages)
            if request in self._declined_installs:
                return False
            if not self._ask_tool_install(name, packages):
                self._declined_installs.add(request)
                return False
        self.ui.print_system_message(
            escape(f"Installing packages for '{name}'. This can take a while...")
        )
        return True

    def _ask_tool_install(self, name: str, packages: list[str]) -> bool:
        """Show what a tool wants to install and ask for permission."""
        ui = self.ui
        if not ui.can_ask():
            return False

        self._warn_user(f"Custom tool '{name}' wants to install these packages:")
        for package in packages:
            self._warn_user(f"  {package}")

        async def ask() -> bool:
            question = "Install them? Installing a package can run its code."
            answer = await ui.choice(
                question, [("yes", "Yes - Install"), ("no", "No - Skip this tool")]
            )
            if answer is None and ui.can_ask():
                # No menu in this UI.
                answer = await ui.prompt(f"{question} [y/N] ")
            return (answer or "").strip().lower() in ("y", "yes")

        # Tools load in synchronous code, sometimes inside a running loop
        # (e.g. after /models), so the question gets a loop of its own.
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(asyncio.run, ask()).result()
        except (EOFError, KeyboardInterrupt):
            return False

    def _create_workflow(
        self, model_name: str, session_id: str | None = None
    ) -> PlannerExecutorWorkflow:
        """Create a new PlannerExecutorWorkflow with the specified model."""
        from kader.tools.ask_user import AskUserTool
        from kader.tools.exec_commands import CommandExecutorTool

        CommandExecutorTool.set_output_callback(self.ui.command_output)
        CommandExecutorTool.set_input_callback(self.ui.command_input)

        # Planner provider: the model string plus this agent's thinking effort
        # (resolved from the main_agent block / settings.json). The effort is
        # clamped per model at request time.
        provider = LLMProviderFactory.create_provider(
            model_name,
            config=ModelConfig(reasoning_effort=self._current_effort),
        )

        # Executor model string: resolved override, else settings
        executor_model = self._current_sub_model
        executor_provider = LLMProviderFactory.create_provider(
            executor_model,
            config=ModelConfig(reasoning_effort=self._current_sub_effort),
        )

        # Load callbacks from settings (project-level dir comes from the
        # harness' project, not the process CWD)
        callbacks = load_callbacks_from_settings(
            self._settings, project_kader_dir=self._project_kader_dir
        )

        # Add subagent tracker callback for executor/subagent UI context
        subagent_tracker = SubagentTrackerCallback(
            on_subagent_start=self.ui.subagent_start,
            on_subagent_end=self.ui.subagent_end,
        )
        callbacks.append(subagent_tracker)
        self._subagent_tracker = subagent_tracker

        # Load custom tools from settings
        (
            planner_tools,
            executor_tools,
            subagent_tools,
        ) = load_tools_from_settings(
            self._settings,
            project_kader_dir=self._project_kader_dir,
            on_warning=self._warn_user,
            approve_install=self._approve_tool_install,
        )

        # The planner can put decisions to the user. A project's own
        # ``ask_user`` tool takes precedence over the built-in one.
        if not any(tool.name == "ask_user" for tool in planner_tools):
            planner_tools.append(AskUserTool(self.ui))

        # Get enabled subagents from settings for filtering
        enabled_subagents = self._settings.subagents

        workflow = PlannerExecutorWorkflow(
            name=self.name,
            provider=provider,
            model_name=model_name,
            interrupt_before_tool=self.interrupt_before_tool,
            tool_confirmation_callback=self.ui.confirm_tool,
            direct_execution_callback=self.ui.direct_execution,
            tool_execution_result_callback=self.ui.tool_execution_result,
            use_persistence=self.use_persistence,
            session_id=session_id,
            executor_names=list(self.executor_names),
            executor_model_name=executor_model,
            executor_provider=executor_provider,
            callbacks=callbacks,
            planner_tools=planner_tools,
            executor_tools=executor_tools,
            subagent_tools=subagent_tools,
            use_default_executor=self.use_default_executor,
            enabled_subagents=enabled_subagents,
            subagents_dirs=self._subagents_dirs(),
            skills_dirs=self._skills_dirs(),
            max_turns=self.max_turns,
            max_tool_calls=self.max_tool_calls,
        )

        if not self._current_session_id:
            self._current_session_id = workflow.session_id

        return workflow

    # ── Sessions metadata ────────────────────────────────────────────

    async def _update_sessions_metadata(self) -> None:
        """Refresh the sessions metadata lock file for this harness."""
        await aupdate_sessions_metadata(
            self._sessions_metadata.memory_dir,
            self.valid_agent_ids,
        )

    # ── Unfinished TODO hand-over ────────────────────────────────────

    def _current_todo_plan(self) -> tuple[Any, str, str] | None:
        """Resolve the todo plan the harness should be tracking, defensively.

        Shared by the pending-items note and the continuation check so the two
        cannot drift apart, and so a partially built workflow never turns plan
        bookkeeping into an error.

        Returns:
            ``(todo_tool, todo_id, session_id)`` when a todo tool has a
            current list for an active session, otherwise ``None``.
        """
        workflow = getattr(self, "_workflow", None)
        planner = getattr(workflow, "planner", None)
        tools_map = getattr(planner, "tools_map", None)
        todo_tool = tools_map.get("todo_tool") if hasattr(tools_map, "get") else None
        if todo_tool is None:
            return None

        todo_id = getattr(todo_tool, "current_todo_id", None)
        session_id = getattr(workflow, "session_id", None)
        if not todo_id or not session_id:
            return None

        return todo_tool, todo_id, session_id

    def _pending_todo_items(self) -> list[dict[str, Any]]:
        """Items of the current TODO list that are not finished yet.

        The planner's ``todo_tool`` remembers the list it created last, which
        can outlive the request that created it. Reading it here lets the
        harness hand those items to the planner instead of the planner having
        to guess that a plan is still open.

        Returns:
            The ``not-started``/``in-progress`` items of the current list, or
            an empty list when there is no session, no todo tool, no current
            list or nothing left to do.
        """
        plan = self._current_todo_plan()
        if plan is None:
            return []
        todo_tool, todo_id, session_id = plan

        try:
            raw = todo_tool.execute(
                action="read", todo_id=todo_id, session_id=session_id
            )
            items = json.loads(raw)
        except Exception:  # never let plan bookkeeping break a conversation turn
            return []

        if not isinstance(items, list):
            return []

        return [
            item
            for item in items
            if isinstance(item, dict)
            and item.get("status") in ("not-started", "in-progress")
        ]

    def _pending_todo_note(self) -> str:
        """Note handing unfinished TODO items to the planner, or ``""``.

        Returns:
            A block listing the items that are still open together with what
            to do about them, or an empty string when nothing is pending.
        """
        items = self._pending_todo_items()
        if not items:
            return ""

        listing = "\n".join(
            f"  {index}. [{item.get('status', 'not-started')}] {item.get('task', '')}"
            for index, item in enumerate(items, start=1)
        )
        return (
            "[PENDING TODO - items left unfinished by an earlier request:\n"
            f"{listing}\n"
            "Resolve them before or alongside the user's request: continue the work "
            "if it still applies, otherwise close the list out by marking only what "
            "was genuinely done as 'completed' and deleting the list when it no "
            "longer applies. Never mark work 'completed' that was not actually done.]"
        )

    def _with_pending_todo(self, message: str) -> str:
        """Prefix *message* with the unfinished-TODO note, when there is one.

        The note is rebuilt from disk on every call, so it disappears as soon
        as the planner resolves the list.
        """
        note = self._pending_todo_note()
        if not note:
            return message
        return f"{note}\n\n{message}"

    # ── Chat ─────────────────────────────────────────────────────────

    async def arun(self, message: str) -> str:
        """Run the workflow for *message* and return the final response.

        Applies the todo-based continuation logic (retrying while the plan is
        incomplete). Errors propagate to the caller; use
        :meth:`_handle_chat` for the guarded, UI-driven variant.
        """
        ui = self.ui

        # Start spinner
        ui.start_spinner()

        # Run the workflow asynchronously
        response = await self._workflow.arun(self._with_pending_todo(message))
        ui.stop_spinner()

        # Check completeness and last message upfront
        is_complete = await self._should_send_continuation()
        last_msg = self._get_last_assistant_message()

        # ── Handle response with todo-based continuation logic ──
        if is_complete:
            if not last_msg:
                # Response empty but plan completed — single retry
                ui.print_raw(
                    r"  [kader.red]\→[/kader.red] "
                    "[kader.red]Sending continuation...[/kader.red]"
                )
                ui.start_spinner()
                await asyncio.sleep(3)
                response = await self._workflow.arun(
                    self._with_pending_todo("continue")
                )
                ui.stop_spinner()
        else:
            # Plan not complete — use tenacity-based continuation
            try:
                response = await self._send_continuation(max_attempts=3)
            except (RetryError, RuntimeError):
                logger.warning("Plan continuation exhausted after max retries")

        return response

    async def _handle_chat(self, message: str) -> None:
        """Handle regular chat messages with PlannerExecutorWorkflow."""
        ui = self.ui

        if self._is_processing:
            ui.print_raw(
                r"  [kader.yellow]\[!][/kader.yellow] "
                "Please wait for the current response..."
            )
            return

        self._is_processing = True
        ui.print_user_message(message)

        try:
            is_first_message = len(self._workflow.planner.memory.get_messages()) == 0

            if is_first_message and self._session_title is None:
                asyncio.create_task(self._generate_session_title(message))
                ui.print_raw("  [dim]Session: Generating...[/dim]")
            elif self._session_title:
                ui.print_raw(f"  [dim]Session: {self._session_title}[/dim]")

            response = await self.arun(message)

            ui.print_assistant_message(
                response,
                model_name=self._workflow.planner.provider.model,
                usage_cost=self._workflow.planner.provider.total_cost.total_cost,
                session_title=self._session_title,
            )
            if save_error := getattr(self._workflow.planner, "save_error", None):
                ui.print_raw(
                    r"  [kader.yellow]\[!][/kader.yellow] "
                    f"This conversation could not be saved: {save_error}"
                )

        except ConnectionError as e:
            ui.stop_spinner()
            logger.error(f"Connection error during chat: {e}")
            ui.print_raw(
                f"\n  [kader.red]\\[-] Connection Error:[/kader.red] {e}\n"
                f"  Check your network and provider for `{self._current_model}`."
            )

        except RetryError as e:
            ui.stop_spinner()
            logger.error(f"Retry exhausted during chat: {e}")
            ui.print_raw(
                f"\n  [kader.red]\\[-] Retry Exhausted:[/kader.red] {e}\n"
                f"  The provider for `{self._current_model}` may be overloaded."
            )

        except Exception as e:
            ui.stop_spinner()
            logger.error(f"Unexpected error during chat: {e}")
            ui.print_raw(
                f"\n  [kader.red]\\[-] Error:[/kader.red] {e}\n"
                f"  Make sure the provider for `{self._current_model}` "
                "is configured and available."
            )

        finally:
            self._is_processing = False

    async def _send_continuation(self, max_attempts: int = 3) -> str:
        """Send continuation messages with tenacity retry until plan is complete.

        Uses tenacity for structured retry with wait between attempts.
        Stops when the plan is complete or max_attempts is reached.

        Args:
            max_attempts: Maximum number of continuation attempts.

        Returns:
            The latest workflow response string.
        """
        ui = self.ui
        response = ""
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(max_attempts),
            wait=wait_fixed(3),
            reraise=True,
        ):
            with attempt:
                ui.stop_spinner()
                ui.print_raw(
                    r"  [kader.yellow]\→[/kader.yellow] "
                    "Plan not complete. Sending continuation..."
                )
                ui.start_spinner()
                response = await self._workflow.arun(
                    self._with_pending_todo("continue")
                )
                ui.stop_spinner()

                is_complete = await self._should_send_continuation()
                if is_complete:
                    return response
                # Not complete — raise to trigger next retry attempt
                raise RuntimeError("Plan not yet complete")

        return response

    async def _should_send_continuation(self) -> bool:
        """
        Check whether the current plan still has unfinished items.

        Completeness is read from the todo file, which is written
        synchronously by the tool, so this cannot race with the background
        metadata writer.

        Returns:
            True when there is no plan to finish or every item of it is
            completed (no continuation should be sent), False while items of
            the current list remain unfinished.
        """
        plan = self._current_todo_plan()
        if plan is None:
            return True
        todo_tool, todo_id, session_id = plan

        is_complete = getattr(todo_tool, "is_todo_complete", None)
        if is_complete is None:
            return True

        try:
            return bool(is_complete(session_id, todo_id))
        except Exception:
            # A failing check ends the turn; it must never keep it looping.
            logger.warning(f"Todo completeness check failed for '{todo_id}'")
            return True

    def _get_last_assistant_message(self) -> str | None:
        """
        Get the last assistant message from memory.

        Returns:
            The content of the last assistant message, or None if not found.
        """
        messages = self._workflow.planner.memory.get_messages()
        for msg in reversed(messages):
            if msg.role == "assistant":
                content = msg.content
                if content and (isinstance(content, str) and content.strip()):
                    return content
                return None
        return None

    async def _generate_session_title(self, message: str) -> None:
        """Generate session title in background."""
        try:
            title = await agenerate_session_title(
                provider=self._workflow.planner.provider,
                query=message,
            )
            self._session_title = title

            if self._current_session_id:
                await self._session_manager.async_update_session_title(
                    self._current_session_id, title
                )
        except Exception:
            pass

    # ── Models ───────────────────────────────────────────────────────

    async def _handle_models(self) -> None:
        """Handle the /models command with interactive agent and model selection.

        Only agents whose model comes from ``settings.json`` can be switched
        here. Agents pinned in code are shown as pinned and skipped — their
        model lives on the harness attributes, not in the settings file.
        """
        ui = self.ui

        # ── Step 1: Choose which agent to update ──────────────────────
        main_pinned = self._is_model_pinned("main")
        sub_pinned = self._is_model_pinned("sub")

        current_main = self._current_model
        current_sub = self._current_sub_model

        def _effort_suffix(effort: str | None) -> str:
            return f"  [dim]· thinking: {effort}[/dim]" if effort else ""

        ui.print_raw()
        ui.print_raw(
            f"  [dim]Current main agent model:[/dim] [bold]{current_main}[/bold]"
            + _effort_suffix(self._current_effort)
            + ("  [dim](pinned in code)[/dim]" if main_pinned else "")
        )
        ui.print_raw(
            f"  [dim]Current sub agent model:[/dim]  [bold]{current_sub}[/bold]"
            + _effort_suffix(self._current_sub_effort)
            + ("  [dim](pinned in code)[/dim]" if sub_pinned else "")
        )

        options: list[tuple[str, str]] = []
        if not main_pinned:
            options.append(("main", "Main Agent — planner / orchestrator"))
        if not sub_pinned:
            options.append(("sub", "Sub Agent — executor / worker"))

        if not options:
            ui.print_system_message(
                "Both agent models are pinned in code — change them on the "
                "harness attributes (`main_agent` / `sub_agent` blocks) instead."
            )
            return

        try:
            agent_choice = await ui.choice(
                message="  Which agent to update?",
                options=options,
            )
        except (Exception, KeyboardInterrupt):
            ui.print_system_message("Model selection cancelled.")
            return

        if not agent_choice:
            ui.print_system_message("Model selection cancelled.")
            return

        is_main = agent_choice == "main"
        agent_label = "Main Agent" if is_main else "Sub Agent"

        # ── Step 2: Show models and pick one ──────────────────────────
        try:
            models = LLMProviderFactory.get_flat_model_list()
            if not models:
                ui.print_raw(
                    r"  [kader.red]\[-][/kader.red] No models found. "
                    "Check provider configurations."
                )
                return

            current_for_agent = current_main if is_main else current_sub

            rows = []
            for i, model in enumerate(models, 1):
                marker = (
                    "[kader.green]● current[/kader.green]"
                    if model == current_for_agent
                    else "[dim]available[/dim]"
                )
                rows.append([str(i), model, marker])

            ui.print_table(
                title=f"Available Models — {agent_label}",
                columns=[
                    ("#", {"style": "dim", "width": 4, "justify": "right"}),
                    ("Model", {"style": "white"}),
                    ("Status", {"justify": "center"}),
                ],
                rows=rows,
            )
            ui.print_raw(
                "  [dim]Enter model number to switch, or press Enter to cancel:[/dim]"
            )

            try:
                model_choice = (await ui.prompt("  model> ")).strip()
                if not model_choice:
                    ui.print_system_message(
                        f"{agent_label} model selection cancelled. "
                        f"Current: `{current_for_agent}`"
                    )
                    return

                idx = int(model_choice) - 1
                if 0 <= idx < len(models):
                    selected_model = models[idx]
                    provider_name, model_name = LLMProviderFactory.parse_model_name(
                        selected_model
                    )

                    if is_main:
                        old_model = current_main
                        # Only provider/model are written here: the agent's
                        # configured thinking effort is preserved on switch.
                        self._settings.main_agent_provider = provider_name
                        self._settings.main_agent_model = model_name
                    else:
                        old_model = current_sub
                        self._settings.sub_agent_provider = provider_name
                        self._settings.sub_agent_model = model_name

                    # Settings-driven agent: persist the choice, then re-resolve
                    # so the pinned attributes stay untouched.
                    save_settings(self._settings)
                    self._resolve_overrides()
                    self._workflow = self._create_workflow(self._current_model)
                    ui.print_system_message(
                        f"[kader.green]{agent_label} model changed from "
                        f"`{old_model}` to `{selected_model}`[/kader.green]"
                    )
                else:
                    ui.print_raw("  [kader.red]✗[/kader.red] Invalid selection.")
            except (ValueError, EOFError, KeyboardInterrupt):
                ui.print_system_message(
                    f"{agent_label} model selection cancelled. "
                    f"Current: `{current_for_agent}`"
                )

        except Exception as e:
            ui.print_raw(f"  [kader.red]✗[/kader.red] Error fetching models: {e}")

    # ── Sessions ─────────────────────────────────────────────────────

    async def _handle_list_sessions(self) -> None:
        """List all saved sessions and let user choose one to load."""
        ui = self.ui
        lock_file = self._sessions_metadata.lock_file

        try:
            if not lock_file.exists():
                await self._update_sessions_metadata()

            metadata = json.loads(lock_file.read_text(encoding="utf-8"))

            if not metadata:
                ui.print_raw(
                    "  [dim]No saved sessions found. "
                    "Start a conversation to create one.[/dim]"
                )
                return

            options = []
            sorted_sessions = sorted(
                metadata.items(),
                key=lambda x: x[1].get("creation-date", ""),
                reverse=True,
            )
            for session_id, data in sorted_sessions:
                title = data.get("session-title")
                if not title:
                    title = session_id
                created = data.get("update-date", "")[:10]
                options.append((session_id, f"{title} ({created})"))

            selected_id = await ui.choice(
                message="  Choose a session to load:",
                options=options,
            )

            if selected_id:
                await self._load_session_by_id(selected_id)
            else:
                ui.print_system_message("Session selection cancelled.")

        except (KeyboardInterrupt, EOFError):
            ui.print_system_message("Session selection cancelled.")
        except Exception as e:
            ui.print_raw(rf"  [kader.red]\[-][/kader.red] Error listing sessions: {e}")

    async def _load_session_by_id(self, session_id: str) -> None:
        """Load a saved session by ID."""
        ui = self.ui

        try:
            session = await self._session_manager.async_get_session(session_id)
            if not session:
                ui.print_raw(
                    rf"  [kader.red]\[-][/kader.red] Session `{session_id}` not found."
                )
                return

            messages = await self._session_manager.async_load_conversation(session_id)

            self._workflow = self._create_workflow(self._current_model, session_id)

            for msg in messages:
                self._workflow.planner.memory.add_message(msg)
                role = msg.get("role", "user")
                content = msg.get("content", "")
                if role in ["user", "assistant"] and content:
                    if role == "user":
                        ui.print_user_message(content)
                    else:
                        ui.print_assistant_message(content)

            session_title = session_id
            if self._sessions_metadata.lock_file.exists():
                try:
                    metadata = self._sessions_metadata.read_metadata()
                    session_data = metadata.get(session_id, {})
                    session_title = session_data.get("session-title") or session_id
                except Exception:
                    pass

            self._current_session_id = session_id
            self._session_title = session_title
            ui.print_system_message(
                f"[kader.green]Session loaded with {len(messages)} messages.[/kader.green]"
            )
            await self._update_sessions_metadata()
        except Exception as e:
            ui.print_raw(f"  [kader.red]✗[/kader.red] Error loading session: {e}")

    # ── Skills / special commands listings ───────────────────────────

    def _handle_skills(self) -> None:
        """Handle the /skills command to display loaded skills."""
        ui = self.ui

        try:
            from kader.tools.skills import SkillLoader

            loader = SkillLoader(self._skills_dirs())
            skills = loader.list_skills()

            if not skills:
                ui.print_raw(
                    "  [dim]No skills found in `~/.kader/skills`, `./.kader/skills`, "
                    "`~/.agents/skills` or `./.agents/skills`[/dim]"
                )
            else:
                home = Path.home()
                cwd = Path.cwd()

                def source_label(path: Path | None) -> str:
                    """Render a skill source as a short, readable path."""
                    if path is None:
                        return ""
                    try:
                        return f"~/{path.relative_to(home)}"
                    except ValueError:
                        pass
                    try:
                        return f"./{path.relative_to(cwd)}"
                    except ValueError:
                        return str(path)

                ui.print_table(
                    title="Loaded Skills",
                    columns=[
                        ("Name", {"style": "bold white"}),
                        ("Description", {"style": "dim"}),
                        ("Source", {"style": "dim"}),
                    ],
                    rows=[
                        [s.name, s.description, source_label(s.source)] for s in skills
                    ],
                )
        except Exception as e:
            ui.print_raw(f"  [kader.red]✗[/kader.red] Error loading skills: {e}")

    async def _handle_commands(self) -> None:
        """Handle the /commands command to display special commands."""
        ui = self.ui

        try:
            from kader.tools.commands import CommandLoader

            loader = CommandLoader(self._commands_dirs())
            commands = loader.list_commands()

            if not commands:
                ui.print_raw(
                    "  [dim]No special commands found in `~/.kader/commands` "
                    "or `./.kader/commands`[/dim]"
                )
                ui.print_raw(
                    "  [dim]Create a command directory with CONTENT.md to add a special command.[/dim]"
                )
            else:
                ui.print_table(
                    title="Special Commands",
                    columns=[
                        ("Command", {"style": "bold white"}),
                        ("Description", {"style": "dim"}),
                    ],
                    rows=[[f"/{cmd.name}", cmd.description] for cmd in commands],
                )
                ui.print_raw("  [dim]Usage: /<command> <task>[/dim]")
        except Exception as e:
            ui.print_raw(f"  [kader.red]✗[/kader.red] Error loading commands: {e}")

    # ── Special commands ─────────────────────────────────────────────

    def _get_special_command(self, command_input: str) -> tuple[str, str] | None:
        """Parse command input and check if it's a special command.

        Supports formats:
        - /command task
        - /command/subcommand task

        Args:
            command_input: The raw command input (e.g., "/mycommand do something")

        Returns:
            Tuple of (command_name, user_task) if it's a special command, None otherwise
        """
        if not command_input.startswith("/"):
            return None

        # Remove leading / and get the rest
        rest = command_input[1:].strip()

        # Determine the full command name (including sub-command)
        # Format: command/subcommand task or command task
        if " " in rest:
            # Has space: command task or command/subcommand task
            cmd_with_sub = rest.split()[0]
        elif "/" in rest:
            # Has slash but no space: command/subcommand
            cmd_with_sub = rest
        else:
            # Just command name
            cmd_with_sub = rest

        # Parse command name and user task
        if "/" in cmd_with_sub:
            cmd_parts = cmd_with_sub.split("/", 1)
            command_name = cmd_parts[0]
            remaining = cmd_parts[1] if len(cmd_parts) > 1 else ""

            if remaining:
                task_parts = remaining.split(maxsplit=1)
                user_task = task_parts[1] if len(task_parts) > 1 else ""
            else:
                user_task = ""
        else:
            parts = rest.split(maxsplit=1)
            command_name = parts[0] if parts else ""
            user_task = parts[1] if len(parts) > 1 else ""

        if not command_name:
            return None

        try:
            from kader.tools.commands import CommandLoader

            loader = CommandLoader(self._commands_dirs())

            # Try to load with full command name (including sub-command)
            full_command_name = cmd_with_sub if "/" in cmd_with_sub else command_name
            command = loader.load_command(full_command_name)
            if command:
                return (full_command_name, user_task)

            # Also try without sub-command part for top-level commands
            if "/" in full_command_name:
                top_level = full_command_name.split("/")[0]
                command = loader.load_command(top_level)
                if command:
                    return (full_command_name, user_task)
        except Exception:
            pass

        return None

    async def _handle_special_command(
        self, command_name: str, user_task: str, full_input: str
    ) -> None:
        """Handle a special command by executing it via AgentTool.

        Args:
            command_name: The name of the special command
            user_task: The task to execute
            full_input: The full original input for display
        """
        ui = self.ui

        if self._is_processing:
            ui.print_raw(
                r"  [kader.yellow]\[!][/kader.yellow] "
                "Please wait for the current response..."
            )
            return

        self._is_processing = True
        ui.print_user_message(full_input)

        try:
            from kader.tools import AgentTool
            from kader.tools.commands import CommandLoader

            loader = CommandLoader(self._commands_dirs())
            command = loader.load_command(command_name)

            if not command:
                ui.print_raw(
                    rf"  [kader.red]\[-][/kader.red] Command `{command_name}` not found."
                )
                return

            ui.start_spinner()

            callbacks = [self._subagent_tracker] if self._subagent_tracker else []

            agent_tool = AgentTool(
                name=command_name,
                description=command.description,
                provider=self._workflow.planner.provider,
                model_name=self._workflow.planner.provider.model,
                interrupt_before_tool=self.interrupt_before_tool,
                tool_confirmation_callback=ui.confirm_tool,
                direct_execution_callback=ui.direct_execution,
                tool_execution_result_callback=ui.tool_execution_result,
                custom_system_prompt=command.content,
                callbacks=callbacks,
                # Commands have no YAML of their own: they follow the
                # harness/settings budgets.
                max_turns=self.max_turns,
                max_tool_calls=self.max_tool_calls,
            )

            result = await agent_tool.aexecute(
                task=user_task or "Execute the command with no specific task",
                context="",
            )

            ui.stop_spinner()

            if result:
                ui.print_assistant_message(
                    result,
                    model_name=self._workflow.planner.provider.model,
                    usage_cost=self._workflow.planner.provider.total_cost.total_cost,
                    session_title=self._session_title,
                )
            else:
                ui.print_raw(
                    r"  [kader.yellow]\[!][/kader.yellow] Command completed with no output."
                )

        except Exception as e:
            ui.stop_spinner()
            ui.print_raw(
                rf"  [kader.red]\[-] Error executing command `{command_name}`:[/kader.red] {e}"
            )

        finally:
            self._is_processing = False

    # ── Terminal passthrough ─────────────────────────────────────────

    async def _handle_terminal_command(self, command: str) -> None:
        """Handle terminal commands starting with !."""
        ui = self.ui
        cmd = command.strip()
        if not cmd:
            return

        ui.print_raw(f"\n  [kader.orange]\\[>] Executing:[/kader.orange] `{cmd}`")

        try:
            output = await self._run_terminal_command_direct(cmd)

            if not output:
                output = "Command executed successfully with no output."

            ui.print_raw()
            ui.print_panel(
                title="[kader.orange]Terminal Output[/kader.orange]",
                body=output,
                border_style="dark_orange",
            )

        except Exception as e:
            ui.print_raw(rf"  [kader.red]\[-][/kader.red] Error executing command: {e}")

    async def _run_terminal_command_direct(self, command: str) -> str:
        """Run a terminal command directly without PTY."""
        try:
            process = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            stdout, _ = await process.communicate()

            output = stdout.decode("utf-8", errors="replace").strip()
            return output
        except Exception as e:
            return f"Error: {str(e)}"

    # ── Cost ─────────────────────────────────────────────────────────

    def _handle_cost(self) -> None:
        """Display LLM usage costs."""
        ui = self.ui

        try:
            cost = self._workflow.planner.provider.total_cost
            usage = self._workflow.planner.provider.total_usage
            model = self._workflow.planner.provider.model

            ui.print_table(
                title=f"Usage Costs — {model}",
                columns=[
                    ("Metric", {"style": "white"}),
                    ("Value", {"justify": "right", "style": "bold"}),
                ],
                rows=[
                    ["Input Cost", f"${cost.input_cost:.6f}"],
                    ["Output Cost", f"${cost.output_cost:.6f}"],
                    [
                        "[bold]Total Cost[/bold]",
                        f"[kader.green]${cost.total_cost:.6f}[/kader.green]",
                    ],
                    ["", ""],
                    ["Prompt Tokens", f"{usage.prompt_tokens:,}"],
                    ["Completion Tokens", f"{usage.completion_tokens:,}"],
                    [
                        "[bold]Total Tokens[/bold]",
                        f"[bold]{usage.total_tokens:,}[/bold]",
                    ],
                ],
            )

            if cost.total_cost == 0.0:
                ui.print_raw("  [dim]ℹ Ollama runs locally — no API costs.[/dim]")
        except Exception as e:
            ui.print_raw(f"  [kader.red]✗[/kader.red] Error getting costs: {e}")

    # ── Settings / updates ───────────────────────────────────────────

    def _refresh_settings(self) -> None:
        """Reload settings, re-resolve overrides and recreate workflow."""
        self._settings = load_settings()
        self._resolve_overrides()
        self._workflow = self._create_workflow(self._current_model)

    def _check_for_updates(self) -> None:
        """Check for package updates in background thread."""
        try:
            from urllib.request import urlopen

            current_version = get_version("kader")
            url = "https://pypi.org/pypi/kader/json"
            with urlopen(url, timeout=10) as response:
                data = response.read()
                latest_version = data.split(b'"version":"')[1].split(b'"')[0].decode()
                is_outdated = latest_version != current_version

            if is_outdated:
                self._update_info = latest_version
        except Exception:
            pass

    def _show_update_notification(self) -> None:
        """Show update notification if available."""
        if not self._update_info:
            return
        try:
            current = get_version("kader")
            self.ui.print_raw(
                rf"  [kader.yellow]\[^] Update available! "
                f"v{current} -> v{self._update_info} — "
                f"Run: uv tool upgrade kader[/kader.yellow]"
            )
        except Exception:
            pass

    # ── Introspection ────────────────────────────────────────────────

    @property
    def workflow(self) -> Any:
        """Return the active planner/executor workflow."""
        return self._workflow

    @property
    def session_id(self) -> str | None:
        """Return the current session id."""
        return self._current_session_id


__all__ = ["BaseHarness"]

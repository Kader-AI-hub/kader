"""Kader CLI - Modern AI Coding CLI with Rich.

A Rich-based interactive CLI for the Kader AI coding agent. Uses Rich for
beautiful terminal output and prompt_toolkit for async input handling.

This module is the *terminal* harness: it implements the
:class:`kader.harness.ui.HarnessUI` contract with Rich + prompt_toolkit and
builds on :class:`kader.harness.base.BaseHarness`, which owns settings,
sessions, the workflow and the conversation loop.
"""

import asyncio
import json
import os
import subprocess
import sys
import warnings
from html import escape
from importlib.metadata import version as get_version
from typing import Any, Optional, Sequence

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.patch_stdout import patch_stdout
from prompt_toolkit.shortcuts import choice as pt_choice
from prompt_toolkit.styles import Style
from rich import box
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

from kader.harness import (
    COMMAND_NAMES,
    COMMANDS,
    HELP_TEXT,
    KADER_THEME,
    SPECIAL_COMMANDS,
    WELCOME_BANNER,
    BaseHarness,
    ConnectCommand,
    InitializeCommand,
    RefreshCommand,
    UpdateCommand,
    migrate_settings,
)

from .callbacks import ReasoningLoggerCallback

# Suppress warnings
warnings.filterwarnings("ignore")

# Custom Rich theme matching the Kader brand (shared with every harness)
__all__ = [
    "KaderApp",
    "main",
    "enter_fullscreen",
    "exit_fullscreen",
    "format_plan_display",
]

_PT_CHOICE_STYLE = Style.from_dict(
    {
        "selected": "reverse",
        "radio-selected": "reverse",
        "radio-checked": "reverse",
        "selected-option": "reverse",
        "pointer": "reverse",
    }
)


def enter_fullscreen() -> None:
    """Clear screen and hide cursor for fullscreen CLI mode."""
    sys.stdout.write("\033[2J\033[H\033[?25l")
    sys.stdout.flush()


def exit_fullscreen() -> None:
    """Restore terminal: clear screen and show cursor."""
    sys.stdout.write("\033[2J\033[H\033[?25h")
    sys.stdout.flush()


def format_plan_display(items: list[dict]) -> None:
    """Format and print todo items as a readable Plan with colored status icons."""
    status_styles = {
        "completed": ("[x]", "green"),
        "in-progress": ("[-]", "yellow"),
        "not-started": ("[ ]", "dim white"),
    }
    console = Console(theme=KADER_THEME)
    for item in items:
        status = item.get("status", "not-started")
        icon, style = status_styles.get(status, ("[ ]", "dim white"))
        task = item.get("task", "")
        console.print(f"  [{style}]{icon}[/{style}] {task}")


class KaderApp(BaseHarness):
    """Main Kader CLI application using Rich.

    Terminal harness: implements :class:`kader.harness.ui.HarnessUI` with Rich
    and prompt_toolkit on top of :class:`kader.harness.base.BaseHarness`.
    """

    name = "kader_cli"
    executor_names = ["executor"]
    valid_agent_ids = {"kader_cli", "kader_cli_planner"}
    # The interactive CLI always persists sessions; it takes
    # interrupt_before_tool from settings.json (default: true).
    use_persistence = True

    def __init__(self, session_id: str | None = None) -> None:
        self.console = Console(theme=KADER_THEME)

        # Spinner state for Live display
        self._spinner_live: Optional[Live] = None

        # Subagent tracking state for UI context
        self._subagent_depth: int = 0
        self._subagent_stack: list[str] = []

        # CLI-only reasoning/thinking logger; attached to the workflow in
        # _create_workflow so other harnesses are unaffected.
        self._reasoning_logger: ReasoningLoggerCallback | None = None

        # This harness is its own UI implementation
        self.ui = self

        super().__init__(session_id)

        # Prompt session for input with autocomplete
        command_completer = WordCompleter(
            COMMAND_NAMES,
            ignore_case=True,
            sentence=True,
        )
        self._prompt_session: PromptSession = PromptSession(
            completer=command_completer,
            complete_while_typing=True,
        )

    # ── Workflow construction ───────────────────────────────────────

    def _create_workflow(self, model_name: str, session_id: str | None = None) -> Any:
        """Build the workflow and attach the CLI-only reasoning logger.

        Args:
            model_name: Planner model string.
            session_id: Optional session to resume.

        Returns:
            The workflow built by :meth:`BaseHarness._create_workflow`.
        """
        workflow = super()._create_workflow(model_name, session_id)

        self._reasoning_logger = ReasoningLoggerCallback(
            on_reasoning=self._emit_reasoning
        )
        # The planner and every AgentTool are constructed with this same list
        # (all of them do `callbacks or []` on a non-empty list, because the
        # base workflow always holds the subagent tracker), so appending here
        # covers the planner, the executor and every sub-agent. The explicit
        # planner append keeps it correct even if that stops being true.
        workflow.callbacks.append(self._reasoning_logger)
        if workflow.planner.callbacks is not workflow.callbacks:
            workflow.planner.callbacks.append(self._reasoning_logger)

        return workflow

    def _emit_reasoning(self, header: str, body: str) -> None:
        """Render reasoning output as a TUI panel (agent thread).

        The header (model, reasoning effort) becomes the panel title
        prefixed with ``reasoning ·``; the reasoning text renders
        dim-green inside so it stays visually secondary to the answer.
        :class:`rich.text.Text` is used throughout so reasoning text
        containing ``[brackets]`` is never parsed as Rich markup, and the
        spinner is paused for the duration so the ``Live`` display stays
        intact.

        Args:
            header: One-line label (model, reasoning effort).
            body: The reasoning/thinking text (may be empty).
        """
        spinner_active = self._spinner_live is not None
        self.stop_spinner()

        # "[reasoning] planner · gpt-6 · thinking: high" →
        # "reasoning · planner · gpt-6 · thinking: high"
        label = header.removeprefix("[reasoning] ")
        title = Text(f"reasoning · {label}", style="green")

        if body:
            panel = Panel(
                Text(body, style="dim green"),
                title=title,
                border_style="dim green",
                padding=(0, 1),
                box=box.ROUNDED,
                safe_box=False,
            )
            self.console.print(panel)
        else:
            # Nothing to show beyond the label (only_when_reasoning=False)
            self.console.print(title)

        if spinner_active:
            self.start_spinner()

    # ── HarnessUI: output ───────────────────────────────────────────

    def print_raw(self, *args: Any, **kwargs: Any) -> None:
        """Print a raw value through the Rich console."""
        self.console.print(*args, **kwargs)

    def print_user_message(self, message: str) -> None:
        """Display a user message."""
        self.console.print()
        self.console.print(
            Panel(
                Markdown(message),
                title=r"[kader.user]\[>] You[/kader.user]",
                border_style="magenta",
                padding=(0, 1),
                box=box.ROUNDED,
                safe_box=False,
            )
        )

    def print_assistant_message(
        self,
        message: str,
        model_name: str | None = None,
        usage_cost: float | None = None,
        session_title: str | None = None,
    ) -> None:
        """Display an assistant message."""
        subtitle_parts = []
        if session_title:
            subtitle_parts.append(f"[yellow]{session_title}[/yellow]")
        if model_name:
            subtitle_parts.append(f"[dim]{model_name}[/dim]")
        if usage_cost is not None:
            subtitle_parts.append(f"[kader.green]${usage_cost:.6f}[/kader.green]")
        subtitle = " · ".join(subtitle_parts) if subtitle_parts else None

        self.console.print()
        self.console.print(
            Panel(
                Markdown(message),
                title=r"[kader.assistant]\[=] Kader[/kader.assistant]",
                subtitle=subtitle,
                border_style="cyan",
                padding=(0, 1),
                box=box.ROUNDED,
                safe_box=False,
            )
        )

    def print_system_message(self, message: str, style: str = "kader.info") -> None:
        """Display a system/info message."""
        self.console.print(rf"  [{style}]\[>][/{style}] {message}")

    def print_panel(self, title: str, body: str, border_style: str = "cyan") -> None:
        """Display a titled block of text."""
        self.console.print(
            Panel(
                body,
                title=title,
                border_style=border_style,
                padding=(0, 1),
                box=box.ROUNDED,
                safe_box=False,
            )
        )

    def print_table(
        self,
        title: str,
        columns: Sequence[tuple[str, dict[str, Any]]],
        rows: Sequence[Sequence[str]],
    ) -> None:
        """Display a Rich table."""
        table = Table(
            title=f"[kader.cyan]{title}[/kader.cyan]",
            border_style="cyan",
            show_header=True,
            header_style="bold cyan",
            padding=(0, 1),
        )
        for header, style in columns:
            table.add_column(header, **style)
        for row in rows:
            table.add_row(*row)

        self.console.print()
        self.console.print(table)

    def clear(self) -> None:
        """Clear the terminal."""
        self.console.clear()

    # ── HarnessUI: progress ──────────────────────────────────────────

    def start_spinner(self) -> None:
        """Start the thinking spinner with subagent context awareness."""
        if self._spinner_live is None:
            if self._subagent_depth > 0 and self._subagent_stack:
                current_subagent = self._subagent_stack[-1]
                text = f"[kader.cyan] {current_subagent.title()} is working...[/]"
            else:
                text = "[kader.yellow] Kader is thinking...[/]"
            spinner = Spinner("dots", text=text)
            self._spinner_live = Live(
                spinner, console=self.console, transient=True, refresh_per_second=10
            )
            self._spinner_live.start()

    def stop_spinner(self) -> None:
        """Stop the thinking spinner."""
        if self._spinner_live is not None:
            self._spinner_live.stop()
            self._spinner_live = None

    # ── HarnessUI: agent-thread callbacks ────────────────────────────

    def direct_execution(
        self, message: str, tool_name: str, tool_args: dict | None = None
    ) -> None:
        """Callback for direct execution tools - called from agent thread."""
        self.stop_spinner()
        if self._subagent_depth > 0 and self._subagent_stack:
            subagent = self._subagent_stack[-1]
            self.console.print(
                f"  [kader.cyan]⚡ [{subagent}] {tool_name}:[/kader.cyan] {message}"
            )
        else:
            self.console.print(f"  [kader.cyan]⚡ {tool_name}:[/kader.cyan] {message}")

        if tool_args:
            self.display_tool_content(tool_name, tool_args)

        self.start_spinner()

    def display_tool_content(self, tool_name: str, tool_args: dict) -> None:
        """Display content for write_file and edit_file tools with toggle capability."""
        if tool_name == "write_file" and "content" in tool_args:
            content = tool_args["content"]
            path = tool_args.get("path", "write_file")
            self._show_content_nonblocking(content, path, "write_file")

        elif (
            tool_name == "edit_file"
            and "old_string" in tool_args
            and "new_string" in tool_args
        ):
            old_string = tool_args["old_string"]
            new_string = tool_args["new_string"]
            path = tool_args.get("path", "edit_file")
            self._show_edit_diff_nonblocking(old_string, new_string, path)

    def _show_content_nonblocking(
        self, content: str, path: str, title: str, max_lines: int = 20
    ) -> None:
        """Show content without blocking - partial view by default."""
        lines = content.split("\n")

        if len(lines) <= max_lines:
            display_content = content
        else:
            display_content = "\n".join(lines[:max_lines])

        from rich.syntax import Syntax

        lexer_name = Syntax.guess_lexer(path, code=display_content)
        display_syntax = Syntax(
            display_content, lexer_name, theme="monokai", word_wrap=True
        )

        self.console.print()
        self.console.print(
            Panel(
                display_syntax,
                title=f"[kader.orange]{title}: {path}[/kader.orange]",
                border_style="dark_orange",
                padding=(0, 1),
                box=box.ROUNDED,
                safe_box=False,
            )
        )
        self.console.print(
            f"  [dim]Showing {max_lines} lines | Total: {len(lines)} lines[/dim]"
        )

    def _show_edit_diff_nonblocking(
        self, old_string: str, new_string: str, path: str, max_lines: int = 15
    ) -> None:
        """Show edit_file changes with side-by-side view - no blocking."""
        old_lines = old_string.split("\n")
        new_lines = new_string.split("\n")

        old_display = "\n".join(old_lines[:max_lines])
        new_display = "\n".join(new_lines[:max_lines])

        if len(old_lines) > max_lines:
            old_display += f"\n... ({len(old_lines)} lines total)"
        if len(new_lines) > max_lines:
            new_display += f"\n... ({len(new_lines)} lines total)"

        from rich.syntax import Syntax

        lexer_name = Syntax.guess_lexer(path, code=new_display)
        old_syntax = Syntax(old_display, lexer_name, theme="monokai", word_wrap=True)
        new_syntax = Syntax(new_display, lexer_name, theme="monokai", word_wrap=True)

        old_panel = Panel(
            old_syntax,
            title=f"[kader.red]OLD: {path}[/kader.red]",
            border_style="red",
            padding=(0, 1),
            box=box.ROUNDED,
            safe_box=False,
        )
        new_panel = Panel(
            new_syntax,
            title=f"[kader.green]NEW: {path}[/kader.green]",
            border_style="green",
            padding=(0, 1),
            box=box.ROUNDED,
            safe_box=False,
        )

        self.console.print()
        self.console.print(old_panel)
        self.console.print(new_panel)
        self.console.print(
            f"  [dim]Showing {max_lines} lines | Old: {len(old_lines)} lines, New: {len(new_lines)} lines[/dim]"
        )

    def tool_execution_result(
        self, tool_name: str, success: bool, result: str, tool_args: dict | None = None
    ) -> None:
        """Callback for tool execution results - called from agent thread."""
        self.stop_spinner()
        prefix = ""
        if self._subagent_depth > 0 and self._subagent_stack:
            subagent = self._subagent_stack[-1]
            prefix = f"[{subagent}] "
        if success:
            self.console.print(
                rf"  [kader.green]\[+] {prefix}{tool_name}[/kader.green] completed successfully"
            )
            if tool_name == "todo_tool" and result:
                try:
                    items = json.loads(result)
                    if items:
                        self.console.print("")
                        self.console.print("[bold] Plan:[/bold]")
                        format_plan_display(items)
                except (json.JSONDecodeError, TypeError):
                    pass
        else:
            error_preview = result[:100] + "..." if len(result) > 100 else result
            self.console.print(
                rf"  [kader.red]\[-] {prefix}{tool_name}[/kader.red] failed: {error_preview}"
            )
        self.start_spinner()

    def command_output(self, output: str) -> None:
        """Callback for streaming command output - called from agent thread."""
        self.console.print(output, end="")

    def command_input(self) -> str | None:
        """Callback for getting user input during command execution."""
        self.stop_spinner()
        self.console.print()
        self.console.print(
            r"[kader.yellow]\[?] Command needs input:[/kader.yellow] ",
            end="",
        )
        try:
            user_input = input().strip()
        except (EOFError, KeyboardInterrupt):
            user_input = None
        self.start_spinner()
        return user_input

    def confirm_tool(self, message: str) -> tuple[bool, Optional[str]]:
        """Callback for tool confirmation - called from agent thread.

        Prompts the user directly via synchronous input since this runs
        in the agent thread while the main loop is blocked on chat input.
        Shows subagent context when running inside an executor/subagent.
        """
        self.stop_spinner()
        self.console.print()

        if self._subagent_depth > 0 and self._subagent_stack:
            current_subagent = self._subagent_stack[-1]
            self.console.print(
                Panel(
                    message,
                    title=(
                        f"[kader.cyan][^^] {current_subagent.title()}"
                        r" — Tool Confirmation[/kader.cyan]"
                    ),
                    border_style="cyan",
                    padding=(0, 1),
                    box=box.ROUNDED,
                    safe_box=False,
                )
            )
        else:
            self.console.print(
                Panel(
                    message,
                    title=r"[kader.yellow]\[?] Tool Confirmation[/kader.yellow]",
                    border_style="yellow",
                    padding=(0, 1),
                    box=box.ROUNDED,
                    safe_box=False,
                )
            )

        try:
            answer = pt_choice(
                message="  Approve?",
                options=[
                    ("y", "Yes - Execute tool"),
                    ("n", "No - Reject and provide reason..."),
                ],
                style=_PT_CHOICE_STYLE,
            )
        except (Exception, KeyboardInterrupt):
            answer = "n"

        if answer == "y":
            self.print_system_message(
                "[kader.green][+] Approved -- executing tool...[/kader.green]"
            )
            self.start_spinner()
            return (True, None)
        else:
            self.console.print(
                "  [kader.red][-] Rejected.[/kader.red] "
                "Please provide context for the rejection:"
            )
            self.console.print("  [kader.red]reason> [/kader.red] ", end="")
            try:
                context = input().strip()
            except (EOFError, KeyboardInterrupt):
                context = ""
            self.start_spinner()
            return (False, context or None)

    # ── HarnessUI: subagent context ──────────────────────────────────

    def subagent_start(self, agent_name: str) -> None:
        """Called when a subagent (executor/subagent) starts execution."""
        display_name = agent_name.replace("_worker", "")
        self._subagent_stack.append(display_name)
        self._subagent_depth += 1
        self.stop_spinner()
        self.console.print()
        self.console.print(
            Panel(
                f"Entering subagent mode — "
                f"actions are now executed by [bold]{display_name.title()}[/bold]",
                title=f"[kader.cyan][^^] {display_name.title()} Started[/kader.cyan]",
                border_style="cyan",
                padding=(0, 1),
                box=box.ROUNDED,
                safe_box=False,
            )
        )
        self.start_spinner()

    def subagent_end(self, agent_name: str) -> None:
        """Called when a subagent (executor/subagent) finishes execution."""
        display_name = agent_name.replace("_worker", "")
        self.stop_spinner()
        self.console.print(
            rf"  [kader.green]\[✓][/kader.green] {display_name.title()} finished"
        )
        if self._subagent_stack:
            self._subagent_stack.pop()
        self._subagent_depth = max(0, self._subagent_depth - 1)
        self.start_spinner()

    # ── HarnessUI: harness-loop input ────────────────────────────────

    def can_ask(self) -> bool:
        """Whether someone is at the terminal to answer."""
        return sys.stdin is not None and sys.stdin.isatty()

    async def choice(
        self,
        message: str,
        options: Sequence[tuple[str, str]],
    ) -> str | None:
        """Ask the user to pick one option (arrow-key menu)."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: pt_choice(
                message=message,
                options=list(options),
                style=_PT_CHOICE_STYLE,
            ),
        )

    async def prompt(self, text: str) -> str:
        """Read a line of input using the autocomplete prompt session."""
        return await self._prompt_session.prompt_async(
            HTML(f"<ansicyan>{escape(text)}</ansicyan>")
        )

    # ── Command handlers ─────────────────────────────────────────────

    def _get_command_suggestions(self, cmd: str) -> list[str]:
        """Get list of commands that start with the given input."""
        if not cmd.startswith("/"):
            cmd = "/" + cmd
        return [c for c in COMMAND_NAMES if c.startswith(cmd.lower())]

    async def _handle_command(self, command: str) -> None:
        """Handle CLI commands."""
        cmd = command.lower().strip()

        if cmd == "/help":
            self.console.print()
            self.console.print(Markdown(HELP_TEXT))

        elif cmd == "/connect":
            connect_cmd = ConnectCommand(self)
            await connect_cmd.execute()

        elif cmd == "/models":
            await self._handle_models()

        elif cmd == "/clear":
            self._workflow.planner.memory.clear()
            self._workflow.planner.provider.reset_tracking()
            self._current_session_id = self._workflow.session_id
            self._session_title = None
            self.clear()
            self._print_welcome()
            self.print_system_message("Conversation cleared!", "kader.green")
            await self._update_sessions_metadata()

        elif cmd == "/sessions":
            await self._handle_list_sessions()

        elif cmd == "/skills":
            self._handle_skills()

        elif cmd == "/commands":
            await self._handle_commands()

        elif cmd == "/cost":
            self._handle_cost()

        elif cmd == "/init":
            init_cmd = InitializeCommand(self)
            await init_cmd.execute()

        elif cmd == "/refresh":
            refresh_cmd = RefreshCommand(self)
            await refresh_cmd.execute()

        elif cmd == "/update":
            update_cmd = UpdateCommand(self)
            await update_cmd.execute()
            return

        elif cmd == "/exit":
            self._running = False
            self.console.print("  [kader.muted]Goodbye! [!][/kader.muted]")

        else:
            special_cmd = self._get_special_command(command)
            if special_cmd:
                command_name, user_task = special_cmd
                await self._handle_special_command(command_name, user_task, command)
                return

            partial = cmd.lstrip("/")
            suggestions = self._get_command_suggestions(partial)

            # Filter: if exactly 1 suggestion and it's a sub-command (contains / after the command name),
            # don't auto-complete - show all options instead to avoid infinite loops
            # We check if suggestion has pattern like /command/subcommand (2+ slashes)
            if len(suggestions) == 1:
                # Count slashes - if more than 1, it's a sub-command
                slash_count = suggestions[0].count("/")
                if slash_count >= 2:
                    # Don't auto-complete to sub-commands directly
                    suggestions = []

            if len(suggestions) == 1:
                self.console.print(
                    rf"  [kader.cyan]→[/kader.cyan] Auto-completing to `{suggestions[0]}`"
                )
                await self._handle_command(suggestions[0])
            elif len(suggestions) > 1:
                all_cmds = COMMANDS + SPECIAL_COMMANDS
                cmd_map = {c.name: c.description for c in all_cmds}

                self.print_table(
                    title="Available Commands",
                    columns=[
                        ("Command", {"style": "bold white"}),
                        ("Description", {"style": "dim"}),
                    ],
                    rows=[[sugg, cmd_map.get(sugg, "")] for sugg in suggestions],
                )
                self.console.print(
                    rf"  [kader.yellow]\[!][/kader.yellow] Did you mean: `{command}`? "
                    "Type the full command to execute."
                )
            else:
                self.console.print(
                    rf"  [kader.red]\[-][/kader.red] Unknown command: `{command}` "
                    "— Type `/help` to see available commands, or `/commands` for special commands."
                )

    # ── Welcome banner ───────────────────────────────────────────────

    def _print_welcome(self) -> None:
        """Print the welcome banner."""
        try:
            version = get_version("kader")
        except Exception:
            version = "?"

        cwd = os.getcwd()
        git_info = ""
        try:
            result = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=2,
            )
            if result.returncode == 0:
                branch = result.stdout.strip()
                if branch:
                    git_info = f" · {branch}"
        except (subprocess.SubprocessError, FileNotFoundError, TimeoutError):
            pass

        self.console.print(WELCOME_BANNER)
        self.console.print(
            f"  [dim]v{version} · "
            f"Model: {self._current_model} · "
            f"Type /help for commands[/dim]\n"
        )
        self.console.print(f"  [dim]{cwd}{git_info}[/dim]")

    # ── Main loop ────────────────────────────────────────────────────

    def _get_prompt_text(self) -> HTML:
        """Get the styled prompt text."""
        return HTML("<ansimagenta><b>[>] </b></ansimagenta>")

    async def _run_async(self) -> None:
        """Async main loop."""
        self._check_for_updates()
        self._print_welcome()
        self._show_update_notification()

        await self._update_sessions_metadata()

        if self._initial_session_id:
            await self._load_session_by_id(self._initial_session_id)

        while self._running:
            try:
                # Normal input
                with patch_stdout():
                    user_input = await self._prompt_session.prompt_async(
                        self._get_prompt_text()
                    )

                user_input = user_input.strip()
                if not user_input:
                    continue

                # Route input
                if user_input.startswith("/"):
                    await self._handle_command(user_input)
                elif user_input.startswith("!"):
                    await self._handle_terminal_command(user_input[1:])
                else:
                    await self._handle_chat(user_input)

            except KeyboardInterrupt:
                self.console.print(
                    "\n  [dim]Press Ctrl+C again to exit, or type /exit[/dim]"
                )
                try:
                    with patch_stdout():
                        await self._prompt_session.prompt_async(self._get_prompt_text())
                except (KeyboardInterrupt, EOFError):
                    self._running = False
                    self.console.print("  [kader.muted]Goodbye! 👋[/kader.muted]")

            except EOFError:
                self._running = False
                self.console.print("  [kader.muted]Goodbye! 👋[/kader.muted]")

    def run(self) -> None:
        """Run the Kader CLI application."""
        from kader.tools.background_tasks import reap_all_background_tasks
        from kader.tools.exec_commands import CommandExecutorTool

        enter_fullscreen()
        try:
            asyncio.run(self._run_async())
        except KeyboardInterrupt:
            self.console.print("\n  [kader.muted]Goodbye! 👋[/kader.muted]")
        finally:
            self.stop_spinner()
            CommandExecutorTool.clear_callbacks()
            reaped = reap_all_background_tasks()
            exit_fullscreen()
            # Printed after exit_fullscreen() so the screen clear cannot wipe it.
            if reaped:
                self.console.print(
                    f"  [kader.muted]Stopped {len(reaped)} background task(s) "
                    "on exit.[/kader.muted]"
                )

    # ── Back-compat aliases (pre-harness private method names) ───────

    _print_user_message = print_user_message
    _print_assistant_message = print_assistant_message
    _print_system_message = print_system_message
    _start_spinner = start_spinner
    _stop_spinner = stop_spinner
    _display_tool_content = display_tool_content
    _tool_confirmation_callback = confirm_tool
    _direct_execution_callback = direct_execution
    _tool_execution_result_callback = tool_execution_result
    _command_output_callback = command_output
    _command_input_callback = command_input
    _on_subagent_start = subagent_start
    _on_subagent_end = subagent_end


def main() -> None:
    """Run the Kader CLI application."""
    settings = migrate_settings()
    if settings.auto_update:
        subprocess.run(["uv", "tool", "upgrade", "kader"], capture_output=True)

    app = KaderApp()
    app.run()


if __name__ == "__main__":
    main()

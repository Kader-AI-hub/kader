"""Kader CLI - Typer-based command-line interface.

Usage:
  kader                    Launch the interactive Kader AI coding agent
  kader chat -q "..."      Send a one-shot query to the AI agent (no persistence)
  kader connect            Connect a provider or service by setting its API key
  kader doctor             Check custom tools and the packages they need
  kader init               Initialize .kader directory and generate KADER.md
  kader model              Show and switch LLM models
  kader sessions           List saved sessions and resume one
  kader sessions --resume  Resume a session by ID
  kader run --yaml FILE [QUERY]  Run a harness described by a YAML file
  kader update             Check for and install updates
  kader --version          Show the installed version
  kader --help             Show this help message
"""

import asyncio
import subprocess
import sys
from importlib.metadata import version as get_version
from pathlib import Path
from typing import Any, Optional, Sequence

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from tenacity import RetryError

from kader.config import ENV_FILE_PATH, initialize_kader_config, save_env_var
from kader.harness import (
    KADER_THEME,
    SERVICES,
    WELCOME_BANNER,
    BaseHarness,
    HarnessConfigError,
    SessionsMetadataManager,
    check_outdated,
    connect_entries,
    load_settings,
    migrate_settings,
    resolve_env_key,
    run_yaml_harness,
    save_settings,
)
from kader.harness.tools.status import check_tools
from kader.harness.tools.venv import find_uv
from kader.prompts.cli_prompts import InitCommandPrompt
from kader.providers import LLMProviderFactory
from kader.tools.agent import AgentTool

__all__ = ["app", "main", "ChatHarness", "ChatUI"]


class BannerTyper(typer.Typer):
    """Typer app that prints the Kader welcome banner before any --help output."""

    def __call__(self, *args: object, **kwargs: object) -> None:
        if "--help" in sys.argv or "-h" in sys.argv:
            console.print(WELCOME_BANNER)
            console.print()
        super().__call__(*args, **kwargs)


app = BannerTyper(
    name="kader",
    help="Kader - AI coding agent framework.",
    add_completion=False,
    context_settings={"help_option_names": ["--help", "-h"]},
)

console = Console(theme=KADER_THEME)


def _load_model_string() -> str:
    """Load the main agent model string from ~/.kader/settings.json."""
    settings = load_settings()
    return settings.get_main_model_string()


@app.callback(invoke_without_command=True)
def app_callback(
    ctx: typer.Context,
    version: bool = typer.Option(
        False,
        "--version",
        "-v",
        help="Show the installed version of Kader.",
    ),
) -> None:
    """Kader - AI coding agent framework."""
    if version:
        try:
            ver = get_version("kader")
        except Exception:
            ver = "unknown"
        console.print(f"kader {ver}")
        raise typer.Exit()

    if ctx.invoked_subcommand is None:
        from kader.harness.terminal import KaderApp

        interactive_app = KaderApp()
        interactive_app.run()


@app.command(name="init")
def init_cmd() -> None:
    """Initialize .kader directory and generate KADER.md."""
    initialize_kader_config()

    kader_dir = Path.cwd() / ".kader"

    # Step 1: Create .kader directory
    try:
        kader_dir.mkdir(exist_ok=True)
        console.print(
            f"  [kader.cyan]\u25b6[/kader.cyan] Created directory: `{kader_dir}`"
        )
    except Exception as e:
        console.print(
            f"  [kader.red]\u2717[/kader.red] Failed to create directory: {e}"
        )
        raise typer.Exit(code=1)

    # Step 2: Check if KADER.md already exists
    kader_md_path = kader_dir / "KADER.md"
    if kader_md_path.exists():
        console.print(
            f"  [kader.yellow][!][/kader.yellow] "
            f"KADER.md already exists at `{kader_md_path}`"
        )
        console.print(
            "  [kader.cyan]\u25b6[/kader.cyan] "
            "Re-generating KADER.md with updated analysis..."
        )

    # Step 3: Generate KADER.md using AgentTool
    console.print(
        "  [kader.cyan]\u25b6[/kader.cyan] Analyzing codebase and generating KADER.md..."
    )

    model_string = _load_model_string()

    try:
        provider = LLMProviderFactory.create_provider(model_string)

        prompt = InitCommandPrompt()
        task = str(prompt)

        agent_tool = AgentTool(
            name="init_agent",
            description="Agent to initialize KADER.md by analyzing codebase",
            provider=provider,
            model_name=model_string,
            interrupt_before_tool=False,
        )

        context = (
            f"Working directory: {Path.cwd()}\n"
            f"Target file: {kader_md_path}\n"
            f"Use filesystem tools to explore the codebase "
            f"and create the KADER.md file."
        )

        result = asyncio.run(agent_tool.aexecute(task=task, context=context))

        console.print(
            f"  [kader.green]\u2713[/kader.green] "
            f"Successfully created KADER.md at `{kader_md_path}`"
        )

        preview = result[:500] + "..." if len(result) > 500 else result
        console.print(f"\n```markdown\n{preview}\n```")

    except Exception as e:
        console.print(f"  [kader.red]\u2717[/kader.red] Error generating KADER.md: {e}")
        raise typer.Exit(code=1)


@app.command(name="model")
def model_cmd(
    agent: str | None = typer.Option(
        None,
        "--agent",
        "-a",
        help="Agent type to switch models for: 'main' (orchestrator) or 'sub' (executor).",
    ),
) -> None:
    """Show and switch LLM models for an agent."""
    settings = load_settings()
    current_main = settings.get_main_model_string()
    current_sub = settings.get_sub_model_string()

    def _with_effort(model_string: str, effort: str | None) -> str:
        return (
            f"{model_string}  [dim]· thinking: {effort}[/dim]"
            if effort
            else model_string
        )

    # Step 1: Determine agent type
    if agent and agent.lower() in ("main", "sub"):
        agent_type = agent.lower()
    else:
        console.print()
        console.print(
            "  [dim]Current main agent model:[/dim] "
            f"[bold]{_with_effort(current_main, settings.main_agent.thinking_effort)}[/bold]"
        )
        console.print(
            "  [dim]Current sub agent model:[/dim]  "
            f"[bold]{_with_effort(current_sub, settings.sub_agent.thinking_effort)}[/bold]"
        )
        console.print()
        console.print("  [bold]Which agent to update?[/bold]")
        console.print("  [1] Main Agent \u2014 planner / orchestrator")
        console.print("  [2] Sub Agent \u2014 executor / worker")
        console.print()
        choice = input("  choice (1/2): ").strip()
        if choice == "2":
            agent_type = "sub"
        else:
            agent_type = "main"

    is_main = agent_type == "main"
    agent_label = "Main Agent" if is_main else "Sub Agent"
    current_for_agent = current_main if is_main else current_sub

    # Step 2: Fetch and display models
    try:
        models = LLMProviderFactory.get_flat_model_list()
        if not models:
            console.print(
                "  [kader.red]\u2717[/kader.red] No models found. "
                "Check provider configurations."
            )
            raise typer.Exit(code=1)

        table = Table(
            title=f"[kader.cyan]Available Models \u2014 {agent_label}[/kader.cyan]",
            border_style="cyan",
            show_header=True,
            header_style="bold cyan",
            padding=(0, 1),
        )
        table.add_column("#", style="dim", width=4, justify="right")
        table.add_column("Model", style="white")
        table.add_column("Status", justify="center")

        for i, model in enumerate(models, 1):
            if model == current_for_agent:
                marker = "[kader.green]\u25cf current[/kader.green]"
            else:
                marker = "[dim]available[/dim]"
            table.add_row(str(i), model, marker)

        console.print()
        console.print(table)
        console.print(
            "  [dim]Enter model number to switch, or press Enter to cancel:[/dim]"
        )

        model_choice = input("  model> ").strip()
        if not model_choice:
            console.print(
                f"  [dim]{agent_label} model selection cancelled. "
                f"Current: `{current_for_agent}`[/dim]"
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
                settings.main_agent_provider = provider_name
                settings.main_agent_model = model_name
            else:
                old_model = current_sub
                settings.sub_agent_provider = provider_name
                settings.sub_agent_model = model_name

            save_settings(settings)
            console.print(
                f"  [kader.green]\u2713[/kader.green] "
                f"{agent_label} model changed from "
                f"`{old_model}` to `{selected_model}`"
            )
        else:
            console.print("  [kader.red]\u2717[/kader.red] Invalid selection.")
            raise typer.Exit(code=1)

    except ValueError:
        console.print(
            f"  [dim]{agent_label} model selection cancelled. "
            f"Current: `{current_for_agent}`[/dim]"
        )
    except (EOFError, KeyboardInterrupt):
        console.print()
        console.print(
            f"  [dim]{agent_label} model selection cancelled. "
            f"Current: `{current_for_agent}`[/dim]"
        )
    except Exception as e:
        console.print(f"  [kader.red]\u2717[/kader.red] Error fetching models: {e}")
        raise typer.Exit(code=1)


@app.command(name="update")
def update_cmd() -> None:
    """Check for updates and update Kader if a newer version is available."""
    try:
        current_version = get_version("kader")
    except Exception:
        current_version = "unknown"

    is_outdated, latest_version = check_outdated("kader", current_version)

    if is_outdated:
        console.print(
            f"  [kader.yellow]Updating Kader from v{current_version} "
            f"to v{latest_version}...[/kader.yellow]"
        )
        result = subprocess.run(["uv", "tool", "upgrade", "kader"], capture_output=True)
        if result.returncode == 0:
            console.print(
                f"  [kader.green]\u2713[/kader.green] Updated to v{latest_version}"
            )
        else:
            console.print(
                "  [kader.red]\u2717[/kader.red] Update failed.\n"
                "  Try running: uv tool upgrade kader"
            )
            raise typer.Exit(code=1)
    else:
        console.print(
            f"  [kader.green]\u2713[/kader.green] "
            f"You are running the latest version v{current_version}"
        )


class ChatUI:
    """Minimal console UI for one-shot ``kader chat`` runs.

    Implements :class:`kader.harness.ui.HarnessUI` without a spinner or
    interactive menus: confirmation happens on stdin and everything else is
    printed to the console.
    """

    def __init__(self, console: Console) -> None:
        self.console = console

    # ── Output ───────────────────────────────────────────────────────

    def print_raw(self, *args: Any, **kwargs: Any) -> None:
        """Print a raw value through the Rich console."""
        self.console.print(*args, **kwargs)

    def print_user_message(self, message: str) -> None:
        """Echo the query being processed."""
        self.console.print(
            f"  [kader.cyan]\u25b6[/kader.cyan] Processing: {message[:100]}..."
        )

    def print_assistant_message(
        self,
        message: str,
        model_name: str | None = None,
        usage_cost: float | None = None,
        session_title: str | None = None,
    ) -> None:
        """Display the final assistant response."""
        self.console.print()
        self.console.print(
            Panel(
                Markdown(message),
                title="[kader.assistant]Kader[/kader.assistant]",
                border_style="cyan",
                padding=(0, 1),
            )
        )

    def print_system_message(self, message: str, style: str = "kader.info") -> None:
        """Display a system/info message."""
        self.console.print(rf"  [{style}]\[>][/{style}] {message}")

    def print_panel(self, title: str, body: str, border_style: str = "cyan") -> None:
        """Display a titled block of text."""
        self.console.print(
            Panel(body, title=title, border_style=border_style, padding=(0, 1))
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
        """Clear the console."""
        self.console.clear()

    # ── Progress (no spinner in one-shot mode) ───────────────────────

    def start_spinner(self) -> None:
        """No-op: one-shot runs do not show a spinner."""

    def stop_spinner(self) -> None:
        """No-op: one-shot runs do not show a spinner."""

    # ── Agent-thread callbacks ───────────────────────────────────────

    def confirm_tool(self, message: str) -> tuple[bool, Optional[str]]:
        """Prompt user for tool approval via stdin."""
        self.console.print()
        self.console.print(
            Panel(
                message,
                title="[kader.yellow]Tool Confirmation[/kader.yellow]",
                border_style="yellow",
                padding=(0, 1),
            )
        )
        try:
            answer = input("  Approve? (y/n): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return (False, None)
        if answer in ("y", "yes"):
            self.console.print("  [kader.green]\u2713[/kader.green] Approved")
            return (True, None)
        else:
            try:
                reason = input("  Reason for rejection: ").strip()
            except (EOFError, KeyboardInterrupt):
                reason = ""
            return (False, reason or None)

    def direct_execution(
        self, message: str, tool_name: str, tool_args: dict | None = None
    ) -> None:
        """Announce a direct tool execution."""
        self.console.print(f"  [kader.cyan]\u26a1 {tool_name}:[/kader.cyan] {message}")

    def tool_execution_result(
        self, tool_name: str, success: bool, result: str, tool_args: dict | None = None
    ) -> None:
        """Report the outcome of a tool execution."""
        if success:
            self.console.print(
                f"  [kader.green]\u2713[/kader.green] {tool_name} completed"
            )
        else:
            preview = result[:200] + "..." if len(result) > 200 else result
            self.console.print(
                f"  [kader.red]\u2717[/kader.red] {tool_name} failed: {preview}"
            )

    def display_tool_content(self, tool_name: str, tool_args: dict) -> None:
        """No-op: one-shot runs do not preview file payloads."""

    def command_output(self, output: str) -> None:
        """Stream output produced by a running shell command."""
        self.console.print(output, end="")

    def command_input(self) -> str | None:
        """Collect input requested by a running shell command."""
        try:
            return input().strip()
        except (EOFError, KeyboardInterrupt):
            return None

    def subagent_start(self, agent_name: str) -> None:
        """Notify that a subagent/executor started."""
        self.console.print(f"  [kader.cyan]\u25b8 {agent_name}[/kader.cyan] started")

    def subagent_end(self, agent_name: str) -> None:
        """Notify that a subagent/executor finished."""
        self.console.print(f"  [kader.green]\u2713[/kader.green] {agent_name} finished")

    # ── Harness-loop input ───────────────────────────────────────────

    def can_ask(self) -> bool:
        """Whether someone can answer an ``ask_user`` question."""
        return sys.stdin is not None and sys.stdin.isatty()

    async def choice(
        self, message: str, options: Sequence[tuple[str, str]]
    ) -> str | None:
        """Not used in one-shot mode."""
        return None

    async def prompt(self, text: str) -> str:
        """Read a line from stdin."""
        try:
            return input(text)
        except (EOFError, KeyboardInterrupt):
            return ""


class ChatHarness(BaseHarness):
    """One-shot harness used by ``kader chat`` (no session persistence)."""

    name = "kader_chat"
    use_persistence = False
    interrupt_before_tool = True
    valid_agent_ids: set[str] = set()

    def __init__(self, ui: ChatUI) -> None:
        self.ui = ui
        super().__init__()


@app.command(name="chat")
def chat_cmd(
    query: str = typer.Option(
        ...,
        "--query",
        "-q",
        help="The query to send to the AI agent.",
    ),
) -> None:
    """Send a one-shot query to the Kader AI agent (no session persistence)."""
    initialize_kader_config()

    harness = ChatHarness(ChatUI(console))
    harness.ui.print_user_message(query)

    try:
        response = asyncio.run(harness.arun(query))

        harness.ui.print_assistant_message(response)
    except ConnectionError as e:
        console.print(f"  [kader.red]\u2717[/kader.red] Connection Error: {e}")
        raise typer.Exit(code=1)
    except RetryError as e:
        console.print(f"  [kader.red]\u2717[/kader.red] Retry Exhausted: {e}")
        raise typer.Exit(code=1)
    except Exception as e:
        console.print(f"  [kader.red]\u2717[/kader.red] Error: {e}")
        raise typer.Exit(code=1)


@app.command(name="run")
def run_cmd(
    yaml_path: Path = typer.Option(
        ...,
        "--yaml",
        "-y",
        help="Path to a harness YAML file.",
    ),
    query: str | None = typer.Argument(
        None,
        help="Optional one-shot query; without it a plain stdin loop is used.",
    ),
) -> None:
    """Run a harness described by a YAML file (plain output, no fancy UI)."""
    initialize_kader_config()

    try:
        code = asyncio.run(run_yaml_harness(str(yaml_path), query))
    except HarnessConfigError as e:
        console.print(f"  [kader.red]\u2717[/kader.red] {e}")
        raise typer.Exit(code=1)
    except KeyboardInterrupt:
        console.print()
        raise typer.Exit(code=130)
    except Exception as e:
        console.print(
            f"  [kader.red]\u2717[/kader.red] Failed to run `{yaml_path}`: {e}"
        )
        raise typer.Exit(code=1)

    if code:
        raise typer.Exit(code=code)


@app.command(name="connect")
def connect_cmd(
    provider: str | None = typer.Option(
        None,
        "--provider",
        "-p",
        help=(
            "Provider or service name (e.g., 'openai', 'google', 'tavily'). "
            "Skips selection prompt."
        ),
    ),
) -> None:
    """Connect a provider or service by setting its API key."""
    entries = connect_entries()
    entry_names = [name for name, _, _ in entries]
    entry_names_lower = {name.lower(): name for name in entry_names}

    # Step 1: Determine entry
    if provider and provider.lower() in entry_names_lower:
        provider_name = entry_names_lower[provider.lower()]
    else:
        console.print()
        console.print("  [bold cyan]Connect a Provider or Service[/bold cyan]")
        console.print("  [dim]Select an entry below to set its API key.[/dim]")
        console.print()
        for i, (name, env_key, suffix) in enumerate(entries, 1):
            console.print(f"  [{i}] {name.title()} \u2014 {env_key}{suffix}")
        console.print()
        try:
            choice = input("  Provider or service (number): ").strip()
            idx = int(choice) - 1
            if 0 <= idx < len(entries):
                provider_name = entries[idx][0]
            else:
                console.print("  [kader.red]\u2717[/kader.red] Invalid selection.")
                raise typer.Exit(code=1)
        except (ValueError, EOFError, KeyboardInterrupt):
            console.print("  [dim]Selection cancelled.[/dim]")
            raise typer.Exit()

    try:
        env_key = resolve_env_key(provider_name)
    except ValueError:
        console.print(
            f"  [kader.red]\u2717[/kader.red] Unknown provider or service: {provider_name}"
        )
        raise typer.Exit(code=1)

    # Step 2: Prompt for API key
    console.print()
    console.print(
        f"  [dim]Enter API key for[/dim] [bold]{provider_name.title()}[/bold]"
        f" [dim]({env_key})[/dim]:"
    )
    try:
        api_key = input(f"  {env_key}> ").strip()
    except (EOFError, KeyboardInterrupt):
        console.print(f"\n  [dim]{provider_name.title()} not connected.[/dim]")
        raise typer.Exit()

    if not api_key:
        console.print(
            f"  [dim]No API key entered. {provider_name.title()} not connected.[/dim]"
        )
        raise typer.Exit()

    # Step 3: Save API key
    success = save_env_var(ENV_FILE_PATH, env_key, api_key)
    if success:
        console.print()
        console.print(
            f"  [kader.green]\u2713[/kader.green] [bold]{provider_name.title()}[/bold]"
            " connected successfully!"
        )
        console.print(f"  [dim]API key saved to {ENV_FILE_PATH}[/dim]")
        if provider_name in SERVICES:
            console.print(f"  [dim]{SERVICES[provider_name].success_hint}[/dim]")
        else:
            console.print(
                "  [dim]Use [/dim][bold]kader model[/bold][dim] to browse available"
                " models.[/dim]"
            )
    else:
        console.print(
            f"  [kader.red]\u2717[/kader.red] Failed to save API key for {provider_name.title()}."
        )
        raise typer.Exit(code=1)


@app.command(name="doctor")
def doctor_cmd() -> None:
    """Check custom tools and the packages they need (changes nothing)."""
    if find_uv() is not None:
        console.print("  [kader.green]\u2713[/kader.green] uv is installed")
    else:
        console.print(
            "  [kader.yellow]\\[!][/kader.yellow] uv was not found. Tools with a "
            "requirements.txt need it: https://docs.astral.sh/uv/"
        )

    statuses = check_tools(load_settings(), Path.cwd() / ".kader")
    if not statuses:
        console.print("  No custom tools found.")
        return

    table = Table(title="Custom Tools")
    table.add_column("Tool", style="cyan")
    table.add_column("Scope")
    table.add_column("Status", overflow="fold")
    for status in statuses:
        mark = "[green]\u2713[/green]" if status.ok else "[red]\u2717[/red]"
        table.add_row(
            escape(status.name), status.scope, f"{mark} {escape(status.state)}"
        )
    console.print(table)

    if not all(status.ok for status in statuses):
        console.print(
            "  Start `kader` to be asked to install missing packages, or set "
            '"auto_install_tool_deps": true in ~/.kader/settings.json.'
        )
        raise typer.Exit(code=1)


@app.command(name="sessions")
def sessions_cmd(
    resume: str | None = typer.Option(
        None,
        "--resume",
        "-r",
        help="Resume a specific session by ID (skips selection prompt).",
    ),
) -> None:
    """List saved sessions and resume a session."""
    import json

    from kader.harness.terminal import KaderApp

    manager = SessionsMetadataManager()
    memory_dir = Path.home() / ".kader" / "memory"
    lock_file = memory_dir / "sessions.json.lock"

    if resume:
        if not lock_file.exists():
            manager.update()

        try:
            metadata = json.loads(lock_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            console.print(
                "  [kader.red]\u2717[/kader.red] "
                f"Session `{resume}` not found \u2014 no valid metadata."
            )
            raise typer.Exit(code=1)

        if resume not in metadata:
            console.print(
                f"  [kader.red]\u2717[/kader.red] Session `{resume}` not found."
            )
            raise typer.Exit(code=1)

        console.print(
            f"  [kader.cyan]\u25b6[/kader.cyan] Resuming session `{resume}`..."
        )
        interactive_app = KaderApp(session_id=resume)
        interactive_app.run()
        return

    if not lock_file.exists():
        manager.update()

    if not lock_file.exists():
        console.print(
            "  [dim]No saved sessions found. Start a conversation to create one.[/dim]"
        )
        return

    try:
        metadata = json.loads(lock_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        console.print(
            "  [kader.red]\u2717[/kader.red] Failed to read session metadata."
        )
        raise typer.Exit(code=1)

    if not metadata:
        console.print(
            "  [dim]No saved sessions found. Start a conversation to create one.[/dim]"
        )
        return

    sorted_sessions = sorted(
        metadata.items(),
        key=lambda x: x[1].get("creation-date", ""),
        reverse=True,
    )

    table = Table(
        title="[kader.cyan]Saved Sessions[/kader.cyan]",
        border_style="cyan",
        show_header=True,
        header_style="bold cyan",
        padding=(0, 1),
    )
    table.add_column("#", style="dim", width=4, justify="right")
    table.add_column("Title", style="white")
    table.add_column("Date", style="dim")
    table.add_column("Session ID", style="dim")

    session_ids: list[str] = []
    for i, (session_id, data) in enumerate(sorted_sessions, 1):
        title = data.get("session-title") or session_id
        created = data.get("creation-date", "")[:10]
        if not created:
            created = data.get("update-date", "")[:10]
        table.add_row(str(i), title, created, session_id)
        session_ids.append(session_id)

    console.print()
    console.print(table)
    console.print(
        "  [dim]Enter session number to resume, or press Enter to cancel:[/dim]"
    )

    try:
        choice = input("  sessions> ").strip()
    except (EOFError, KeyboardInterrupt):
        console.print()
        console.print("  [dim]Session selection cancelled.[/dim]")
        return

    if not choice:
        console.print("  [dim]Session selection cancelled.[/dim]")
        return

    try:
        idx = int(choice) - 1
        if 0 <= idx < len(session_ids):
            selected_id = session_ids[idx]
            console.print(
                f"  [kader.cyan]\u25b6[/kader.cyan] Resuming session `{selected_id}`..."
            )
            interactive_app = KaderApp(session_id=selected_id)
            interactive_app.run()
        else:
            console.print("  [kader.red]\u2717[/kader.red] Invalid selection.")
            raise typer.Exit(code=1)
    except ValueError:
        console.print("  [kader.red]\u2717[/kader.red] Invalid input.")
        raise typer.Exit(code=1)


def main() -> None:
    """Entry point for the kader command.

    Migrates ``~/.kader/settings.json`` first so settings added in newer
    versions (e.g. ``use_persistence`` / ``interrupt_before_tool``) are
    written into an existing file.
    """
    migrate_settings()
    app()


if __name__ == "__main__":
    main()

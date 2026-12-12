"""Command metadata and help text shared by Kader harnesses.

Harnesses register their commands in :data:`COMMANDS` (plus any dynamic
special commands) and reuse :data:`HELP_TEXT` / :func:`get_commands_text` for
display, so command discovery stays consistent across harnesses.
"""

from __future__ import annotations

from dataclasses import dataclass

from kader.providers import LLMProviderFactory

DEFAULT_MODEL = "glm-5:cloud"


@dataclass
class CLICommand:
    name: str
    description: str
    has_args: bool = False
    arg_hint: str = ""


def get_special_commands() -> list[CLICommand]:
    """Get special commands from ~/.kader/commands and ./.kader/commands."""
    try:
        from kader.tools.commands import CommandLoader
    except Exception:
        return []

    try:
        loader = CommandLoader()
        commands = loader.list_commands()
        return [
            CLICommand(
                name=f"/{cmd.name}",
                description=cmd.description,
                has_args=True,
                arg_hint="<task>",
            )
            for cmd in commands
        ]
    except Exception:
        return []


COMMANDS: list[CLICommand] = [
    CLICommand(name="/help", description="Show help message"),
    CLICommand(
        name="/connect", description="Connect a provider by setting its API key"
    ),
    CLICommand(name="/models", description="Show and switch LLM models"),
    CLICommand(name="/clear", description="Clear the conversation"),
    CLICommand(name="/sessions", description="List and load saved sessions"),
    CLICommand(name="/skills", description="List loaded skills"),
    CLICommand(name="/commands", description="List special commands"),
    CLICommand(name="/cost", description="Show usage costs"),
    CLICommand(name="/init", description="Initialize .kader directory with KADER.md"),
    CLICommand(name="/refresh", description="Refresh settings and reload callbacks"),
    CLICommand(
        name="/update",
        description="Check for updates and update Kader if newer version available",
    ),
    CLICommand(name="/exit", description="Exit the CLI"),
]

SPECIAL_COMMANDS: list[CLICommand] = get_special_commands()

ALL_COMMANDS: list[CLICommand] = COMMANDS + SPECIAL_COMMANDS

COMMAND_NAMES: list[str] = [cmd.name for cmd in ALL_COMMANDS]


def get_commands_text() -> str:
    """Get formatted text of available commands."""
    lines = [
        "## Kader CLI Commands\n",
        "| Command | Description |",
        "|---------|-------------|",
    ]
    for cmd in COMMANDS:
        arg = f" {cmd.arg_hint}" if cmd.has_args else ""
        lines.append(f"| `{cmd.name}`{arg} | {cmd.description} |")

    if SPECIAL_COMMANDS:
        lines.append("\n### Special Commands")
        lines.append("| Command | Description |")
        lines.append("|---------|-------------|")
        for cmd in SPECIAL_COMMANDS:
            arg = f" {cmd.arg_hint}" if cmd.has_args else ""
            lines.append(f"| `{cmd.name}`{arg} | {cmd.description} |")

    lines.append("\n### Tips:")
    lines.append("- Type any question to chat with the AI")
    lines.append("- Use `/` to access command menu (arrow keys to navigate)")
    lines.append("- Model format: `provider:model` (e.g., `google:gemini-2.5-flash`)")
    lines.append("- Use `Ctrl+C` to cancel, `Ctrl+D` to exit")
    return "\n".join(lines)


HELP_TEXT = """## Kader CLI Commands

| Command | Description |
|---------|-------------|
| `/connect` | Connect a provider by setting its API key |
| `/models` | Show and switch LLM models |
| `/help` | Show this help message |
| `/clear` | Clear the conversation |
| `/sessions` | List and load saved sessions |
| `/skills` | List loaded skills |
| `/commands` | List special commands |
| `/cost` | Show usage costs |
| `/init` | Initialize .kader directory with KADER.md |
| `refresh` | Refresh settings of Kader CLI |
| `update` | Check for updates and update Kader |
| `/exit` | Exit the CLI |
| `!cmd` | Run terminal command |

### Tips:
- Type any question to chat with the AI
- Model format: `provider:model` (e.g., `google:gemini-2.5-flash`)
- Use `Ctrl+C` to cancel, `Ctrl+D` to exit
"""


def get_models_text() -> str:
    """Get formatted text of available models from all providers."""
    try:
        all_models = LLMProviderFactory.get_all_models()
        flat_list = LLMProviderFactory.get_flat_model_list()

        if not flat_list:
            return "No models found. Check provider configurations."

        lines = [
            "## Available Models\n",
            "| Provider | Model | Status |",
            "|----------|-------|--------|",
        ]
        for provider_name, provider_models in all_models.items():
            for model in provider_models:
                lines.append(f"| {provider_name.title()} | `{model}` | ✓ Available |")

        agentic = LLMProviderFactory.get_flat_agentic_models()
        if agentic:
            lines.extend(
                [
                    "",
                    "## Agentic Models (recommended for tool-using agents)\n",
                    "| Provider | Model |",
                    "|----------|-------|",
                ]
            )
            for model in agentic:
                provider_name = model.split(":", 1)[0]
                lines.append(f"| {provider_name.title()} | `{model}` |")

        lines.append(f"\n*Currently using: **{DEFAULT_MODEL}***")
        lines.append(
            "\n> Tip: Use `provider:model` format (e.g., `google:gemini-2.5-flash`)"
        )
        return "\n".join(lines)
    except Exception as e:
        return f"Error fetching models: {e}"


__all__ = [
    "ALL_COMMANDS",
    "COMMANDS",
    "COMMAND_NAMES",
    "CLICommand",
    "DEFAULT_MODEL",
    "HELP_TEXT",
    "SPECIAL_COMMANDS",
    "get_commands_text",
    "get_models_text",
    "get_special_commands",
]

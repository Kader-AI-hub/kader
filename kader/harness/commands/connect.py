"""Connect command for setting up provider and service API keys in a Kader harness."""

from __future__ import annotations

from typing import NamedTuple

from kader.config import ENV_FILE_PATH, save_env_var
from kader.providers import LLMProviderFactory

from .base import BaseCommand


class ServiceSpec(NamedTuple):
    """Definition of a non-provider key offered by the connect menus."""

    env_key: str
    """Environment variable the key is saved under."""
    suffix: str = ""
    """Extra label text appended inside the menu entry."""
    success_hint: str = ""
    """Line printed after the key is saved, in place of the `/models` hint."""


# Non-provider keys offered by the connect menus. "tavily" is deliberately *not*
# in ``LLMProviderFactory.PROVIDERS``: that dict drives model-name parsing and
# the model list, so a service name there would make "tavily:foo" a valid model
# prefix.
SERVICES: dict[str, ServiceSpec] = {
    "tavily": ServiceSpec(
        env_key="TAVILY_API_KEY",
        suffix=" (web search service)",
        success_hint="web_search / web_fetch now use Tavily instead of Ollama.",
    ),
}


def connect_entries() -> list[tuple[str, str, str]]:
    """Return ``(name, env_key, suffix)`` for every connectable entry.

    Providers come first, in the order ``LLMProviderFactory.PROVIDERS``
    declares them, followed by :data:`SERVICES`. Both connect menus build
    from this helper so the two flows cannot drift apart.

    Returns:
        One tuple per entry: the menu value, its environment variable, and a
        label suffix ("" for providers).
    """
    entries: list[tuple[str, str, str]] = [
        (name, LLMProviderFactory.get_provider_env_key(name), "")
        for name in LLMProviderFactory.PROVIDERS
    ]
    entries.extend((name, spec.env_key, spec.suffix) for name, spec in SERVICES.items())
    return entries


def resolve_env_key(name: str) -> str:
    """Return the environment variable for a connectable entry name.

    Args:
        name: A provider name or a key in :data:`SERVICES`.

    Returns:
        The environment variable name (e.g. ``"OPENAI_API_KEY"``).

    Raises:
        ValueError: If the name is neither a provider nor a service.
    """
    if name in SERVICES:
        return SERVICES[name].env_key
    return LLMProviderFactory.get_provider_env_key(name)


class ConnectCommand(BaseCommand):
    """Command to connect a provider or service by setting its API key.

    Displays an interactive list of available providers and services,
    prompts the user for their API key, and saves it to ~/.kader/.env.
    """

    async def execute(self) -> None:
        """Execute the connect command with interactive selection."""
        ui = self.ui

        # Build options for the choice menu
        options = [
            (name, f"{name.title()} — {env_key}{suffix}")
            for name, env_key, suffix in connect_entries()
        ]

        ui.print_raw()
        ui.print_raw("  [bold cyan]Connect a Provider or Service[/bold cyan]")
        ui.print_raw("  [dim]Select an entry below to set its API key.[/dim]")

        try:
            provider_choice = await ui.choice(
                message="  Provider or service:",
                options=options,
            )
        except (Exception, KeyboardInterrupt):
            ui.print_system_message("Provider selection cancelled.")
            return

        if not provider_choice:
            ui.print_system_message("Provider selection cancelled.")
            return

        try:
            env_key = resolve_env_key(provider_choice)
        except ValueError:
            ui.print_system_message(f"Unknown entry: {provider_choice}")
            return

        ui.print_raw()
        ui.print_raw(
            f"  [dim]Enter API key for[/dim] [bold]{provider_choice.title()}[/bold]"
            f" [dim]({env_key})[/dim]:"
        )

        try:
            api_key = (await ui.prompt(f"  {env_key}> ")).strip()
            if not api_key:
                ui.print_system_message(
                    f"No API key entered. {provider_choice.title()} not connected."
                )
                return

            success = save_env_var(ENV_FILE_PATH, env_key, api_key)
            if success:
                ui.print_raw()
                ui.print_raw(
                    f"  [kader.green]✓[/kader.green] [bold]{provider_choice.title()}[/bold]"
                    " connected successfully!"
                )
                ui.print_raw(f"  [dim]API key saved to {ENV_FILE_PATH}[/dim]")
                if provider_choice in SERVICES:
                    ui.print_raw(
                        f"  [dim]{SERVICES[provider_choice].success_hint}[/dim]"
                    )
                else:
                    ui.print_raw(
                        "  [dim]Use [/dim][bold]/models[/bold][dim] to browse available"
                        " models.[/dim]"
                    )
            else:
                ui.print_system_message(
                    f"Failed to save API key for {provider_choice.title()}."
                )
        except (EOFError, KeyboardInterrupt):
            ui.print_system_message(
                f"API key input cancelled. {provider_choice.title()} not connected."
            )


__all__ = [
    "SERVICES",
    "ConnectCommand",
    "ServiceSpec",
    "connect_entries",
    "resolve_env_key",
]

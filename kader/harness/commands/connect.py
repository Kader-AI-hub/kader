"""Connect command for setting up provider API keys in a Kader harness."""

from __future__ import annotations

from kader.config import ENV_FILE_PATH, save_env_var
from kader.providers import LLMProviderFactory

from .base import BaseCommand


class ConnectCommand(BaseCommand):
    """Command to connect a provider by setting its API key.

    Displays an interactive list of available providers, prompts the user
    for their API key, and saves it to ~/.kader/.env.
    """

    async def execute(self) -> None:
        """Execute the connect command with interactive provider selection."""
        ui = self.ui

        # Build provider options for the choice menu
        provider_names = list(LLMProviderFactory.PROVIDERS.keys())
        options = []
        for name in provider_names:
            env_key = LLMProviderFactory.get_provider_env_key(name)
            options.append((name, f"{name.title()} — {env_key}"))

        ui.print_raw()
        ui.print_raw("  [bold cyan]Connect a Provider[/bold cyan]")
        ui.print_raw("  [dim]Select a provider below to set its API key.[/dim]")

        try:
            provider_choice = await ui.choice(
                message="  Provider:",
                options=options,
            )
        except (Exception, KeyboardInterrupt):
            ui.print_system_message("Provider selection cancelled.")
            return

        if not provider_choice:
            ui.print_system_message("Provider selection cancelled.")
            return

        env_key = LLMProviderFactory.get_provider_env_key(provider_choice)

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
                ui.print_raw(
                    "  [dim]Use [/dim][bold]/models[/bold][dim] to browse available models.[/dim]"
                )
            else:
                ui.print_system_message(
                    f"Failed to save API key for {provider_choice.title()}."
                )
        except (EOFError, KeyboardInterrupt):
            ui.print_system_message(
                f"API key input cancelled. {provider_choice.title()} not connected."
            )


__all__ = ["ConnectCommand"]

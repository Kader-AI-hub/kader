"""Update command for Kader harnesses.

Checks for updates and updates Kader if a newer version is available.
"""

from __future__ import annotations

import os
import subprocess
import sys
from importlib.metadata import version as get_version

from .base import BaseCommand


def check_outdated(package_name: str, current_version: str) -> tuple[bool, str]:
    """Check if a package is outdated.

    Args:
        package_name: The name of the package to check.
        current_version: The current version of the package.

    Returns:
        A tuple of (is_outdated, latest_version).
    """
    from urllib.request import urlopen

    url = f"https://pypi.org/pypi/{package_name}/json"
    try:
        with urlopen(url, timeout=10) as response:
            data = response.read()
            latest_version = data.split(b'"version":"')[1].split(b'"')[0].decode()
            is_outdated = latest_version != current_version
            return is_outdated, latest_version
    except Exception:
        return False, current_version


class UpdateCommand(BaseCommand):
    """Handles the /update command.

    Checks for updates and updates Kader if a newer version is available.
    """

    #: Argv used to restart the harness after a successful upgrade.
    restart_argv: tuple[str, ...] = ("-m", "cli")

    async def execute(self) -> None:
        """Execute the update command.

        Checks for updates and upgrades Kader if a newer version is available,
        then restarts the current harness process.
        """
        ui = self.ui
        current_version = get_version("kader")

        is_outdated, latest_version = check_outdated("kader", current_version)

        if is_outdated:
            ui.print_raw(
                f"  [kader.yellow]Updating Kader from v{current_version} to v{latest_version}...[/kader.yellow]"
            )
            subprocess.run(["uv", "tool", "upgrade", "kader"], capture_output=True)
            ui.print_raw(
                f"  [kader.green]✓ Updated to v{latest_version}. Restarting...[/kader.green]"
            )
            os.execv(sys.executable, [sys.executable, *self.restart_argv])
        else:
            ui.print_raw(
                f"  [kader.green]✓ You are running the latest version v{current_version}[/kader.green]"
            )


__all__ = ["UpdateCommand", "check_outdated"]

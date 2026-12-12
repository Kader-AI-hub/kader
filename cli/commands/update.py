"""Update command for Kader CLI (compatibility shim).

The implementation moved to :mod:`kader.harness.commands.update`.
"""

from kader.harness.commands.update import UpdateCommand, check_outdated

__all__ = ["UpdateCommand", "check_outdated"]

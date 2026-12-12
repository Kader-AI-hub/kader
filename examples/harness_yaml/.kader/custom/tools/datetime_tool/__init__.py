"""Date/time tool for the example harness (project-level custom tool).

Discovered from ``examples/harness_yaml/.kader/custom/tools/`` and available
to the planner, the executors and the ``datetime`` sub-agent (which lists it
in its ``tools``).
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from kader.tools.base import BaseTool, ParameterSchema


class DateTimeTool(BaseTool[str]):
    """Current date and time for a given IANA timezone."""

    def __init__(self) -> None:
        super().__init__(
            name="datetime_tool",
            description=(
                "Get the current date and time, optionally in a specific "
                "timezone given as an IANA name such as 'Asia/Tokyo' or "
                "'America/New_York'. Defaults to UTC. Use this instead of "
                "guessing the current date or time."
            ),
            parameters=[
                ParameterSchema(
                    name="timezone",
                    type="string",
                    description=(
                        "IANA timezone name, e.g. 'Asia/Tokyo', 'Europe/Berlin'. "
                        "Defaults to 'UTC'."
                    ),
                    required=False,
                    default="UTC",
                ),
            ],
        )

    def execute(self, timezone: str = "UTC") -> str:
        """Return the current date/time in *timezone*.

        Args:
            timezone: IANA timezone name (``Area/Location``) or ``UTC``.

        Returns:
            Human-readable date/time with ISO timestamp and UTC offset, or an
            error message when the timezone is unknown.
        """
        tz_name = (timezone or "UTC").strip() or "UTC"
        try:
            tz = ZoneInfo(tz_name)
        except (ZoneInfoNotFoundError, ValueError, KeyError) as exc:
            return (
                f"Unknown timezone {tz_name!r} ({exc}). Use an IANA name like "
                "'Asia/Tokyo', 'America/New_York' or 'UTC'."
            )

        now = datetime.now(tz)
        return (
            f"local time : {now.strftime('%A, %d %B %Y %H:%M:%S')}\n"
            f"iso        : {now.isoformat(timespec='seconds')}\n"
            f"timezone   : {tz_name} (UTC offset {now.strftime('%z')})"
        )

    async def aexecute(self, timezone: str = "UTC") -> str:
        """Async version of :meth:`execute`."""
        return await asyncio.to_thread(self.execute, timezone)

    def get_interruption_message(self, timezone: str = "UTC", **kwargs: object) -> str:
        """Message shown before the tool runs."""
        return f"execute datetime_tool: {timezone or 'UTC'}"

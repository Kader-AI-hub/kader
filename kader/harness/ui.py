"""User-interface contract for Kader harnesses.

``BaseHarness`` never talks to a terminal directly: everything a user would see
or answer goes through the :class:`HarnessUI` protocol. A terminal harness
implements it with Rich + prompt_toolkit, a web harness with HTTP/SSE, a
headless harness with plain prints and auto-approval.

Two kinds of methods exist:

* **Synchronous** methods (``confirm_tool``, ``command_input``, ``print_*``,
  ``start_spinner`` ...) because they are invoked from the agent thread while
  the harness main loop is blocked waiting for input.
* **Asynchronous** methods (``choice``, ``prompt``) because they are awaited by
  the harness main loop itself.

``can_ask`` is the one synchronous harness-loop method: it only reports whether
``choice`` and ``prompt`` can currently be answered.

Implementations may be the harness object itself (``self.ui = self``), which is
what :class:`~kader.harness.base.BaseHarness` does by default.
"""

from __future__ import annotations

from typing import Any, Protocol, Sequence, runtime_checkable

TableColumns = Sequence[tuple[str, dict[str, Any]]]
TableRows = Sequence[Sequence[str]]


@runtime_checkable
class HarnessUI(Protocol):
    """Everything a harness needs from its user interface."""

    # ── Output ───────────────────────────────────────────────────────

    def print_raw(self, *args: Any, **kwargs: Any) -> None:
        """Print a raw value (plain text, markup string, Rich renderable)."""
        ...

    def print_user_message(self, message: str) -> None:
        """Display a message sent by the user."""
        ...

    def print_assistant_message(
        self,
        message: str,
        model_name: str | None = None,
        usage_cost: float | None = None,
        session_title: str | None = None,
    ) -> None:
        """Display an assistant response with optional metadata."""
        ...

    def print_system_message(self, message: str, style: str = "kader.info") -> None:
        """Display a system/info message."""
        ...

    def print_panel(
        self,
        title: str,
        body: str,
        border_style: str = "cyan",
    ) -> None:
        """Display a titled block of text (e.g. terminal command output)."""
        ...

    def print_table(
        self,
        title: str,
        columns: TableColumns,
        rows: TableRows,
    ) -> None:
        """Display a table.

        Args:
            title: Table title.
            columns: Sequence of ``(header, style_kwargs)`` pairs.
            rows: Sequence of row cells. Cells may contain Rich markup.
        """
        ...

    def clear(self) -> None:
        """Clear the visible conversation/output area."""
        ...

    # ── Progress ─────────────────────────────────────────────────────

    def start_spinner(self) -> None:
        """Show the "agent is working" indicator."""
        ...

    def stop_spinner(self) -> None:
        """Hide the "agent is working" indicator."""
        ...

    # ── Agent-thread callbacks ───────────────────────────────────────

    def confirm_tool(self, message: str) -> tuple[bool, str | None]:
        """Ask the user to approve a tool call (called from agent thread).

        Returns:
            Tuple of ``(approved, rejection_context)``.
        """
        ...

    def direct_execution(
        self,
        message: str,
        tool_name: str,
        tool_args: dict | None = None,
    ) -> None:
        """Announce a direct tool execution."""
        ...

    def tool_execution_result(
        self,
        tool_name: str,
        success: bool,
        result: str,
        tool_args: dict | None = None,
    ) -> None:
        """Report the outcome of a tool execution."""
        ...

    def display_tool_content(self, tool_name: str, tool_args: dict) -> None:
        """Preview the payload of file-mutating tools (write/edit)."""
        ...

    def command_output(self, output: str) -> None:
        """Stream output produced by a running shell command."""
        ...

    def command_input(self) -> str | None:
        """Collect input requested by a running shell command."""
        ...

    def subagent_start(self, agent_name: str) -> None:
        """Notify that a subagent/executor started."""
        ...

    def subagent_end(self, agent_name: str) -> None:
        """Notify that a subagent/executor finished."""
        ...

    # ── Harness-loop input ───────────────────────────────────────────

    def can_ask(self) -> bool:
        """Whether someone can answer ``choice`` or ``prompt`` right now.

        Must not block. Return ``False`` when no one is there to answer, such
        as in a headless run or once piped stdin is exhausted: the ``ask_user``
        tool then reports its questions as unanswered instead of asking them.
        """
        ...

    async def choice(
        self,
        message: str,
        options: Sequence[tuple[str, str]],
    ) -> str | None:
        """Ask the user to pick one of ``(value, label)`` options.

        Returns:
            The selected value, or ``None`` when cancelled.
        """
        ...

    async def prompt(self, text: str) -> str:
        """Read a line of free-form input from the user."""
        ...


__all__ = ["HarnessUI", "TableColumns", "TableRows"]

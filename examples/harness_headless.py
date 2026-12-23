"""Example: a headless (non-terminal) Kader harness.

Shows how to build a harness on top of :class:`kader.harness.BaseHarness` by
implementing the :class:`kader.harness.ui.HarnessUI` contract with plain
``print`` calls and auto-approved tools — no Rich, no prompt_toolkit, no
interactive menus.

Usage::

    uv run python examples/harness_headless.py "Summarize pyproject.toml"
    uv run python examples/harness_headless.py --cost "What is 2 + 2?"
"""

from __future__ import annotations

import asyncio
import re
import sys
from typing import Any, Sequence

from kader.harness import AgentModelSpec, BaseHarness

_MARKUP = re.compile(r"\[/?[a-zA-Z0-9_.#\s]+\]")


def _plain(text: str) -> str:
    """Strip Rich-style markup so output stays readable on plain stdout."""
    return _MARKUP.sub("", text)


class HeadlessUI:
    """The smallest useful :class:`HarnessUI` implementation.

    Everything is printed as plain text and every tool call is approved
    automatically — handy for CI, batch jobs or embedding Kader in another
    program.
    """

    # ── Output ───────────────────────────────────────────────────────

    def print_raw(self, *args: Any, **kwargs: Any) -> None:
        print(*(_plain(str(a)) for a in args))

    def print_user_message(self, message: str) -> None:
        print(f"\n>>> {message}")

    def print_assistant_message(
        self,
        message: str,
        model_name: str | None = None,
        usage_cost: float | None = None,
        session_title: str | None = None,
    ) -> None:
        print(f"\n<<< {message}")
        if model_name or usage_cost is not None:
            print(f"    ({model_name} · ${usage_cost or 0.0:.6f})")

    def print_system_message(self, message: str, style: str = "kader.info") -> None:
        print(f"[{style}] {_plain(message)}")

    def print_panel(self, title: str, body: str, border_style: str = "cyan") -> None:
        print(f"--- {_plain(title)} ---")
        print(body)

    def print_table(
        self,
        title: str,
        columns: Sequence[tuple[str, dict[str, Any]]],
        rows: Sequence[Sequence[str]],
    ) -> None:
        print(f"--- {_plain(title)} ---")
        print(" | ".join(header for header, _ in columns))
        for row in rows:
            print(" | ".join(_plain(cell) for cell in row))

    def clear(self) -> None:
        print("\n" * 3)

    # ── Progress ─────────────────────────────────────────────────────

    def start_spinner(self) -> None:
        """No spinner in headless mode."""

    def stop_spinner(self) -> None:
        """No spinner in headless mode."""

    # ── Agent-thread callbacks ───────────────────────────────────────

    def confirm_tool(self, message: str) -> tuple[bool, str | None]:
        """Auto-approve every tool call."""
        print(f"  [auto-approve] {_plain(message)[:120]}")
        return (True, None)

    def direct_execution(
        self, message: str, tool_name: str, tool_args: dict | None = None
    ) -> None:
        print(f"  -> {tool_name}: {message}")

    def tool_execution_result(
        self, tool_name: str, success: bool, result: str, tool_args: dict | None = None
    ) -> None:
        status = "ok" if success else "failed"
        print(f"  <- {tool_name}: {status}")

    def display_tool_content(self, tool_name: str, tool_args: dict) -> None:
        """Skip file payload previews in headless mode."""

    def command_output(self, output: str) -> None:
        print(output, end="")

    def command_input(self) -> str | None:
        """No interactive input available: commands run non-interactively."""
        return None

    def subagent_start(self, agent_name: str) -> None:
        print(f"  == {agent_name} started")

    def subagent_end(self, agent_name: str) -> None:
        print(f"  == {agent_name} finished")

    # ── Harness-loop input ───────────────────────────────────────────

    def can_ask(self) -> bool:
        """No one is there to answer."""
        return False

    async def choice(
        self, message: str, options: Sequence[tuple[str, str]]
    ) -> str | None:
        """No menus: always decline."""
        print(f"  (skipping choice: {message})")
        return None

    async def prompt(self, text: str) -> str:
        """No interactive input available."""
        return ""


class HeadlessHarness(BaseHarness):
    """A harness with no terminal, no persistence and no CLI identity."""

    name = "headless_example"
    # override default Kader harness Settings
    use_persistence = False
    interrupt_before_tool = True
    # change planner/executor models: one block per agent (provider, model
    # and optional thinking effort)
    main_agent = AgentModelSpec(provider="opencode_go", model="gpt-6-luna")
    sub_agent = AgentModelSpec(provider="opencode_go", model="gpt-6-luna")
    # This harness never writes to the shared sessions metadata lock file.
    valid_agent_ids: set[str] = set()

    def __init__(self) -> None:
        self.ui = HeadlessUI()
        super().__init__()


async def main(argv: list[str]) -> int:
    show_cost = "--cost" in argv
    args = [a for a in argv if a != "--cost"]
    query = " ".join(args) or "What is 2 + 2?"

    harness = HeadlessHarness()
    harness.ui.print_user_message(query)

    response = await harness.arun(query)
    harness.ui.print_assistant_message(
        response,
        model_name=harness.workflow.planner.provider.model,
        usage_cost=harness.workflow.planner.provider.total_cost.total_cost,
    )

    if show_cost:
        harness._handle_cost()

    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(sys.argv[1:])))

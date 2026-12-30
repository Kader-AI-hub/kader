"""Initialize command for Kader harnesses.

Creates a .kader directory in the current working directory and generates
KADER.md file using an AgentTool to analyze the codebase.
"""

from __future__ import annotations

from pathlib import Path

from kader.prompts.cli_prompts import InitCommandPrompt
from kader.tools.agent import AgentTool

from .base import BaseCommand


class InitializeCommand(BaseCommand):
    """Handles the /init command."""

    async def execute(self) -> None:
        """Execute the initialization command.

        Creates .kader directory and generates KADER.md using an AgentTool
        with the current session's LLM provider.
        """
        ui = self.ui

        # Step 1: Create .kader directory
        kader_dir = Path.cwd() / ".kader"
        try:
            kader_dir.mkdir(exist_ok=True)
            ui.print_raw(
                f"  [kader.cyan]▶[/kader.cyan] Created directory: `{kader_dir}`"
            )
        except Exception as e:
            ui.print_raw(f"  [kader.red]✗[/kader.red] Failed to create directory: {e}")
            return

        # Step 2: Check if KADER.md already exists
        kader_md_path = kader_dir / "KADER.md"
        if kader_md_path.exists():
            ui.print_raw(
                f"  [kader.yellow][!][/kader.yellow] "
                f"KADER.md already exists at `{kader_md_path}`"
            )
            ui.print_raw(
                "  [kader.cyan]▶[/kader.cyan] "
                "Re-generating KADER.md with updated analysis..."
            )

        # Step 3: Use AgentTool to generate KADER.md content
        ui.print_raw(
            "  [kader.cyan]▶[/kader.cyan] Analyzing codebase and generating KADER.md..."
        )

        try:
            provider = self.app._workflow.planner.provider
            model_name = self.app._current_model

            prompt = InitCommandPrompt()
            task = str(prompt)

            agent_tool = AgentTool(
                name="init_agent",
                description="Agent to initialize KADER.md by analyzing codebase",
                provider=provider,
                model_name=model_name,
                interrupt_before_tool=False,
                tool_confirmation_callback=self._tool_confirmation_callback,
                callbacks=[self.app._subagent_tracker]
                if self.app._subagent_tracker
                else [],
                # Follow the harness/settings budgets, like /command agents.
                max_turns=self.app.max_turns,
                max_tool_calls=self.app.max_tool_calls,
            )

            if self.app._current_session_id:
                agent_tool.set_session_id(self.app._current_session_id)

            context = (
                f"Working directory: {Path.cwd()}\n"
                f"Target file: {kader_md_path}\n"
                f"Use filesystem tools to explore the codebase "
                f"and create the KADER.md file."
            )

            result = await agent_tool.aexecute(
                task=task,
                context=context,
            )

            ui.print_raw(
                f"  [kader.green]✓[/kader.green] "
                f"Successfully created KADER.md at `{kader_md_path}`"
            )

            # Show preview
            preview = result[:500] + "..." if len(result) > 500 else result
            ui.print_raw(f"\n```markdown\n{preview}\n```")
            ui.print_raw(
                "  [kader.cyan]▶[/kader.cyan] Custom tools go in "
                "`.kader/custom/tools/<name>/`. List the Python packages a tool "
                "needs in its `requirements.txt`; `kader doctor` checks them."
            )

        except Exception as e:
            ui.print_raw(f"  [kader.red]✗[/kader.red] Error generating KADER.md: {e}")


__all__ = ["InitializeCommand"]

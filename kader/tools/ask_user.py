"""Built-in ``ask_user`` tool: let an agent put a decision to the human."""

from __future__ import annotations

import asyncio
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

from kader.tools.base import BaseTool, ParameterSchema, ToolCategory

if TYPE_CHECKING:
    from kader.harness.ui import HarnessUI

MAX_ATTEMPTS = 3
OTHER_LABEL = "Other - answer in my own words"
_OTHER_VALUE = "__other__"


class _Aborted(Exception):
    """Raised when no more input can be read (EOF, Ctrl-C, no terminal)."""


class _ChoicesSchema(ParameterSchema):
    """An array of string arrays, which ``ParameterSchema`` cannot express."""

    def to_json_schema(self) -> dict[str, Any]:
        schema = super().to_json_schema()
        schema["items"] = {"type": "array", "items": {"type": "string"}}
        return schema


class AskUserTool(BaseTool[str]):
    """Ask the user one or more questions and return their answers.

    Args:
        ui: The harness UI to ask through. Without one, questions are read
            from an interactive stdin.

    A UI may define ``can_ask() -> bool`` to say that no one can answer, in
    which case the questions are reported as unanswered without blocking.
    """

    # Cutting a user's answer short would change their decision.
    compress_output = False

    def __init__(self, ui: HarnessUI | None = None) -> None:
        super().__init__(
            name="ask_user",
            description=(
                "Ask the user to make a decision you cannot make yourself. Use it "
                "before proceeding when the request is ambiguous or key "
                "information is missing. Batch 1-3 related questions in one call. "
                "Do not ask what you can find out by reading files or searching. "
                "Options are suggestions only: the user can always answer in "
                "their own words. If questions come back unanswered, do not ask "
                "again: proceed and state your assumptions."
            ),
            category=ToolCategory.UTILITY,
            # The question is itself the interaction: no y/n confirmation first.
            direct_execution=True,
            parameters=[
                ParameterSchema(
                    name="questions",
                    type="array",
                    description="Questions to ask, in order",
                    items_type="string",
                ),
                _ChoicesSchema(
                    name="choices",
                    type="array",
                    description=(
                        "Optional suggested answers, one list per question in the "
                        "same order. Use an empty list for a free-text question. "
                        "Do not add an 'Other' option; it is added for you."
                    ),
                    required=False,
                ),
            ],
        )
        self._ui = ui

    # ── Entry points ─────────────────────────────────────────────────

    def execute(
        self, questions: list[str], choices: list[list[str]] | None = None
    ) -> str:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.aexecute(questions=questions, choices=choices))
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(
                asyncio.run, self.aexecute(questions=questions, choices=choices)
            ).result()

    async def aexecute(
        self, questions: list[str], choices: list[list[str]] | None = None
    ) -> str:
        if not questions:
            return "No questions were provided."

        answers: list[str | None] = [None] * len(questions)
        if self._ui is not None:
            self._ui.stop_spinner()
        try:
            for index, question in enumerate(questions):
                options = self._options_for(choices, index)
                answers[index] = await self._ask(str(question), options)
        except (_Aborted, EOFError, KeyboardInterrupt):
            pass  # the remaining questions stay unanswered
        finally:
            if self._ui is not None:
                self._ui.start_spinner()

        return self._format(questions, answers)

    def get_interruption_message(
        self, questions: list[str] | None = None, **kwargs: Any
    ) -> str:
        count = len(questions or [])
        return f"asking you {count} question{'' if count == 1 else 's'}"

    # ── Asking ───────────────────────────────────────────────────────

    async def _ask(self, question: str, options: list[str]) -> str | None:
        """Return the answer to one question, or ``None`` if not answered."""
        self._check_input_available()

        if options and self._ui is not None:
            picked = await self._menu(question, options)
            if picked == _OTHER_VALUE:
                return await self._read(f"{question}\n> ") or None
            if picked is not None:
                return options[int(picked)]
            # No menu in this UI: fall through to a numbered text prompt.

        if not options:
            return await self._read(f"{question}\n> ") or None

        labels = [*options, OTHER_LABEL]
        listing = "".join(f"\n  {n}. {label}" for n, label in enumerate(labels, 1))
        prompt = f"{question}{listing}\nNumber, or your own answer> "

        for _ in range(MAX_ATTEMPTS):
            reply = await self._read(prompt)
            if not reply:
                return None
            for option in options:
                if reply.casefold() == option.casefold():
                    return option
            if not reply.isdecimal():
                return reply  # free-form answer, verbatim
            number = int(reply)
            if 1 <= number <= len(options):
                return options[number - 1]
            if number == len(labels):
                return await self._read("Your answer> ") or None
            prompt = f"Pick 1-{len(labels)}, or type your own answer> "
        return None

    async def _menu(self, question: str, options: list[str]) -> str | None:
        entries = [(str(i), option) for i, option in enumerate(options)]
        entries.append((_OTHER_VALUE, OTHER_LABEL))
        return await self._ui.choice(question, entries)

    async def _read(self, prompt: str) -> str:
        self._check_input_available()
        if self._ui is not None:
            reply = await self._ui.prompt(prompt)
        else:
            reply = input(prompt)
        return (reply or "").strip()

    def _check_input_available(self) -> None:
        if self._ui is not None:
            can_ask = getattr(self._ui, "can_ask", None)
            if can_ask is not None and not can_ask():
                raise _Aborted
        elif sys.stdin is None or not sys.stdin.isatty():
            raise _Aborted

    # ── Helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _options_for(choices: list[list[str]] | None, index: int) -> list[str]:
        if not choices or index >= len(choices):
            return []
        entry = choices[index]
        if not isinstance(entry, list):
            return []
        return [str(option) for option in entry if str(option).strip()]

    @staticmethod
    def _format(questions: list[str], answers: list[str | None]) -> str:
        lines = [
            f"Q: {question}\nA: {'(unanswered)' if answer is None else answer}"
            for question, answer in zip(questions, answers)
        ]
        missing = answers.count(None)
        if missing:
            lines.append(
                f"{missing} of {len(questions)} question(s) went unanswered. "
                "Do not ask again; proceed and state your assumptions."
            )
        return "\n\n".join(lines)

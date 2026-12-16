"""Reasoning/thinking logger callback for the Kader CLI.

Prints the model's hidden reasoning/thinking content to the console after
every LLM call, labelled with the model and the reasoning effort the call
ran with. Nothing is written to disk.

The callback itself is UI-agnostic: it emits plain strings through the
``on_reasoning`` callable it is constructed with, so rendering (and the
choice of console) stays with the harness that wires it up.
"""

from __future__ import annotations

from typing import Any, Callable

from kader.callbacks.base import BaseCallback, CallbackContext


class ReasoningLoggerCallback(BaseCallback):
    """Print reasoning_content and the reasoning effort after each LLM call.

    The configured effort is captured in ``on_llm_start`` (the hook that
    receives the ``ModelConfig``) and joined with the reasoning text in
    ``on_llm_end`` (the hook that receives the ``LLMResponse``).

    Args:
        on_reasoning: Emitter called with ``(header, body)`` plain strings.
            ``header`` is a one-line label (model, effort); ``body``
            is the reasoning text (empty when the model produced none).
        only_when_reasoning: When True (default), emit only if the response
            carries reasoning text; non-thinking models stay quiet.
    """

    def __init__(
        self,
        on_reasoning: Callable[[str, str], None],
        only_when_reasoning: bool = True,
    ) -> None:
        super().__init__(enabled=True)
        self._on_reasoning = on_reasoning
        self._only_when_reasoning = only_when_reasoning
        self._pending_effort: dict[str, str] = {}

    @staticmethod
    def _format_effort(config: Any | None) -> str:
        """Format the reasoning effort of a ModelConfig as a short label."""
        effort = getattr(config, "reasoning_effort", None)
        budget = getattr(config, "thinking_budget", None)

        parts = [f"thinking: {effort}" if effort else "thinking: default"]
        if budget is not None:
            parts.append(f"budget: {budget}")
        return " · ".join(parts)

    def on_llm_start(
        self,
        context: CallbackContext,
        messages: list[Any],
        config: Any | None,
    ) -> tuple[list[Any], Any | None]:
        """Stash the requested reasoning effort for this agent."""
        self._pending_effort[context.agent_name] = self._format_effort(config)
        return messages, config

    def on_llm_end(
        self,
        context: CallbackContext,
        messages: list[Any],
        response: Any,
    ) -> Any:
        """Emit the reasoning text with model and effort label.

        The agent name from ``context`` only pairs the effort captured in
        ``on_llm_start`` with this response; it is not part of the label.
        """
        agent_name = context.agent_name
        effort = self._pending_effort.pop(agent_name, "thinking: default")

        reasoning = getattr(response, "reasoning_content", None)
        if not reasoning and self._only_when_reasoning:
            return response

        model = getattr(response, "model", None) or "unknown"
        header = f"[reasoning] {model} · {effort}"
        self._on_reasoning(header, str(reasoning or ""))
        return response


__all__ = ["ReasoningLoggerCallback"]

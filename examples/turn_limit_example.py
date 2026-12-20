"""Example: turn limits — what happens when an agent runs out of turns.

Runs fully offline: a scripted mock provider plays the model, so there is no
API key, no Ollama and no network traffic. It shows the behaviour added for
https://github.com/Kader-AI-hub/kader/issues/150:

1. a harness declares ``max_turns`` — that value wins over
   ``settings.json`` (a harness YAML file's ``max_turns:`` key does the same,
   see ``max_turns`` in ``examples/harness_yaml/reviewer.yaml``);
2. the tool loop stops at the budget instead of looping forever;
3. the agent injects a wrap-up request **without tools** and returns the
   model's summary — callers never receive ``None``;
4. a sub-agent's own budget wins for that sub-agent only;
5. a run that answers in time is untouched by all of this.

Usage::

    uv run python -m examples.turn_limit_example

The sub-agent run writes its small conversation under
``~/.kader/memory/sessions/standalone/executors/`` like any other
``AgentTool`` run; the planner runs are not persisted
(``use_persistence = False``). The ``WARNING`` line the exhaustion logs goes
to stderr through loguru.
"""

from __future__ import annotations

import os
import sys
from typing import Any, AsyncIterator, Iterator

# Add project root to path for direct execution
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from kader.harness import BaseHarness, PlainUI, load_settings
from kader.providers.base import (
    BaseLLMProvider,
    CostInfo,
    LLMResponse,
    Message,
    ModelConfig,
    StreamChunk,
    Usage,
)
from kader.tools import BaseTool
from kader.tools.agent import AgentTool
from kader.workflows import PlannerExecutorWorkflow

#: The injected instruction's opening words. The mock uses it to recognise the
#: wrap-up request: the checkpointer only quotes the instruction inside a much
#: longer prompt, so matching the start of the last message is exact.
INSTRUCTION_PREFIX = "You have reached the maximum number of turns"

#: The model's answer once it has read the instruction (``{count}`` is the
#: number of tool calls it managed to make first).
SUMMARY_TEMPLATE = (
    "Summary: ping was called {count} time(s). The maximum turn limit was "
    "reached — tell me to continue if the plan is not yet complete."
)


class PingTool(BaseTool):
    """Toy tool that keeps the loop busy: answers ``pong``."""

    def __init__(self) -> None:
        super().__init__(
            name="ping",
            description="Answer with pong. Used to keep the tool loop busy.",
            parameters=[],
        )

    def execute(self) -> str:
        return "pong"

    async def aexecute(self) -> str:
        return "pong"

    def get_interruption_message(self, **kwargs: Any) -> str:
        return "ping"


class MockProvider(BaseLLMProvider):
    """Scripted stand-in for a real model.

    Behaviour:

    * the request carries the turn-limit instruction → replies with the
      summary (that request is the wrap-up call, sent without tools);
    * tools are offered and fewer than ``tool_calls`` were issued → calls
      ``ping``;
    * tools are offered otherwise → a plain final answer;
    * no tools at all (the checkpointer summarising a session, say) → a short
      placeholder.

    Every request is appended to :attr:`trace` so the example can print the
    turn-by-turn story afterwards.
    """

    def __init__(
        self,
        *,
        label: str,
        tool_calls: int = 99,
        answer: str = "Done — no more tool calls needed.",
        summary_template: str = SUMMARY_TEMPLATE,
    ) -> None:
        super().__init__(model="mock-model")
        self.label = label
        self.tool_calls = tool_calls
        self.answer = answer
        self.summary_template = summary_template
        self.trace: list[str] = []
        self._issued = 0

    # ── Decision ─────────────────────────────────────────────────────

    def _decide(
        self, messages: list[Message], config: ModelConfig | None
    ) -> LLMResponse:
        last_text = str(getattr(messages[-1], "content", "") or "") if messages else ""
        tools_offered = bool(config is not None and config.tools)

        # The wrap-up request ends with the injected instruction; a checkpointer
        # request merely quotes the conversation, so only the last message counts.
        if last_text.lstrip().startswith(INSTRUCTION_PREFIX):
            self.trace.append("wrap-up request (no tools) -> summary")
            return self._response(self.summary_template.format(count=self._issued))

        if tools_offered and self._issued < self.tool_calls:
            self._issued += 1
            self.trace.append(f"turn {self._issued}: tools offered -> ping")
            return self._response(
                "",
                tool_calls=[
                    {
                        "id": f"call_ping_{self._issued}",
                        "function": {"name": "ping", "arguments": {}},
                    }
                ],
            )

        if tools_offered:
            self.trace.append(f"turn {self._issued + 1}: tools offered -> final answer")
            return self._response(self.answer)

        self.trace.append("session summarised by the checkpointer (no tools)")
        return self._response("Checkpoint of the conversation (mock summariser).")

    @staticmethod
    def _response(content: str, tool_calls: list[dict[str, Any]] | None = None):
        return LLMResponse(
            content=content,
            model="mock-model",
            usage=Usage(10, 10),
            tool_calls=tool_calls,
        )

    # ── Provider API ─────────────────────────────────────────────────

    def invoke(
        self, messages: list[Message], config: ModelConfig | None = None
    ) -> LLMResponse:
        return self._decide(messages, config)

    async def ainvoke(
        self, messages: list[Message], config: ModelConfig | None = None
    ) -> LLMResponse:
        return self._decide(messages, config)

    def stream(
        self, messages: list[Message], config: ModelConfig | None = None
    ) -> Iterator[StreamChunk]:
        response = self._decide(messages, config)
        yield StreamChunk(
            content=response.content,
            delta=response.content,
            finish_reason="stop",
            usage=response.usage,
        )

    async def astream(
        self, messages: list[Message], config: ModelConfig | None = None
    ) -> AsyncIterator[StreamChunk]:
        response = self._decide(messages, config)
        yield StreamChunk(
            content=response.content,
            delta=response.content,
            finish_reason="stop",
            usage=response.usage,
        )

    def count_tokens(self, text: str | list[Message]) -> int:
        return 0

    def estimate_cost(self, usage: Usage) -> CostInfo:
        return CostInfo()


class TurnLimitHarness(BaseHarness):
    """A harness that declares its own turn budget.

    ``max_turns`` on the class — or the ``max_turns:`` key in a harness YAML
    file — wins over ``~/.kader/settings.json`` and is handed to the planner
    and to every sub-agent the workflow builds. A sub-agent's own YAML value
    then wins for that sub-agent alone.
    """

    name = "turn_limit_example"
    use_persistence = False
    interrupt_before_tool = False
    max_turns = 3  # ← the budget under demonstration
    valid_agent_ids: set[str] = set()

    def __init__(self, mock_provider: MockProvider) -> None:
        self.ui = PlainUI()
        self.mock_provider = mock_provider
        super().__init__()

    def _create_workflow(
        self, model_name: str, session_id: str | None = None
    ) -> PlannerExecutorWorkflow:
        """Build the workflow around the mock provider instead of a real one."""
        workflow = PlannerExecutorWorkflow(
            name=self.name,
            provider=self.mock_provider,
            model_name=model_name,
            interrupt_before_tool=self.interrupt_before_tool,
            use_persistence=self.use_persistence,
            planner_tools=[PingTool()],
            max_turns=self.max_turns,
        )
        if not self._current_session_id:
            self._current_session_id = workflow.session_id
        return workflow


def _print_trace(provider: MockProvider) -> None:
    """Print the provider's turn-by-turn story."""
    for line in provider.trace:
        print(f"    {line}")


def _print_memory_tail(agent: Any, count: int = 3) -> None:
    """Print the last messages of an agent's memory."""
    messages = agent.memory.get_messages()[-count:]
    for message in messages:
        content = str(getattr(message, "content", "") or "")
        print(f"      [{message.role}] {content[:96]}")


def main() -> int:
    print("=== Turn-limit example (mock provider, no network) ===\n")

    print("Where the budget comes from (highest priority first):")
    print("    1. sub-agent YAML max_turns     -> that sub-agent only")
    print(
        f"    2. harness class / YAML         -> {TurnLimitHarness.max_turns} (wins over settings.json)"
    )
    print(f"    3. settings.json max_turns      -> {load_settings().max_turns}")
    print("    4. built-in default             -> 10")

    # ── 1. The planner runs out of turns ──────────────────────────────
    planner_mock = MockProvider(label="planner", tool_calls=99)
    harness = TurnLimitHarness(planner_mock)

    print(f"\n--- 1. planner run, harness max_turns={harness.max_turns} ---")
    print(f"    resolved planner budget: {harness.workflow.planner.max_turns}")

    response = harness.workflow.run("Keep pinging until you are told to stop.")

    _print_trace(planner_mock)
    print("\n    response (never None, never the string 'None'):")
    print(f"      {response}")
    print("    closing messages in the planner's memory:")
    _print_memory_tail(harness.workflow.planner)

    # ── 2. A sub-agent with its own budget ─────────────────────────────
    worker_mock = MockProvider(label="bounded-worker", tool_calls=99)
    worker = AgentTool.from_subagent_config(
        name="bounded-worker",
        objective="Demo sub-agent with its own turn budget",
        system_prompt="You are a demo worker. Call ping until told to stop.",
        tool_names=["ping"],
        available_tools=[PingTool()],
        provider=worker_mock,
        interrupt_before_tool=False,
        # Exactly what `max_turns: 2` in the sub-agent's YAML sets: it wins
        # for this sub-agent while the planner keeps the harness budget.
        max_turns=2,
    )

    print("\n--- 2. sub-agent with its own max_turns: 2 ---")
    result = worker.execute(
        task="Ping until you run out of turns.", context="Demo context."
    )

    _print_trace(worker_mock)
    print("\n    checkpoint handed back to the planner:")
    for line in result.splitlines():
        print(f"      {line}")

    # ── 3. A run that answers in time ──────────────────────────────────
    normal_mock = MockProvider(label="planner", tool_calls=1)
    normal_harness = TurnLimitHarness(normal_mock)

    print(
        f"\n--- 3. a run that answers before the budget ({normal_harness.max_turns}) ---"
    )
    normal_response = normal_harness.workflow.run("Ping once, then answer.")

    _print_trace(normal_mock)
    print(f"\n    response: {normal_response}")

    # ── What to notice ─────────────────────────────────────────────────
    print(
        """
What to notice:
  * the loop stops at the budget — 3 planner turns, 2 sub-agent turns;
  * a loguru warning is logged when the budget runs out;
  * the wrap-up request goes out without tools and its summary is what the
    caller receives, so invoke()/ainvoke() never return None;
  * the injected instruction and the closing answer both land in memory, so
    the persisted session resumes from a documented state;
  * a sub-agent's own max_turns wins for it alone — everything else keeps the
    harness budget, which itself wins over settings.json.

The same configuration in harness YAML (real models, not the mock) is
`max_turns` in examples/harness_yaml/reviewer.yaml:

    kader run --yaml examples/harness_yaml/reviewer.yaml "review the last commit"
"""
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

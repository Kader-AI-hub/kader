import json
import os
import sys
from pathlib import Path
from typing import Any, AsyncIterator, Iterator, List

import pytest

# Add project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from kader.agent.base import BaseAgent
from kader.providers.base import (
    BaseLLMProvider,
    LLMResponse,
    Message,
    ModelConfig,
    StreamChunk,
    Usage,
)
from kader.tools import BaseTool, ParameterSchema, ToolRegistry
from kader.tools.base import ToolExecutionRejected

# --- Mock Components ---


class EchoTool(BaseTool):
    def __init__(self):
        super().__init__(
            name="echo_tool",
            description="Echoes back the input",
            parameters=[
                ParameterSchema(name="text", type="string", description="Text to echo")
            ],
        )

    def execute(self, text: str) -> str:
        return f"Echo: {text}"

    async def aexecute(self, text: str) -> str:
        return f"Async Echo: {text}"

    def get_interruption_message(self, **kwargs: Any) -> str:
        """Get interruption message for user confirmation."""
        text = kwargs.get("text", "")
        if text:
            return f"execute echo_tool: {text}"
        return "execute echo_tool"


class MockLLMProvider(BaseLLMProvider):
    def __init__(self, responses: List[str] = None):
        super().__init__(model="mock-model")
        self.responses = responses or ["Mock response"]
        self.current_response_idx = 0
        self.calls = []

    def _get_next_response(self) -> str:
        if self.current_response_idx >= len(self.responses):
            resp = self.responses[-1]
        else:
            resp = self.responses[self.current_response_idx]
            self.current_response_idx += 1
        return resp

    def invoke(
        self, messages: list[Message], config: ModelConfig | None = None
    ) -> LLMResponse:
        self.calls.append(messages)
        content = self._get_next_response()

        # Simple Logic to simulate tool call if content starts with TOOL_CALL:
        tool_calls = None
        if content.startswith("TOOL_CALL:"):
            # Format: TOOL_CALL:tool_name:json_args
            _, tool_name, json_args = content.split(":", 2)
            tool_calls = [
                {
                    "id": "call_mock_1",
                    "function": {
                        "name": tool_name.strip(),
                        "arguments": json.loads(json_args),
                    },
                }
            ]
            # Reset content for tool response
            content = ""

        return LLMResponse(
            content=content,
            model="mock-model",
            usage=Usage(10, 10),
            tool_calls=tool_calls,
        )

    async def ainvoke(
        self, messages: list[Message], config: ModelConfig | None = None
    ) -> LLMResponse:
        return self.invoke(messages, config)

    def stream(
        self, messages: list[Message], config: ModelConfig | None = None
    ) -> Iterator[StreamChunk]:
        self.calls.append(messages)
        content = self._get_next_response()
        # Simulate simple streaming of the content
        yield StreamChunk(
            content=content, delta=content, finish_reason="stop", usage=Usage(10, 10)
        )

    async def astream(
        self, messages: list[Message], config: ModelConfig | None = None
    ) -> AsyncIterator[StreamChunk]:
        self.calls.append(messages)
        content = self._get_next_response()
        yield StreamChunk(
            content=content, delta=content, finish_reason="stop", usage=Usage(10, 10)
        )

    def count_tokens(self, text):
        return 0

    def estimate_cost(self, usage):
        return 0


# --- Tests ---


def test_agent_structure_and_yaml():
    print("Test 1: Structure and YAML Serialization...")
    tool = EchoTool()
    registry = ToolRegistry()
    registry.register(tool)

    agent = BaseAgent(
        name="test_agent",
        system_prompt="You are a test agent.",
        tools=registry,
        provider=MockLLMProvider(),  # Use mock provider, though for yaml it extracts model name
    )

    # Check proper initialization
    assert "echo_tool" in agent.tools_map
    assert agent.name == "test_agent"

    # Check YAML serialization
    yaml_path = Path("test_agent_mock.yaml")
    agent.to_yaml(yaml_path)

    # Validate YAML content
    with open(yaml_path, "r") as f:
        content = f.read()
        assert "echo_tool" in content
        assert "test_agent" in content

    # Check YAML loading
    loaded_agent = BaseAgent.from_yaml(yaml_path, tool_registry=registry)
    assert loaded_agent.name == "test_agent"
    assert "echo_tool" in loaded_agent.tools_map
    # Note: loaded agent will have default OllamaProvider since we don't serialize custom provider class types currently
    # But for this test we mainly care about config restoration

    print("[OK] Structure and YAML tests passed.")
    if yaml_path.exists():
        yaml_path.unlink()


def test_agent_mock_invocation():
    print("\nTest 2: Mock Invocation...")
    mock_provider = MockLLMProvider(responses=["Hello user!"])
    agent = BaseAgent(
        name="invoker", system_prompt="Sys", provider=mock_provider, retry_attempts=1
    )

    response = agent.invoke("Hi")
    assert response.content == "Hello user!"
    assert len(mock_provider.calls) == 1
    # Check history (System + User)
    assert len(mock_provider.calls[0]) == 2
    print("[OK] Basic invocation passed.")


def test_agent_tool_usage():
    print("\nTest 3: Tool Usage Loop...")
    # 1. First response triggers tool.
    # 2. Second response is final answer.
    responses = ['TOOL_CALL:echo_tool:{"text": "hello_tool"}', "The tool said hello."]
    mock_provider = MockLLMProvider(responses=responses)
    tool = EchoTool()

    agent = BaseAgent(
        name="tool_user", system_prompt="Sys", tools=[tool], provider=mock_provider
    )

    # Mock the input function to return 'yes' automatically during testing
    import builtins

    original_input = builtins.input
    builtins.input = lambda prompt: "yes"

    try:
        final_response = agent.invoke("Use the tool")
    finally:
        # Restore the original input function
        builtins.input = original_input

    assert final_response.content == "The tool said hello."

    # Verify flow:
    # Call 1: [Sys, User] -> Returns Tool Call
    # Call 2: [Sys, User, Assistant(ToolCall), Tool(Result)] -> Returns Final Answer
    assert len(mock_provider.calls) == 2

    last_context = mock_provider.calls[1]
    assert len(last_context) == 4
    assert last_context[2].role == "assistant"
    assert last_context[2].tool_calls is not None
    assert last_context[3].role == "tool"
    assert "Echo: hello_tool" in last_context[3].content

    print("[OK] Tool usage loop passed.")


def test_agent_with_prompt_base():
    print("\nTest 4: PromptBase Usage...")
    from kader.prompts.base import PromptBase

    # Create simple template
    p = PromptBase(template="You are a {{ role }}.", role="tester")

    agent = BaseAgent(
        name="prompt_agent", system_prompt=p, provider=MockLLMProvider(), skills_dirs=[]
    )

    # Check string conversion
    assert str(agent.system_prompt) == "You are a tester."

    # Check invoke uses it (Mock provider captures calls)
    agent.invoke("Hi")
    last_call = agent.provider.calls[0]

    # System prompt should be first
    assert last_call[0].role == "system"
    assert last_call[0].content == "You are a tester."

    print("[OK] PromptBase usage passed.")


def main():
    try:
        test_agent_structure_and_yaml()
        test_agent_mock_invocation()
        test_agent_tool_usage()
        test_agent_with_prompt_base()
        print("\nAll mock agent tests passed!")
    except Exception as e:
        print(f"\nTest Failed: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()


def test_get_run_config_preserves_reasoning_fields():
    """Regression test: registering tools must not drop config fields.

    _get_run_config used to rebuild ModelConfig by hand, silently losing
    reasoning_effort, thinking_budget, presence_penalty, seed and
    response_format whenever the agent had tools.
    """
    agent = BaseAgent(
        name="cfg_agent",
        system_prompt="Sys",
        tools=[EchoTool()],
        provider=MockLLMProvider(),
    )
    config = ModelConfig(
        temperature=0.3,
        reasoning_effort="high",
        thinking_budget=4096,
        presence_penalty=0.5,
        seed=7,
        response_format={"type": "json_object"},
    )

    run_config = agent._get_run_config(config)

    assert run_config.reasoning_effort == "high"
    assert run_config.thinking_budget == 4096
    assert run_config.presence_penalty == 0.5
    assert run_config.seed == 7
    assert run_config.response_format == {"type": "json_object"}
    assert run_config.temperature == 0.3
    # Tools are injected alongside the preserved fields
    assert run_config.tools


# --- Persistence: one save per complete turn --------------------------------


class RecordingSessionManager:
    """Session manager stub that records saves without touching the disk."""

    def __init__(self) -> None:
        self.saves: List[List[Any]] = []

    def save_conversation(self, session_id: str, messages: List[Any]) -> None:
        self.saves.append([dict(message) for message in messages])

    def load_conversation(self, session_id: str) -> List[Any]:
        return []

    async def async_save_conversation(
        self, session_id: str, messages: List[Any]
    ) -> None:
        self.save_conversation(session_id, messages)

    async def async_load_conversation(self, session_id: str) -> List[Any]:
        return []


def _persistence_agent(
    provider: MockLLMProvider, tools: List[Any] | None = None
) -> BaseAgent:
    """Build an agent whose persistence is enabled after construction.

    Flipping the flag afterwards keeps the test away from the real
    ``~/.kader`` directory and its logger setup.
    """
    agent = BaseAgent(
        name="persist_agent",
        system_prompt="Sys",
        provider=provider,
        tools=tools or [],
        retry_attempts=1,
    )
    agent.use_persistence = True
    agent.session_id = "test-session"
    agent.session_manager = RecordingSessionManager()
    return agent


def _assert_loadable(messages: List[Any]) -> None:
    """Assert no persisted state ends with unanswered tool_calls.

    Providers reject that shape on resume, so a save must never produce it.
    """
    pending = set()
    for message in messages:
        if message.get("role") == "assistant" and message.get("tool_calls"):
            for tool_call in message["tool_calls"]:
                pending.add(tool_call.get("id"))
        elif message.get("role") == "tool":
            pending.discard(message.get("tool_call_id"))
    assert not pending, f"persisted state has unanswered tool_calls: {pending}"


def test_invoke_saves_once_for_final_answer():
    """A turn without tool calls persists exactly once."""
    provider = MockLLMProvider(responses=["Hello!"])
    agent = _persistence_agent(provider)

    response = agent.invoke("Hi")

    assert response.content == "Hello!"
    assert len(agent.session_manager.saves) == 1

    saved = agent.session_manager.saves[0]
    assert saved[0]["role"] == "user"
    assert saved[-1]["role"] == "assistant"
    _assert_loadable(saved)


def test_invoke_with_tool_saves_only_complete_states():
    """The mid-turn save is gone: tool turns persist after tool results only."""
    responses = ['TOOL_CALL:echo_tool:{"text": "hello_tool"}', "The tool said hello."]
    provider = MockLLMProvider(responses=responses)
    agent = _persistence_agent(provider, tools=[EchoTool()])
    agent.tool_confirmation_callback = lambda display: (True, None)

    response = agent.invoke("Use the tool")

    assert response.content == "The tool said hello."

    # One save after the tool results, one for the final answer.
    assert len(agent.session_manager.saves) == 2
    for saved in agent.session_manager.saves:
        _assert_loadable(saved)
    assert agent.session_manager.saves[0][-1]["role"] == "tool"


async def test_ainvoke_saves_once_per_turn():
    """The async path mirrors the sync save counts."""
    provider = MockLLMProvider(responses=["Hello!"])
    agent = _persistence_agent(provider)

    response = await agent.ainvoke("Hi")

    assert response.content == "Hello!"
    assert len(agent.session_manager.saves) == 1

    saved = agent.session_manager.saves[0]
    assert saved[-1]["role"] == "assistant"
    _assert_loadable(saved)


async def test_ainvoke_with_tool_saves_only_complete_states():
    responses = ['TOOL_CALL:echo_tool:{"text": "hello_tool"}', "The tool said hello."]
    provider = MockLLMProvider(responses=responses)
    agent = _persistence_agent(provider, tools=[EchoTool()])
    agent.tool_confirmation_callback = lambda display: (True, None)

    response = await agent.ainvoke("Use the tool")

    assert response.content == "The tool said hello."
    assert len(agent.session_manager.saves) == 2
    for saved in agent.session_manager.saves:
        _assert_loadable(saved)


def test_rejected_tool_turn_is_saved_in_loadable_shape():
    """Declining a tool persists the turn instead of leaving it dangling."""
    provider = MockLLMProvider(responses=['TOOL_CALL:echo_tool:{"text": "x"}'])
    agent = _persistence_agent(provider, tools=[EchoTool()])
    agent.tool_confirmation_callback = lambda display: (False, "not now")

    with pytest.raises(ToolExecutionRejected):
        agent.invoke("Use the tool")

    assert len(agent.session_manager.saves) == 1

    saved = agent.session_manager.saves[0]
    _assert_loadable(saved)
    # The pending call is closed by a synthetic tool result and the user's
    # rejection context is kept as the last message.
    assert any(message["role"] == "tool" for message in saved)
    assert saved[-1]["content"] == "not now"


async def test_astream_saves_the_streamed_answer_once():
    provider = MockLLMProvider(responses=["streamed answer"])
    agent = _persistence_agent(provider)

    chunks = [chunk async for chunk in agent.astream("Hi")]

    assert "".join(chunk.content for chunk in chunks) == "streamed answer"
    assert len(agent.session_manager.saves) == 1
    assert agent.session_manager.saves[0][-1]["role"] == "assistant"
    _assert_loadable(agent.session_manager.saves[0])


async def test_astream_skips_save_when_tool_calls_are_pending():
    """A streamed tool call must not be persisted without its results."""

    class ToolCallStreamProvider(MockLLMProvider):
        async def astream(self, messages, config=None):
            self.calls.append(messages)
            yield StreamChunk(
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "function": {"name": "echo_tool", "arguments": {"text": "x"}},
                    }
                ],
            )
            yield StreamChunk(content="", finish_reason="tool_calls")

    agent = _persistence_agent(ToolCallStreamProvider(), tools=[EchoTool()])

    _ = [chunk async for chunk in agent.astream("Use the tool")]

    assert agent.session_manager.saves == []


# --- max_turns / turn-limit exhaustion ---

_ECHO_CALL = 'TOOL_CALL:echo_tool:{"text": "again"}'


def _turn_limited_agent(responses, max_turns=None):
    kwargs = {} if max_turns is None else {"max_turns": max_turns}
    provider = MockLLMProvider(responses=responses)
    agent = BaseAgent(
        name="limited",
        system_prompt="Sys",
        tools=[EchoTool()],
        provider=provider,
        retry_attempts=1,
        interrupt_before_tool=False,
        **kwargs,
    )
    return agent, provider


def test_max_turns_defaults_to_ten():
    agent, _ = _turn_limited_agent(["done"])
    assert agent.max_turns == 10


@pytest.mark.parametrize("bad", [0, -1])
def test_max_turns_must_be_positive(bad):
    with pytest.raises(ValueError):
        BaseAgent(
            name="bad", system_prompt="Sys", provider=MockLLMProvider(), max_turns=bad
        )


def test_invoke_raises_when_turn_limit_exhausted():
    from kader.tools.base import MaxTurnsExceeded

    # The mock repeats its last response, so the model never stops calling tools.
    agent, provider = _turn_limited_agent([_ECHO_CALL], max_turns=3)

    with pytest.raises(MaxTurnsExceeded) as exc_info:
        agent.invoke("Go")

    assert exc_info.value.max_turns == 3
    assert exc_info.value.agent_name == "limited"
    assert len(provider.calls) == 3


def test_invoke_default_limit_is_ten_turns():
    from kader.tools.base import MaxTurnsExceeded

    agent, provider = _turn_limited_agent([_ECHO_CALL])

    with pytest.raises(MaxTurnsExceeded):
        agent.invoke("Go")

    assert len(provider.calls) == 10


def test_invoke_final_answer_on_last_allowed_turn_succeeds():
    # Two tool turns, then the final answer lands exactly on turn 3.
    agent, provider = _turn_limited_agent([_ECHO_CALL, _ECHO_CALL, "done"], 3)

    response = agent.invoke("Go")

    assert response.content == "done"
    assert len(provider.calls) == 3


def test_invoke_one_turn_too_few_raises():
    from kader.tools.base import MaxTurnsExceeded

    agent, _ = _turn_limited_agent([_ECHO_CALL, _ECHO_CALL, "done"], 2)

    with pytest.raises(MaxTurnsExceeded):
        agent.invoke("Go")


def test_invoke_runs_end_callbacks_on_exhaustion():
    agent, _ = _turn_limited_agent([_ECHO_CALL], max_turns=2)
    ended = []
    agent._invoke_agent_end_callbacks = lambda: ended.append(True)

    with pytest.raises(Exception):
        agent.invoke("Go")

    assert ended == [True]


async def test_ainvoke_raises_when_turn_limit_exhausted():
    from kader.tools.base import MaxTurnsExceeded

    agent, provider = _turn_limited_agent([_ECHO_CALL], max_turns=3)

    with pytest.raises(MaxTurnsExceeded) as exc_info:
        await agent.ainvoke("Go")

    assert exc_info.value.max_turns == 3
    assert len(provider.calls) == 3


async def test_ainvoke_final_answer_within_limit_succeeds():
    agent, _ = _turn_limited_agent([_ECHO_CALL, "done"], max_turns=2)

    response = await agent.ainvoke("Go")

    assert response.content == "done"


def test_agent_subclasses_accept_max_turns():
    from kader.agent.agents import PlanningAgent, ReActAgent

    registry = ToolRegistry()
    registry.register(EchoTool())

    for cls in (ReActAgent, PlanningAgent):
        agent = cls(
            name="sub",
            tools=registry,
            provider=MockLLMProvider(),
            max_turns=4,
        )
        assert agent.max_turns == 4
        default = cls(name="d", tools=registry, provider=MockLLMProvider())
        assert default.max_turns == 10


def test_agent_tool_passes_max_turns_to_worker():
    from kader.tools.agent import AgentTool

    tool = AgentTool(name="worker", provider=MockLLMProvider(), max_turns=4)
    assert tool._build_agent(ToolRegistry(), "Sys").max_turns == 4

    default_tool = AgentTool(name="worker2", provider=MockLLMProvider())
    assert default_tool._build_agent(ToolRegistry(), "Sys").max_turns == 10


def test_agent_tool_reports_max_turns_instead_of_failing():
    from kader.tools.agent import AgentTool

    provider = MockLLMProvider(responses=[_ECHO_CALL])
    tool = AgentTool(
        name="looper",
        provider=provider,
        interrupt_before_tool=False,
        max_turns=2,
        custom_tools=[EchoTool()],
        restrict_tools=True,
    )

    result = tool.execute("loop forever", "")

    assert result.startswith("[MAX TURNS]")
    assert "2 turns" in result
    assert "Agent execution failed" not in result

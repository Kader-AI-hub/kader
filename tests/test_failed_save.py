"""A conversation that cannot be saved is reported, and the run goes on."""

from __future__ import annotations

import errno
from types import SimpleNamespace

import pytest
from loguru import logger

from kader.agent.base import BaseAgent
from kader.harness import BaseHarness
from kader.memory import FileSessionManager, MemoryConfig
from kader.providers.mock import MockLLM
from kader.tools.agent import PersistentSlidingWindowConversationManager

DISK_FULL = OSError(errno.ENOSPC, "No space left on device")


@pytest.fixture
def agent(tmp_path):
    """An agent that keeps its conversation below a temporary folder."""
    agent = BaseAgent(
        name="demo", system_prompt="", provider=MockLLM(model="mock"), tools=[]
    )
    agent.session_manager = FileSessionManager(MemoryConfig(memory_dir=tmp_path))
    agent.session_id = agent.session_manager.create_session("demo").session_id
    agent.use_persistence = True
    return agent


def _fail(*args, **kwargs):
    raise DISK_FULL


async def _run(agent: BaseAgent, is_async: bool):
    return await agent.ainvoke("hello") if is_async else agent.invoke("hello")


@pytest.mark.parametrize("is_async", [False, True])
async def test_a_failed_save_is_kept_and_cleared(agent, monkeypatch, is_async):
    """The answer still comes, the reason is known, and a good save clears it."""
    with monkeypatch.context() as patch:
        patch.setattr("kader.memory.jsonl._rewrite", _fail)
        patch.setattr("kader.memory.jsonl._append", _fail)
        response = await _run(agent, is_async)

    assert response.content
    assert "No space left on device" in agent.save_error

    await _run(agent, is_async)
    assert agent.save_error is None


def test_a_failed_save_of_a_sub_agent_is_logged(tmp_path, monkeypatch):
    """The sub-agent goes on, and the log says what is missing."""
    monkeypatch.setattr("kader.tools.agent.save_conversation_messages", _fail)
    seen: list[str] = []
    handler_id = logger.add(lambda message: seen.append(str(message)))
    try:
        memory = PersistentSlidingWindowConversationManager(tmp_path / "c.json")
        memory.add_message({"role": "user", "content": "hello"})
    finally:
        logger.remove(handler_id)

    assert len(memory.get_messages()) == 1
    assert any("No space left on device" in message for message in seen)


class _UI:
    """Collects what the harness prints."""

    def __init__(self) -> None:
        self.printed: list[str] = []

    def print_raw(self, *args, **kwargs) -> None:
        self.printed += map(str, args)

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


@pytest.mark.parametrize("error, shown", [("No space left", True), (None, False)])
async def test_the_user_is_told(error, shown):
    """The terminal says that the conversation is not on disk."""

    workflow = SimpleNamespace(
        planner=SimpleNamespace(
            memory=SimpleNamespace(get_messages=lambda: ["earlier"]),
            provider=SimpleNamespace(
                model="mock", total_cost=SimpleNamespace(total_cost=0)
            ),
            save_error=error,
        )
    )

    class _Harness(BaseHarness):
        name = "failed_save"

        async def arun(self, message: str) -> str:
            return "answer"

        def _create_workflow(self, model: str, session_id=None):
            return workflow

    ui = _UI()
    harness = _Harness()
    harness.ui = ui
    harness._session_title = "Title"

    await harness._handle_chat("hello")

    warned = any("could not be saved: No space left" in line for line in ui.printed)
    assert warned is shown

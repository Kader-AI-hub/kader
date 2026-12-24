"""What did not work is handed over to the next agent, not only what did."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from kader.providers.mock import MockLLM
from kader.utils.checkpointer import Checkpointer
from kader.utils.context_aggregator import ContextAggregator

SECTIONS = ("## Tried And Did Not Work", "## Still Open")


@pytest.fixture
def provider():
    """A model that records what it is asked."""
    provider = MockLLM(model="mock")
    provider.invoke = MagicMock(wraps=provider.invoke)
    return provider


def _asked(provider) -> str:
    [call] = provider.invoke.call_args_list
    return "\n".join(str(message.content) for message in call.args[0])


def test_a_checkpoint_asks_for_failed_attempts(provider, tmp_path):
    """The summary of one sub-agent has a place for them."""
    memory = tmp_path / "conversation.json"
    messages = [{"role": "user", "content": "make the test pass"}]
    memory.write_text(json.dumps({"messages": messages}), encoding="utf-8")

    Checkpointer(provider).generate_checkpoint(str(memory))

    assert all(section in _asked(provider) for section in SECTIONS)


def test_merging_checkpoints_keeps_them(provider):
    """The summary of all sub-agents has the same place."""
    ContextAggregator("s1", provider)._merge_checkpoints("old", "new", "worker")

    assert all(section in _asked(provider) for section in SECTIONS)

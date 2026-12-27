"""Tests for building a ReActAgent with its default prompt."""

import pytest

from kader.agent import ReActAgent
from kader.providers.mock import MockLLM
from kader.tools import GlobTool, ReadFileTool, ToolRegistry


@pytest.mark.parametrize("as_registry", [False, True])
def test_default_prompt_names_the_tools(as_registry):
    """A plain list of tools works like a registry when no prompt is given."""
    tools = [ReadFileTool(), GlobTool()]
    if as_registry:
        registry = ToolRegistry()
        for tool in tools:
            registry.register(tool)
        tools = registry

    agent = ReActAgent(name="worker", tools=tools, provider=MockLLM(model="mock"))

    assert "should be one of [read_file, glob]" in str(agent.system_prompt)


def test_default_prompt_without_tools():
    """An empty list is accepted too."""
    agent = ReActAgent(name="worker", tools=[], provider=MockLLM(model="mock"))

    assert "should be one of []" in str(agent.system_prompt)

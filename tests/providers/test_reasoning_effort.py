"""
Unit tests for reasoning/thinking effort across the native providers.
"""

from types import SimpleNamespace
from unittest.mock import patch

from kader.providers.anthropic import AnthropicProvider
from kader.providers.base import ModelConfig, Usage
from kader.providers.google import GoogleProvider
from kader.providers.ollama import OllamaProvider


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------
class TestAnthropicThinkingParams:
    """Test cases for Anthropic adaptive thinking + output_config.effort."""

    @staticmethod
    def _params(provider, config):
        return provider._convert_config_to_params(config, system=None)

    def test_adaptive_model_enables_adaptive_thinking(self):
        provider = AnthropicProvider(model="claude-sonnet-5-5")
        params = self._params(provider, ModelConfig())
        assert params["thinking"] == {"type": "adaptive"}
        assert "output_config" not in params

    def test_effort_sent_inside_output_config(self):
        provider = AnthropicProvider(model="claude-sonnet-5-5")
        params = self._params(provider, ModelConfig(reasoning_effort="high"))
        assert params["thinking"] == {"type": "adaptive"}
        assert params["output_config"] == {"effort": "high"}

    def test_unknown_effort_falls_back_to_model_default(self):
        provider = AnthropicProvider(model="claude-opus-5-5")
        params = self._params(provider, ModelConfig(reasoning_effort="bogus"))
        assert params["output_config"] == {"effort": "medium"}

    def test_budget_ignored_on_adaptive_model(self):
        # budget_tokens is deprecated on adaptive models and type "disabled"
        # returns a 400, so a requested budget is dropped instead.
        provider = AnthropicProvider(model="claude-sonnet-5-5")
        params = self._params(provider, ModelConfig(thinking_budget=4096))
        assert params["thinking"] == {"type": "adaptive"}
        assert "budget_tokens" not in params["thinking"]

    def test_legacy_model_uses_budget_tokens(self):
        provider = AnthropicProvider(model="claude-3-5-sonnet-20241022")
        params = self._params(provider, ModelConfig(thinking_budget=2048))
        assert params["thinking"] == {"type": "enabled", "budget_tokens": 2048}

    def test_legacy_model_ignores_effort(self):
        provider = AnthropicProvider(model="claude-3-5-sonnet-20241022")
        params = self._params(provider, ModelConfig(reasoning_effort="high"))
        assert "output_config" not in params
        assert "thinking" not in params


class TestAnthropicReasoningParsing:
    """Test cases for surfacing thinking blocks."""

    @staticmethod
    def _response(blocks, **usage_kwargs):
        usage = SimpleNamespace(
            input_tokens=usage_kwargs.get("input_tokens", 10),
            output_tokens=usage_kwargs.get("output_tokens", 20),
            cache_read_input_tokens=usage_kwargs.get("cache_read_input_tokens", 0),
            cache_creation_input_tokens=usage_kwargs.get(
                "cache_creation_input_tokens", 0
            ),
        )
        return SimpleNamespace(
            id="msg_1",
            model="claude-sonnet-5-5",
            stop_reason="end_turn",
            content=blocks,
            usage=usage,
        )

    def test_thinking_block_becomes_reasoning_content(self):
        provider = AnthropicProvider(model="claude-sonnet-5-5")
        response = self._response(
            [
                SimpleNamespace(type="thinking", thinking="Let me reason..."),
                SimpleNamespace(type="text", text="The answer is 42"),
            ]
        )
        result = provider._parse_response(response)
        assert result.content == "The answer is 42"
        assert result.reasoning_content == "Let me reason..."

    def test_no_thinking_block_leaves_reasoning_empty(self):
        provider = AnthropicProvider(model="claude-sonnet-5-5")
        response = self._response([SimpleNamespace(type="text", text="Hi")])
        result = provider._parse_response(response)
        assert result.reasoning_content is None

    def test_usage_reports_cache_read_and_write(self):
        provider = AnthropicProvider(model="claude-sonnet-5-5")
        response = self._response(
            [SimpleNamespace(type="text", text="Hi")],
            cache_read_input_tokens=500,
            cache_creation_input_tokens=250,
        )
        result = provider._parse_response(response)
        assert result.usage.cached_tokens == 500
        assert result.usage.cache_write_tokens == 250

    def test_stream_chunk_carries_accumulated_reasoning(self):
        provider = AnthropicProvider(model="claude-sonnet-5-5")
        event = SimpleNamespace(
            type="content_block_delta",
            delta=SimpleNamespace(type="thinking_delta", thinking="hmm..."),
        )
        chunk = provider._parse_stream_chunk(event, "", [], "")
        assert chunk.reasoning_content == "hmm..."

    def test_stream_chunk_keeps_reasoning_across_text_events(self):
        provider = AnthropicProvider(model="claude-sonnet-5-5")
        event = SimpleNamespace(
            type="content_block_delta",
            delta=SimpleNamespace(type="text_delta", text="answer"),
        )
        chunk = provider._parse_stream_chunk(event, "prev", [], "thinking so far")
        assert chunk.content == "prevanswer"
        assert chunk.reasoning_content == "thinking so far"


# ---------------------------------------------------------------------------
# Google
# ---------------------------------------------------------------------------
@patch("kader.providers.google.genai.Client")
class TestGoogleThinkingConfig:
    """Test cases for Gemini thinking_level mapping."""

    @staticmethod
    def _config(provider, config):
        return provider._convert_config_to_generate_config(
            config, system_instruction=None
        )

    def test_effort_maps_to_thinking_level(self, mock_client):
        provider = GoogleProvider(model="gemini-4-neon")
        generate_config = self._config(provider, ModelConfig(reasoning_effort="low"))
        assert generate_config.thinking_config is not None
        assert generate_config.thinking_config.thinking_level.value == "LOW"
        assert generate_config.thinking_config.include_thoughts is True

    def test_xhigh_clamps_to_sdk_maximum(self, mock_client):
        # google-genai 2.3.0 has no XHIGH level, so it clamps to HIGH
        provider = GoogleProvider(model="gemini-4-neon")
        generate_config = self._config(provider, ModelConfig(reasoning_effort="xhigh"))
        assert generate_config.thinking_config.thinking_level.value == "HIGH"

    def test_none_effort_clamps_to_low(self, mock_client):
        # Thinking cannot be disabled on Gemini 4
        provider = GoogleProvider(model="gemini-4-neon")
        generate_config = self._config(provider, ModelConfig(reasoning_effort="none"))
        assert generate_config.thinking_config.thinking_level.value == "LOW"

    def test_unset_effort_sends_no_level(self, mock_client):
        provider = GoogleProvider(model="gemini-4-neon")
        generate_config = self._config(provider, ModelConfig())
        assert generate_config.thinking_config.thinking_level is None
        assert generate_config.thinking_config.include_thoughts is True

    def test_thinking_still_captured_when_unset(self, mock_client):
        provider = GoogleProvider(model="gemini-4-hydrogen")
        generate_config = self._config(provider, ModelConfig())
        assert generate_config.thinking_config.include_thoughts is True

    def test_budget_path_for_non_catalog_models(self, mock_client):
        provider = GoogleProvider(model="gemini-2.5-flash")
        generate_config = self._config(provider, ModelConfig(thinking_budget=1024))
        assert generate_config.thinking_config.thinking_budget == 1024
        assert generate_config.thinking_config.thinking_level is None

    def test_budget_ignored_for_reasoning_models(self, mock_client):
        provider = GoogleProvider(model="gemini-4-neon")
        generate_config = self._config(
            provider, ModelConfig(thinking_budget=4096, reasoning_effort="medium")
        )
        assert generate_config.thinking_config.thinking_budget is None
        assert generate_config.thinking_config.thinking_level.value == "MEDIUM"


@patch("kader.providers.google.genai.Client")
class TestGoogleReasoningParsing:
    """Test cases for surfacing Gemini thoughts."""

    @staticmethod
    def _response(parts, prompt=10, candidates=20, thoughts=0, total=None):
        metadata = SimpleNamespace(
            prompt_token_count=prompt,
            candidates_token_count=candidates,
            thoughts_token_count=thoughts,
            cached_content_token_count=0,
            total_token_count=(
                total if total is not None else prompt + candidates + thoughts
            ),
        )
        return SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(parts=parts), finish_reason="STOP"
                )
            ],
            usage_metadata=metadata,
        )

    def test_thought_parts_are_separated_from_content(self, mock_client):
        provider = GoogleProvider(model="gemini-4-neon")
        response = self._response(
            [
                SimpleNamespace(text="thinking hard", thought=True, function_call=None),
                SimpleNamespace(text="final answer", thought=False, function_call=None),
            ]
        )
        result = provider._parse_response(response, "gemini-4-neon")
        assert result.content == "final answer"
        assert result.reasoning_content == "thinking hard"

    def test_no_thoughts_leaves_reasoning_empty(self, mock_client):
        provider = GoogleProvider(model="gemini-4-neon")
        response = self._response(
            [SimpleNamespace(text="hi", thought=False, function_call=None)]
        )
        result = provider._parse_response(response, "gemini-4-neon")
        assert result.reasoning_content is None

    def test_usage_folds_thoughts_when_excluded_from_candidates(self, mock_client):
        provider = GoogleProvider(model="gemini-4-neon")
        response = self._response([], thoughts=5, total=35)
        result = provider._parse_response(response, "gemini-4-neon")
        # 10 prompt + 20 candidates + 5 thoughts = 35 total -> thoughts are extra
        assert result.usage.completion_tokens == 25
        assert result.usage.reasoning_tokens == 5

    def test_usage_keeps_candidates_when_thoughts_included(self, mock_client):
        provider = GoogleProvider(model="gemini-4-neon")
        response = self._response([], thoughts=5, total=30)
        result = provider._parse_response(response, "gemini-4-neon")
        # 10 + 20 = 30 -> thoughts were already inside candidates
        assert result.usage.completion_tokens == 20
        assert result.usage.reasoning_tokens == 5


# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------
class TestOllamaThinkParameter:
    """Test cases for Ollama's think parameter mapping."""

    @staticmethod
    def _think(config):
        return OllamaProvider(model="llama3.2")._resolve_think(config)

    def test_unset_returns_none(self):
        assert self._think(ModelConfig()) is None

    def test_none_disables_thinking(self):
        assert self._think(ModelConfig(reasoning_effort="none")) is False

    def test_low_medium_high_passthrough(self):
        assert self._think(ModelConfig(reasoning_effort="low")) == "low"
        assert self._think(ModelConfig(reasoning_effort="medium")) == "medium"
        assert self._think(ModelConfig(reasoning_effort="high")) == "high"

    def test_xhigh_and_max_clamp_to_high(self):
        # Ollama only accepts low/medium/high
        assert self._think(ModelConfig(reasoning_effort="xhigh")) == "high"
        assert self._think(ModelConfig(reasoning_effort="max")) == "high"

    def test_minimal_clamps_to_none(self):
        assert self._think(ModelConfig(reasoning_effort="minimal")) is False


class TestOllamaReasoningParsing:
    """Test cases for surfacing Ollama thinking."""

    @staticmethod
    def _response(thinking=None):
        message = SimpleNamespace(content="answer", tool_calls=None)
        if thinking is not None:
            message.thinking = thinking
        return SimpleNamespace(
            model="llama3.2",
            message=message,
            prompt_eval_count=10,
            eval_count=20,
            done_reason="stop",
            created_at="2026-01-01T00:00:00Z",
        )

    def test_thinking_becomes_reasoning_content(self):
        provider = OllamaProvider(model="llama3.2")
        result = provider._parse_response(self._response(thinking="pondering..."))
        assert result.content == "answer"
        assert result.reasoning_content == "pondering..."

    def test_missing_thinking_leaves_reasoning_empty(self):
        provider = OllamaProvider(model="llama3.2")
        result = provider._parse_response(self._response())
        assert result.reasoning_content is None

    def test_stream_chunk_accumulates_thinking(self):
        provider = OllamaProvider(model="llama3.2")
        chunk_data = SimpleNamespace(
            done=False,
            message=SimpleNamespace(content="", thinking="hmm"),
            prompt_eval_count=0,
            eval_count=0,
            done_reason=None,
        )
        chunk = provider._parse_stream_chunk(chunk_data, "", "so far")
        assert chunk.reasoning_content == "so farhmm"


# ---------------------------------------------------------------------------
# Shared usage behaviour
# ---------------------------------------------------------------------------
def test_usage_carries_cache_write_tokens_round_trip():
    combined = Usage(cache_write_tokens=10) + Usage(cache_write_tokens=5)
    assert combined.cache_write_tokens == 15

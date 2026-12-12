"""
Unit tests for the base provider functionality.
"""

import pytest

from kader.providers.base import (
    BaseLLMProvider,
    CostInfo,
    LLMResponse,
    Message,
    MessageRole,
    ModelConfig,
    ModelPricing,
    StreamChunk,
    Usage,
    resolve_effort,
)


class ConcreteProvider(BaseLLMProvider):
    """Concrete implementation of BaseLLMProvider for testing."""

    def invoke(self, messages, config=None):
        return LLMResponse(
            content="test response",
            model=self.model,
            usage=Usage(prompt_tokens=10, completion_tokens=20),
            finish_reason="stop",
        )

    async def ainvoke(self, messages, config=None):
        return self.invoke(messages, config)

    def stream(self, messages, config=None):
        yield StreamChunk(content="test", delta="test", finish_reason="stop")

    async def astream(self, messages, config=None):
        yield StreamChunk(content="test", delta="test", finish_reason="stop")

    def count_tokens(self, text):
        return 10

    def estimate_cost(self, usage):
        return CostInfo(total_cost=0.0)


class TestBaseLLMProvider:
    """Test cases for BaseLLMProvider."""

    def test_initialization(self):
        """Test provider initialization."""
        config = ModelConfig(temperature=0.7)
        provider = ConcreteProvider(model="test-model", default_config=config)

        assert provider.model == "test-model"
        assert provider._default_config == config
        assert provider.total_usage == Usage()
        assert provider.total_cost == CostInfo()

    def test_reset_tracking(self):
        """Test resetting usage and cost tracking."""
        provider = ConcreteProvider(model="test-model")

        # Simulate some usage
        provider._total_usage = Usage(prompt_tokens=100, completion_tokens=200)
        provider._total_cost = CostInfo(input_cost=0.1, output_cost=0.2)

        provider.reset_tracking()

        assert provider.total_usage == Usage()
        assert provider.total_cost == CostInfo()

    def test_merge_config_with_none(self):
        """Test merging config with None."""
        default_config = ModelConfig(temperature=0.7, max_tokens=100)
        provider = ConcreteProvider(model="test-model", default_config=default_config)

        merged = provider._merge_config(None)

        assert merged == default_config

    def test_merge_config_with_override(self):
        """Test merging config with override values."""
        default_config = ModelConfig(temperature=0.7, max_tokens=100)
        override_config = ModelConfig(temperature=0.9, top_p=0.8)

        provider = ConcreteProvider(model="test-model", default_config=default_config)
        merged = provider._merge_config(override_config)

        assert merged.temperature == 0.9  # Override value
        assert merged.max_tokens == 100  # Default value
        assert merged.top_p == 0.8  # Override value

    def test_update_tracking(self):
        """Test updating tracking with response."""
        provider = ConcreteProvider(model="test-model")

        response = LLMResponse(
            content="test",
            model="test-model",
            usage=Usage(prompt_tokens=50, completion_tokens=30),
            cost=CostInfo(input_cost=0.05, output_cost=0.03),
        )

        provider._update_tracking(response)

        assert provider.total_usage.prompt_tokens == 50
        assert provider.total_usage.completion_tokens == 30
        assert provider.total_cost.input_cost == 0.05
        assert provider.total_cost.output_cost == 0.03

    def test_get_supported_models(self):
        """Test getting supported models."""
        models = ConcreteProvider.get_supported_models()
        assert models == []

    def test_validate_config_valid(self):
        """Test validating a valid config."""
        provider = ConcreteProvider(model="test-model")
        config = ModelConfig(temperature=0.7, top_p=0.8, max_tokens=100)

        assert provider.validate_config(config) is True

    def test_validate_config_invalid_temperature(self):
        """Test validating config with invalid temperature."""
        provider = ConcreteProvider(model="test-model")
        config = ModelConfig(temperature=3.0)  # Too high

        assert provider.validate_config(config) is False

    def test_validate_config_invalid_top_p(self):
        """Test validating config with invalid top_p."""
        provider = ConcreteProvider(model="test-model")
        config = ModelConfig(top_p=1.5)  # Too high

        assert provider.validate_config(config) is False

    def test_validate_config_invalid_max_tokens(self):
        """Test validating config with invalid max_tokens."""
        provider = ConcreteProvider(model="test-model")
        config = ModelConfig(max_tokens=0)  # Too low

        assert provider.validate_config(config) is False

    def test_validate_messages_valid(self):
        """Test validating valid messages."""
        provider = ConcreteProvider(model="test-model")
        messages = [
            Message(role=MessageRole.USER, content="Hello"),
            Message(role=MessageRole.ASSISTANT, content="Hi there"),
        ]

        assert provider.validate_messages(messages) is True

    def test_validate_messages_empty(self):
        """Test validating empty messages."""
        provider = ConcreteProvider(model="test-model")

        assert provider.validate_messages([]) is False

    def test_validate_messages_invalid_role(self):
        """Test validating messages with invalid role."""
        provider = ConcreteProvider(model="test-model")
        messages = [Message(role="invalid_role", content="Hello")]

        assert provider.validate_messages(messages) is False

    def test_validate_messages_empty_content(self):
        """Test validating messages with empty content and no tool calls."""
        provider = ConcreteProvider(model="test-model")
        messages = [Message(role=MessageRole.USER, content="")]

        assert provider.validate_messages(messages) is False

    def test_repr(self):
        """Test string representation."""
        provider = ConcreteProvider(model="test-model")
        assert repr(provider) == "ConcreteProvider(model='test-model')"


class TestMessage:
    """Test cases for Message class."""

    def test_message_creation(self):
        """Test creating messages with different roles."""
        system_msg = Message.system("System message")
        user_msg = Message.user("User message")
        assistant_msg = Message.assistant("Assistant message")
        tool_msg = Message.tool("tool_id", "Tool result")

        assert system_msg.role == "system"
        assert system_msg.content == "System message"

        assert user_msg.role == "user"
        assert user_msg.content == "User message"

        assert assistant_msg.role == "assistant"
        assert assistant_msg.content == "Assistant message"

        assert tool_msg.role == "tool"
        assert tool_msg.tool_call_id == "tool_id"
        assert tool_msg.content == "Tool result"

    def test_message_to_dict(self):
        """Test converting message to dictionary."""
        msg = Message(
            role=MessageRole.USER,
            content="Hello",
            name="test_user",
            tool_call_id="call_123",
            tool_calls=[{"id": "call_123", "function": {"name": "test"}}],
        )

        expected = {
            "role": "user",
            "content": "Hello",
            "name": "test_user",
            "tool_call_id": "call_123",
            "tool_calls": [{"id": "call_123", "function": {"name": "test"}}],
        }

        assert msg.to_dict() == expected

    def test_message_to_dict_optional_fields(self):
        """Test converting message to dictionary with optional fields omitted."""
        msg = Message(role=MessageRole.USER, content="Hello")

        expected = {"role": "user", "content": "Hello"}

        assert msg.to_dict() == expected


class TestUsage:
    """Test cases for Usage class."""

    def test_usage_creation(self):
        """Test creating usage with explicit values."""
        usage = Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30)

        assert usage.prompt_tokens == 10
        assert usage.completion_tokens == 20
        assert usage.total_tokens == 30

    def test_usage_auto_total(self):
        """Test automatic total calculation."""
        usage = Usage(prompt_tokens=10, completion_tokens=20)

        assert usage.total_tokens == 30

    def test_usage_addition(self):
        """Test adding two usage objects."""
        usage1 = Usage(prompt_tokens=10, completion_tokens=20, cached_tokens=5)
        usage2 = Usage(prompt_tokens=15, completion_tokens=25, cached_tokens=3)

        result = usage1 + usage2

        assert result.prompt_tokens == 25
        assert result.completion_tokens == 45
        assert result.total_tokens == 70
        assert result.cached_tokens == 8


class TestCostInfo:
    """Test cases for CostInfo class."""

    def test_cost_info_creation(self):
        """Test creating cost info with explicit values."""
        cost = CostInfo(input_cost=0.1, output_cost=0.2, total_cost=0.3)

        assert cost.input_cost == 0.1
        assert cost.output_cost == 0.2
        assert cost.total_cost == 0.3

    def test_cost_info_auto_total(self):
        """Test automatic total calculation."""
        cost = CostInfo(input_cost=0.1, output_cost=0.2)

        assert abs(cost.total_cost - 0.3) < 1e-9

    def test_cost_info_addition(self):
        """Test adding two cost info objects."""
        cost1 = CostInfo(input_cost=0.1, output_cost=0.2, cached_input_cost=0.01)
        cost2 = CostInfo(input_cost=0.15, output_cost=0.25, cached_input_cost=0.02)

        result = cost1 + cost2

        assert abs(result.input_cost - 0.25) < 1e-9
        assert abs(result.output_cost - 0.45) < 1e-9
        # total includes cached input cost: 0.3 + 0.42 + 0.03
        assert abs(result.total_cost - 0.73) < 1e-9
        assert abs(result.cached_input_cost - 0.03) < 1e-9

    def test_cost_info_addition_different_currency(self):
        """Test adding cost info with different currencies."""
        cost1 = CostInfo(input_cost=0.1, output_cost=0.2, currency="USD")
        cost2 = CostInfo(input_cost=0.15, output_cost=0.25, currency="EUR")

        with pytest.raises(ValueError):
            cost1 + cost2

    def test_cost_info_format(self):
        """Test cost formatting."""
        cost = CostInfo(total_cost=1.234567)

        assert cost.format() == "$1.234567 USD"
        assert cost.format(precision=2) == "$1.23 USD"


class TestModelConfig:
    """Test cases for ModelConfig class."""

    def test_model_config_creation(self):
        """Test creating model config with default values."""
        config = ModelConfig()

        assert config.temperature == 1.0
        assert config.max_tokens is None
        assert config.top_p == 1.0
        assert config.stream is False

    def test_model_config_to_dict(self):
        """Test converting config to dictionary."""
        config = ModelConfig(
            temperature=0.7,
            max_tokens=100,
            top_p=0.8,
            stream=True,
            extra={"custom_param": "value"},
        )

        expected = {
            "temperature": 0.7,
            "max_tokens": 100,
            "top_p": 0.8,
            "custom_param": "value",
        }

        assert config.to_dict() == expected

    def test_model_config_to_dict_with_none_values(self):
        """Test converting config to dictionary with default values."""
        config = ModelConfig()

        expected = {}

        assert config.to_dict() == expected


class TestLLMResponse:
    """Test cases for LLMResponse class."""

    def test_llm_response_creation(self):
        """Test creating LLM response."""
        response = LLMResponse(
            content="Hello world",
            model="test-model",
            usage=Usage(prompt_tokens=10, completion_tokens=20),
            finish_reason="stop",
            tool_calls=[{"id": "call_123", "function": {"name": "test"}}],
        )

        assert response.content == "Hello world"
        assert response.model == "test-model"
        assert response.usage.prompt_tokens == 10
        assert response.finish_reason == "stop"
        assert response.has_tool_calls is True

    def test_llm_response_has_tool_calls(self):
        """Test has_tool_calls property."""
        response = LLMResponse(
            content="Hello", model="test-model", usage=Usage(), tool_calls=[]
        )

        assert response.has_tool_calls is False

        response.tool_calls = [{"id": "call_123", "function": {"name": "test"}}]
        assert response.has_tool_calls is True

    def test_llm_response_to_message(self):
        """Test converting response to message."""
        response = LLMResponse(
            content="Hello world",
            model="test-model",
            usage=Usage(),
            tool_calls=[{"id": "call_123", "function": {"name": "test"}}],
        )

        message = response.to_message()

        assert message.role == "assistant"
        assert message.content == "Hello world"
        assert message.tool_calls == [{"id": "call_123", "function": {"name": "test"}}]


class TestStreamChunk:
    """Test cases for StreamChunk class."""

    def test_stream_chunk_creation(self):
        """Test creating stream chunk."""
        chunk = StreamChunk(
            content="test",
            delta="test",
            finish_reason="stop",
            usage=Usage(prompt_tokens=5, completion_tokens=10),
            index=0,
        )

        assert chunk.content == "test"
        assert chunk.delta == "test"
        assert chunk.finish_reason == "stop"
        assert chunk.usage.prompt_tokens == 5
        assert chunk.index == 0
        assert chunk.is_final is True

    def test_stream_chunk_is_final(self):
        """Test is_final property."""
        chunk = StreamChunk(finish_reason=None)
        assert chunk.is_final is False

        chunk.finish_reason = "stop"
        assert chunk.is_final is True


class TestResolveEffort:
    """Test cases for the reasoning effort clamping policy."""

    def test_none_requested_returns_none(self):
        assert resolve_effort(None, supported=["low", "high"]) is None

    def test_supported_level_passes_through(self):
        assert resolve_effort("high", supported=["low", "medium", "high"]) == "high"

    def test_clamps_down_to_nearest_supported(self):
        # "xhigh" is above everything this model supports -> "high"
        assert resolve_effort("xhigh", supported=["none", "low", "high"]) == "high"

    def test_clamps_up_when_nothing_below(self):
        # Always-on model: "none" cannot be honoured, clamp to the lowest level
        assert resolve_effort("none", supported=["low", "high", "max"]) == "low"

    def test_clamps_to_cheaper_side(self):
        # "medium" sits between "low" and "high": prefer the cheaper level
        assert resolve_effort("medium", supported=["low", "high"]) == "low"

    def test_unknown_effort_falls_back_to_default(self):
        assert (
            resolve_effort(
                "extreme", supported=["low", "medium", "high"], default="medium"
            )
            == "medium"
        )

    def test_unknown_effort_without_default_returns_none(self):
        assert resolve_effort("extreme", supported=["low", "high"]) is None

    def test_unknown_supported_list_is_passthrough(self):
        # No capability information -> send the value untouched
        assert resolve_effort("medium", supported=None) == "medium"
        assert resolve_effort("medium", supported=[]) == "medium"

    def test_non_ladder_supported_values_are_ignored(self):
        assert resolve_effort("high", supported=["weird", "low", "high"]) == "high"

    def test_case_and_whitespace_normalised(self):
        assert resolve_effort("  HIGH ", supported=["low", "high"]) == "high"

    def test_provider_helper_resolves_for_model(self):
        provider = ConcreteProvider(model="test-model")
        config = ModelConfig(reasoning_effort="xhigh")
        assert provider._resolve_effort(config, ["low", "high"]) == "high"

    def test_provider_helper_returns_none_when_unset(self):
        provider = ConcreteProvider(model="test-model")
        assert provider._resolve_effort(ModelConfig(), ["low", "high"]) is None


class TestModelConfigReasoning:
    """Test cases for reasoning fields on ModelConfig."""

    def test_to_dict_includes_reasoning_fields(self):
        config = ModelConfig(reasoning_effort="low", thinking_budget=2048)

        data = config.to_dict()

        assert data["reasoning_effort"] == "low"
        assert data["thinking_budget"] == 2048

    def test_to_dict_omits_unset_reasoning_fields(self):
        data = ModelConfig().to_dict()

        assert "reasoning_effort" not in data
        assert "thinking_budget" not in data

    def test_merge_config_preserves_reasoning_fields(self):
        provider = ConcreteProvider(
            model="test-model",
            default_config=ModelConfig(reasoning_effort="high"),
        )

        merged = provider._merge_config(ModelConfig())

        assert merged.reasoning_effort == "high"

    def test_merge_config_overrides_reasoning_effort(self):
        provider = ConcreteProvider(
            model="test-model",
            default_config=ModelConfig(reasoning_effort="high"),
        )

        merged = provider._merge_config(ModelConfig(reasoning_effort="none"))

        assert merged.reasoning_effort == "none"

    def test_merge_config_preserves_thinking_budget(self):
        provider = ConcreteProvider(
            model="test-model",
            default_config=ModelConfig(thinking_budget=4096),
        )

        merged = provider._merge_config(ModelConfig())

        assert merged.thinking_budget == 4096

    def test_validate_config_accepts_valid_effort(self):
        provider = ConcreteProvider(model="test-model")
        assert provider.validate_config(ModelConfig(reasoning_effort="xhigh")) is True

    def test_validate_config_rejects_zero_thinking_budget(self):
        provider = ConcreteProvider(model="test-model")
        assert provider.validate_config(ModelConfig(thinking_budget=0)) is False

    def test_validate_config_flags_unknown_effort_without_failing(self):
        # Clamp + warn policy: an unknown effort must not invalidate the config
        provider = ConcreteProvider(model="test-model")
        assert provider.validate_config(ModelConfig(reasoning_effort="??")) is True


class TestModelPricingCalculation:
    """Test cases for the updated ModelPricing.calculate_cost."""

    def test_cached_tokens_billed_at_cached_rate(self):
        """OpenAI semantics: cached tokens are inside prompt_tokens."""
        pricing = ModelPricing(
            input_cost_per_million=8.0,
            output_cost_per_million=40.0,
            cached_input_cost_per_million=0.40,
        )
        # 1M prompt of which 900K is cached, 500K output
        cost = pricing.calculate_cost(
            Usage(
                prompt_tokens=1_000_000,
                completion_tokens=500_000,
                cached_tokens=900_000,
            )
        )

        assert cost.input_cost == pytest.approx((100_000 / 1e6) * 8.0)
        assert cost.cached_input_cost == pytest.approx((900_000 / 1e6) * 0.40)
        assert cost.output_cost == pytest.approx((500_000 / 1e6) * 40.0)
        # Cached tokens are not charged twice (once at base rate, once cached)
        assert cost.total_cost == pytest.approx(
            (100_000 / 1e6) * 8.0 + (900_000 / 1e6) * 0.40 + (500_000 / 1e6) * 40.0
        )

    def test_cached_tokens_outside_prompt(self):
        """Anthropic semantics: cache reads are reported separately."""
        pricing = ModelPricing(
            input_cost_per_million=2.0,
            output_cost_per_million=10.0,
            cached_input_cost_per_million=0.10,
            cached_tokens_included_in_prompt=False,
        )
        cost = pricing.calculate_cost(
            Usage(prompt_tokens=100_000, completion_tokens=10_000, cached_tokens=50_000)
        )

        assert cost.input_cost == pytest.approx((100_000 / 1e6) * 2.0)
        assert cost.cached_input_cost == pytest.approx((50_000 / 1e6) * 0.10)

    def test_cache_write_tokens_billed(self):
        pricing = ModelPricing(
            input_cost_per_million=2.0,
            output_cost_per_million=10.0,
            cache_write_cost_per_million=2.50,
        )
        cost = pricing.calculate_cost(
            Usage(prompt_tokens=100_000, cache_write_tokens=200_000)
        )

        assert cost.cache_write_cost == pytest.approx((200_000 / 1e6) * 2.50)
        assert cost.total_cost == pytest.approx(
            (100_000 / 1e6) * 2.0 + (200_000 / 1e6) * 2.50
        )

    def test_long_context_tier_applied_above_threshold(self):
        pricing = ModelPricing(
            input_cost_per_million=8.0,
            output_cost_per_million=40.0,
            long_context_threshold_tokens=272_000,
            long_context_input_cost_per_million=16.0,
            long_context_output_cost_per_million=60.0,
        )
        cost = pricing.calculate_cost(
            Usage(prompt_tokens=300_000, completion_tokens=100_000)
        )

        assert cost.input_cost == pytest.approx((300_000 / 1e6) * 16.0)
        assert cost.output_cost == pytest.approx((100_000 / 1e6) * 60.0)

    def test_standard_tier_below_threshold(self):
        pricing = ModelPricing(
            input_cost_per_million=8.0,
            output_cost_per_million=40.0,
            long_context_threshold_tokens=272_000,
            long_context_input_cost_per_million=16.0,
            long_context_output_cost_per_million=60.0,
        )
        cost = pricing.calculate_cost(
            Usage(prompt_tokens=100_000, completion_tokens=100_000)
        )

        assert cost.input_cost == pytest.approx((100_000 / 1e6) * 8.0)
        assert cost.output_cost == pytest.approx((100_000 / 1e6) * 40.0)

    def test_usage_addition_carries_cache_write_tokens(self):
        result = Usage(cache_write_tokens=100) + Usage(cache_write_tokens=50)
        assert result.cache_write_tokens == 150

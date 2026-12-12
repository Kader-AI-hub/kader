"""
Unit tests for the OpenAI-Compatible provider.
"""

from kader.providers.base import (
    LLMResponse,
    Message,
    ModelConfig,
    Usage,
)
from kader.providers.openai_compatible import (
    BUNDLE_PROVIDERS,
    DEEPSEEK_V4_MODELS,
    GROQ_PRICING,
    MOONSHOT_PRICING,
    OPENAI_PRICING,
    OPENCODE_PRICING,
    OPENROUTER_PRICING,
    PROVIDER_PRICING,
    ZAI_PRICING,
    OpenAICompatibleProvider,
    OpenAIProviderConfig,
    _detect_provider,
)


class TestOpenAICompatibleProviderInit:
    """Test cases for OpenAICompatibleProvider initialization."""

    def test_initialization_with_model(self):
        """Test provider initialization with model only."""
        provider = OpenAICompatibleProvider(
            model="gpt-4o",
            provider_config=OpenAIProviderConfig(api_key="test-key"),
        )
        assert provider.model == "gpt-4o"

    def test_initialization_with_config(self):
        """Test provider initialization with default config."""
        config = ModelConfig(temperature=0.7, max_tokens=100)
        provider = OpenAICompatibleProvider(
            model="gpt-4o",
            provider_config=OpenAIProviderConfig(api_key="test-key"),
            default_config=config,
        )

        assert provider.model == "gpt-4o"
        assert provider._default_config == config

    def test_initialization_with_provider_config(self):
        """Test provider initialization with provider config."""
        provider_config = OpenAIProviderConfig(
            api_key="test-key",
            base_url="https://api.example.com/v1",
        )
        provider = OpenAICompatibleProvider(
            model="gpt-4o",
            provider_config=provider_config,
        )

        assert provider.model == "gpt-4o"
        assert provider._provider_config.api_key == "test-key"
        assert provider._provider_config.base_url == "https://api.example.com/v1"

    def test_repr(self):
        """Test string representation."""
        provider = OpenAICompatibleProvider(
            model="gpt-4o",
            provider_config=OpenAIProviderConfig(api_key="test-key"),
        )
        assert repr(provider) == "OpenAICompatibleProvider(model='gpt-4o')"


class TestProviderDetection:
    """Test cases for provider detection."""

    def test_detect_openai_by_model(self):
        """Test detecting OpenAI by model name."""
        assert _detect_provider(None, "gpt-4o") == "openai"
        assert _detect_provider(None, "gpt-3.5-turbo") == "openai"

    def test_detect_moonshot_by_model(self):
        """Test detecting Moonshot by model name."""
        assert _detect_provider(None, "kimi-k2.5") == "moonshot"
        assert _detect_provider(None, "moonshot-v1-8k") == "moonshot"

    def test_detect_moonshot_by_url(self):
        """Test detecting Moonshot by base URL."""
        assert _detect_provider("https://api.moonshot.cn/v1", "model") == "moonshot"

    def test_detect_zai_by_model(self):
        """Test detecting Z.ai by model name."""
        assert _detect_provider(None, "glm-5") == "zai"
        assert _detect_provider(None, "glm-4") == "zai"

    def test_detect_zai_by_url(self):
        """Test detecting Z.ai by base URL."""
        assert _detect_provider("https://api.z.ai/api/paas/v4/", "model") == "zai"

    def test_detect_openrouter_by_url(self):
        """Test detecting OpenRouter by base URL."""
        assert _detect_provider("https://openrouter.ai/api/v1", "model") == "openrouter"

    def test_detect_openrouter_by_model(self):
        """Test detecting OpenRouter by model name (contains /)."""
        assert _detect_provider(None, "anthropic/claude-3.5-sonnet") == "openrouter"
        assert _detect_provider(None, "openai/gpt-4o") == "openrouter"
        assert _detect_provider(None, "google/gemini-1.5-pro") == "openrouter"

    def test_detect_opencode_by_url(self):
        """Test detecting OpenCode by base URL."""
        assert _detect_provider("https://opencode.ai/zen/v1", "model") == "opencode"

    def test_detect_opencode_go_by_url(self):
        """Test detecting OpenCode Go by base URL."""
        assert (
            _detect_provider("https://opencode.ai/zen/go/v1", "model") == "opencode_go"
        )

    def test_detect_groq_by_url(self):
        """Test detecting Groq by base URL."""
        assert _detect_provider("https://api.groq.com/openai/v1", "model") == "groq"

    def test_detect_unknown(self):
        """Test unknown provider detection."""
        assert _detect_provider(None, "unknown-model") == "unknown"


class TestOpenAICompatibleProviderConvertMessages:
    """Test cases for message conversion."""

    def test_convert_simple_messages(self):
        """Test converting simple messages."""
        provider = OpenAICompatibleProvider(
            model="gpt-4o",
            provider_config=OpenAIProviderConfig(api_key="test-key"),
        )
        messages = [
            Message.system("You are a helpful assistant."),
            Message.user("Hello!"),
            Message.assistant("Hi there!"),
        ]

        converted = provider._convert_messages(messages)

        assert len(converted) == 3
        assert converted[0]["role"] == "system"
        assert converted[0]["content"] == "You are a helpful assistant."
        assert converted[1]["role"] == "user"
        assert converted[1]["content"] == "Hello!"
        assert converted[2]["role"] == "assistant"
        assert converted[2]["content"] == "Hi there!"

    def test_convert_tool_message(self):
        """Test converting tool message."""
        provider = OpenAICompatibleProvider(
            model="gpt-4o",
            provider_config=OpenAIProviderConfig(api_key="test-key"),
        )
        messages = [
            Message.tool("call_123", "Tool result content"),
        ]

        converted = provider._convert_messages(messages)

        assert len(converted) == 1
        assert converted[0]["role"] == "tool"
        assert converted[0]["content"] == "Tool result content"
        assert converted[0]["tool_call_id"] == "call_123"


class TestOpenAICompatibleProviderConvertConfig:
    """Test cases for config conversion."""

    def test_convert_default_config(self):
        """Test converting default config."""
        provider = OpenAICompatibleProvider(
            model="gpt-4o",
            provider_config=OpenAIProviderConfig(api_key="test-key"),
        )
        config = ModelConfig()

        params = provider._convert_config_to_params(config)

        # Default values should not be included
        assert "temperature" not in params
        assert "max_tokens" not in params
        assert "top_p" not in params

    def test_convert_custom_config(self):
        """Test converting custom config."""
        provider = OpenAICompatibleProvider(
            model="gpt-4o",
            provider_config=OpenAIProviderConfig(api_key="test-key"),
        )
        config = ModelConfig(
            temperature=0.7,
            max_tokens=100,
            top_p=0.9,
            top_k=50,
            stop_sequences=["END"],
            seed=42,
            frequency_penalty=0.5,
            presence_penalty=0.3,
        )

        params = provider._convert_config_to_params(config)

        assert params["temperature"] == 0.7
        assert params["max_tokens"] == 100
        assert params["top_p"] == 0.9
        assert params["top_k"] == 50
        assert params["stop"] == ["END"]
        assert params["seed"] == 42
        assert params["frequency_penalty"] == 0.5
        assert params["presence_penalty"] == 0.3

    def test_convert_config_with_tools(self):
        """Test converting config with tools."""
        provider = OpenAICompatibleProvider(
            model="gpt-4o",
            provider_config=OpenAIProviderConfig(api_key="test-key"),
        )
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the weather",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        config = ModelConfig(tools=tools, tool_choice="auto")

        params = provider._convert_config_to_params(config)

        assert params["tools"] == tools
        assert params["tool_choice"] == "auto"

    def test_convert_config_with_response_format(self):
        """Test converting config with response format."""
        provider = OpenAICompatibleProvider(
            model="gpt-4o",
            provider_config=OpenAIProviderConfig(api_key="test-key"),
        )
        config = ModelConfig(response_format={"type": "json_object"})

        params = provider._convert_config_to_params(config)

        assert params["response_format"] == {"type": "json_object"}


class TestOpenAICompatibleProviderEstimateCost:
    """Test cases for cost estimation."""

    def test_estimate_cost_openai_model(self):
        """Test estimating cost for OpenAI model."""
        provider = OpenAICompatibleProvider(
            model="gpt-4o",
            provider_config=OpenAIProviderConfig(api_key="test-key"),
        )
        usage = Usage(prompt_tokens=1000, completion_tokens=500)

        cost = provider.estimate_cost(usage)

        # gpt-4o: $2.50/M input, $10.00/M output
        expected_input = (1000 / 1_000_000) * 2.50
        expected_output = (500 / 1_000_000) * 10.00
        expected_total = expected_input + expected_output

        assert abs(cost.input_cost - expected_input) < 1e-9
        assert abs(cost.output_cost - expected_output) < 1e-9
        assert abs(cost.total_cost - expected_total) < 1e-9

    def test_estimate_cost_moonshot_model(self):
        """Test estimating cost for Moonshot model."""
        provider = OpenAICompatibleProvider(
            model="kimi-k2.5",
            provider_config=OpenAIProviderConfig(
                api_key="test",
                base_url="https://api.moonshot.cn/v1",
            ),
        )
        usage = Usage(prompt_tokens=1000, completion_tokens=500)

        cost = provider.estimate_cost(usage)

        # kimi-k2.5: $1.50/M input, $1.50/M output
        expected_input = (1000 / 1_000_000) * 1.50
        expected_output = (500 / 1_000_000) * 1.50
        expected_total = expected_input + expected_output

        assert abs(cost.input_cost - expected_input) < 1e-9
        assert abs(cost.output_cost - expected_output) < 1e-9
        assert abs(cost.total_cost - expected_total) < 1e-9

    def test_estimate_cost_zai_model(self):
        """Test estimating cost for Z.ai model."""
        provider = OpenAICompatibleProvider(
            model="glm-5",
            provider_config=OpenAIProviderConfig(
                api_key="test",
                base_url="https://api.z.ai/api/paas/v4/",
            ),
        )
        usage = Usage(prompt_tokens=1000, completion_tokens=500)

        cost = provider.estimate_cost(usage)

        # glm-5: $1.00/M input, $1.00/M output
        expected_input = (1000 / 1_000_000) * 1.00
        expected_output = (500 / 1_000_000) * 1.00
        expected_total = expected_input + expected_output

        assert abs(cost.input_cost - expected_input) < 1e-9
        assert abs(cost.output_cost - expected_output) < 1e-9
        assert abs(cost.total_cost - expected_total) < 1e-9

    def test_estimate_cost_openrouter_model(self):
        """Test estimating cost for OpenRouter model."""
        provider = OpenAICompatibleProvider(
            model="anthropic/claude-3.5-sonnet",
            provider_config=OpenAIProviderConfig(
                api_key="test",
                base_url="https://openrouter.ai/api/v1",
            ),
        )
        usage = Usage(prompt_tokens=1000, completion_tokens=500)

        cost = provider.estimate_cost(usage)

        # anthropic/claude-3.5-sonnet: $3.00/M input, $15.00/M output
        expected_input = (1000 / 1_000_000) * 3.00
        expected_output = (500 / 1_000_000) * 15.00
        expected_total = expected_input + expected_output

        assert abs(cost.input_cost - expected_input) < 1e-9
        assert abs(cost.output_cost - expected_output) < 1e-9
        assert abs(cost.total_cost - expected_total) < 1e-9

    def test_estimate_cost_opencode_model(self):
        """Test estimating cost for OpenCode Zen model."""
        provider = OpenAICompatibleProvider(
            model="claude-sonnet-4-5",
            provider_config=OpenAIProviderConfig(
                api_key="test",
                base_url="https://opencode.ai/zen/v1",
            ),
        )
        usage = Usage(prompt_tokens=1000, completion_tokens=500)

        cost = provider.estimate_cost(usage)

        # claude-sonnet-4-5: $3.00/M input, $15.00/M output
        expected_input = (1000 / 1_000_000) * 3.00
        expected_output = (500 / 1_000_000) * 15.00
        expected_total = expected_input + expected_output

        assert abs(cost.input_cost - expected_input) < 1e-9
        assert abs(cost.output_cost - expected_output) < 1e-9
        assert abs(cost.total_cost - expected_total) < 1e-9

    def test_estimate_cost_opencode_go_model(self):
        """Test estimating cost for OpenCode Go model."""
        provider = OpenAICompatibleProvider(
            model="glm-5.1",
            provider_config=OpenAIProviderConfig(
                api_key="test",
                base_url="https://opencode.ai/zen/go/v1",
            ),
        )
        usage = Usage(prompt_tokens=1000, completion_tokens=500)

        cost = provider.estimate_cost(usage)

        # OpenCode Go is subscription-based, no per-token cost
        assert cost.input_cost == 0.0
        assert cost.output_cost == 0.0
        assert cost.total_cost == 0.0

    def test_estimate_cost_groq_model(self):
        """Test estimating cost for Groq model."""
        provider = OpenAICompatibleProvider(
            model="llama-3.3-70b-versatile",
            provider_config=OpenAIProviderConfig(
                api_key="test",
                base_url="https://api.groq.com/openai/v1",
            ),
        )
        usage = Usage(prompt_tokens=1000, completion_tokens=500)

        cost = provider.estimate_cost(usage)

        # llama-3.3-70b-versatile: $0.59/M input, $0.79/M output
        expected_input = (1000 / 1_000_000) * 0.59
        expected_output = (500 / 1_000_000) * 0.79
        expected_total = expected_input + expected_output

        assert abs(cost.input_cost - expected_input) < 1e-9
        assert abs(cost.output_cost - expected_output) < 1e-9
        assert abs(cost.total_cost - expected_total) < 1e-9

    def test_estimate_cost_zero_usage(self):
        """Test estimating cost with zero usage."""
        provider = OpenAICompatibleProvider(
            model="gpt-4o",
            provider_config=OpenAIProviderConfig(api_key="test-key"),
        )
        usage = Usage(prompt_tokens=0, completion_tokens=0)

        cost = provider.estimate_cost(usage)

        assert cost.input_cost == 0.0
        assert cost.output_cost == 0.0
        assert cost.total_cost == 0.0


class TestOpenAICompatibleProviderCountTokens:
    """Test cases for token counting."""

    def test_count_tokens_string(self):
        """Test counting tokens in a string."""
        provider = OpenAICompatibleProvider(
            model="gpt-4o",
            provider_config=OpenAIProviderConfig(api_key="test-key"),
        )
        text = "Hello, world! This is a test."

        tokens = provider.count_tokens(text)

        # Approximate: ~4 chars per token
        assert tokens == len(text) // 4

    def test_count_tokens_messages(self):
        """Test counting tokens in messages."""
        provider = OpenAICompatibleProvider(
            model="gpt-4o",
            provider_config=OpenAIProviderConfig(api_key="test-key"),
        )
        messages = [
            Message.user("Hello"),
            Message.assistant("Hi there"),
        ]

        tokens = provider.count_tokens(messages)

        total_chars = len("Hello") + len("Hi there")
        assert tokens == total_chars // 4


class TestOpenAICompatibleProviderModelInfo:
    """Test cases for model info."""

    def test_get_model_info_openai(self):
        """Test getting model info for OpenAI model."""
        provider = OpenAICompatibleProvider(
            model="gpt-4o",
            provider_config=OpenAIProviderConfig(api_key="test-key"),
        )
        model_info = provider.get_model_info()

        assert model_info is not None
        assert model_info.name == "gpt-4o"
        assert model_info.provider == "openai"
        assert model_info.supports_tools is True
        assert model_info.supports_streaming is True
        assert model_info.supports_vision is True  # gpt-4o has vision

    def test_get_model_info_moonshot(self):
        """Test getting model info for Moonshot model."""
        provider = OpenAICompatibleProvider(
            model="kimi-k2.5",
            provider_config=OpenAIProviderConfig(
                api_key="test",
                base_url="https://api.moonshot.cn/v1",
            ),
        )
        model_info = provider.get_model_info()

        assert model_info is not None
        assert model_info.name == "kimi-k2.5"
        assert model_info.provider == "moonshot"

    def test_get_model_info_openrouter(self):
        """Test getting model info for OpenRouter model."""
        provider = OpenAICompatibleProvider(
            model="anthropic/claude-3.5-sonnet",
            provider_config=OpenAIProviderConfig(
                api_key="test",
                base_url="https://openrouter.ai/api/v1",
            ),
        )
        model_info = provider.get_model_info()

        assert model_info is not None
        assert model_info.name == "anthropic/claude-3.5-sonnet"
        assert model_info.provider == "openrouter"
        assert model_info.supports_tools is True
        assert model_info.supports_streaming is True

    def test_get_model_info_opencode(self):
        """Test getting model info for OpenCode Zen model."""
        provider = OpenAICompatibleProvider(
            model="claude-sonnet-4-5",
            provider_config=OpenAIProviderConfig(
                api_key="test",
                base_url="https://opencode.ai/zen/v1",
            ),
        )
        model_info = provider.get_model_info()

        assert model_info is not None
        assert model_info.name == "claude-sonnet-4-5"
        assert model_info.provider == "opencode"
        assert model_info.supports_tools is True
        assert model_info.supports_streaming is True

    def test_get_model_info_opencode_go(self):
        """Test getting model info for OpenCode Go model."""
        provider = OpenAICompatibleProvider(
            model="glm-5.1",
            provider_config=OpenAIProviderConfig(
                api_key="test",
                base_url="https://opencode.ai/zen/go/v1",
            ),
        )
        model_info = provider.get_model_info()

        assert model_info is not None
        assert model_info.name == "glm-5.1"
        assert model_info.provider == "opencode_go"
        assert model_info.supports_tools is True
        assert model_info.supports_streaming is True

    def test_get_model_info_groq(self):
        """Test getting model info for Groq model."""
        provider = OpenAICompatibleProvider(
            model="llama-3.3-70b-versatile",
            provider_config=OpenAIProviderConfig(
                api_key="test",
                base_url="https://api.groq.com/openai/v1",
            ),
        )
        model_info = provider.get_model_info()

        assert model_info is not None
        assert model_info.name == "llama-3.3-70b-versatile"
        assert model_info.provider == "groq"
        assert model_info.supports_tools is True
        assert model_info.supports_streaming is True

    def test_get_model_info_context_window(self):
        """Test context window sizes."""
        # Test GPT-4 32k
        provider_32k = OpenAICompatibleProvider(
            model="gpt-4-32k",
            provider_config=OpenAIProviderConfig(api_key="test-key"),
        )
        info_32k = provider_32k.get_model_info()
        assert info_32k.context_window == 32768

        # Test model with 8k in name
        provider_8k = OpenAICompatibleProvider(
            model="moonshot-v1-8k",
            provider_config=OpenAIProviderConfig(api_key="test-key"),
        )
        info_8k = provider_8k.get_model_info()
        assert info_8k.context_window == 8192


class TestOpenAIProviderConfig:
    """Test cases for OpenAIProviderConfig."""

    def test_config_creation(self):
        """Test creating config with all parameters."""
        config = OpenAIProviderConfig(
            api_key="test-key",
            base_url="https://api.example.com/v1",
            timeout=30.0,
            max_retries=5,
            default_headers={"X-Custom": "header"},
        )

        assert config.api_key == "test-key"
        assert config.base_url == "https://api.example.com/v1"
        assert config.timeout == 30.0
        assert config.max_retries == 5
        assert config.default_headers == {"X-Custom": "header"}

    def test_config_defaults(self):
        """Test config with default values."""
        config = OpenAIProviderConfig(api_key="test-key")

        assert config.api_key == "test-key"
        assert config.base_url is None
        assert config.timeout == 60.0
        assert config.max_retries == 3
        assert config.default_headers is None


class TestPricingData:
    """Test cases for pricing data."""

    def test_openai_pricing_exists(self):
        """Test that OpenAI pricing data exists for known models."""
        assert "gpt-4o" in OPENAI_PRICING
        assert "gpt-4o-mini" in OPENAI_PRICING
        assert "gpt-4-turbo" in OPENAI_PRICING
        assert "gpt-4" in OPENAI_PRICING
        assert "gpt-3.5-turbo" in OPENAI_PRICING

    def test_moonshot_pricing_exists(self):
        """Test that Moonshot pricing data exists for known models."""
        assert "kimi-k2.5" in MOONSHOT_PRICING
        assert "moonshot-v1-8k" in MOONSHOT_PRICING
        assert "moonshot-v1-32k" in MOONSHOT_PRICING
        assert "moonshot-v1-128k" in MOONSHOT_PRICING

    def test_zai_pricing_exists(self):
        """Test that Z.ai pricing data exists for known models."""
        assert "glm-5" in ZAI_PRICING
        assert "glm-4" in ZAI_PRICING
        assert "glm-4-plus" in ZAI_PRICING
        assert "glm-4-air" in ZAI_PRICING
        assert "glm-4-flash" in ZAI_PRICING

    def test_openrouter_pricing_exists(self):
        """Test that OpenRouter pricing data exists for known models."""
        assert "anthropic/claude-3.5-sonnet" in OPENROUTER_PRICING
        assert "openai/gpt-4o" in OPENROUTER_PRICING
        assert "google/gemini-1.5-pro" in OPENROUTER_PRICING
        assert "meta-llama/llama-3.3-70b-instruct" in OPENROUTER_PRICING
        assert "deepseek/deepseek-chat" in OPENROUTER_PRICING

    def test_opencode_pricing_exists(self):
        """Test that OpenCode Zen pricing data exists for known models."""
        assert "claude-sonnet-4-5" in OPENCODE_PRICING
        assert "claude-opus-4-6" in OPENCODE_PRICING
        assert "gpt-5.2" in OPENCODE_PRICING
        assert "gemini-3-pro" in OPENCODE_PRICING
        assert "kimi-k2.5" in OPENCODE_PRICING
        assert "glm-4.7" in OPENCODE_PRICING

    def test_opencode_go_is_a_bundle_without_rate_card(self):
        """OpenCode Go is a subscription bundle: no per-token pricing table."""
        assert "opencode_go" not in PROVIDER_PRICING
        assert "opencode_go" in BUNDLE_PROVIDERS

        provider = OpenAICompatibleProvider(
            model="glm-5.1",
            provider_config=OpenAIProviderConfig(
                api_key="test",
                base_url="https://opencode.ai/zen/go/v1",
            ),
        )
        # Zero cost, and no fall-through to Z.ai's rate card for the same id
        cost = provider.estimate_cost(
            Usage(prompt_tokens=1_000_000, completion_tokens=1_000_000)
        )
        assert cost.total_cost == 0.0
        assert provider.get_model_info().pricing is None

    def test_groq_pricing_exists(self):
        """Test that Groq pricing data exists for known models."""
        assert "llama-3.3-70b-versatile" in GROQ_PRICING
        assert "meta-llama/llama-4-scout-17b-16e-instruct" in GROQ_PRICING
        assert "meta-llama/llama-4-maverick-17b-128e-instruct" in GROQ_PRICING
        assert "qwen-3-32b" in GROQ_PRICING
        assert "gpt-oss-20b" in GROQ_PRICING
        assert "kimi-k2-0905" in GROQ_PRICING

    def test_pricing_format(self):
        """Test that pricing data has correct format."""
        for model_name, pricing in OPENAI_PRICING.items():
            assert hasattr(pricing, "input_cost_per_million")
            assert hasattr(pricing, "output_cost_per_million")
            assert pricing.input_cost_per_million >= 0
            assert pricing.output_cost_per_million >= 0


class TestReasoningEffortParams:
    """Test cases for catalog-driven reasoning effort parameters."""

    @staticmethod
    def _provider(model: str) -> OpenAICompatibleProvider:
        return OpenAICompatibleProvider(
            model=model,
            provider_config=OpenAIProviderConfig(api_key="test-key"),
        )

    # -- DeepSeek V4: thinking enabled explicitly, effort defaults to high --

    def test_deepseek_default(self):
        """DeepSeek V4 enables thinking and defaults to high effort."""
        provider = self._provider("deepseek-v4-pro")
        kwargs = provider._build_reasoning_kwargs(ModelConfig())
        assert kwargs["reasoning_effort"] == "high"
        assert kwargs["extra_body"] == {"thinking": {"type": "enabled"}}

    def test_deepseek_custom_effort(self):
        """A requested effort is passed through for DeepSeek V4."""
        provider = self._provider("deepseek-v4-pro")
        kwargs = provider._build_reasoning_kwargs(ModelConfig(reasoning_effort="low"))
        assert kwargs["reasoning_effort"] == "low"
        assert kwargs["extra_body"] == {"thinking": {"type": "enabled"}}

    def test_deepseek_default_when_unset(self):
        """Unset effort still resolves to the model default (high)."""
        provider = self._provider("deepseek-v4-flash")
        kwargs = provider._build_reasoning_kwargs(ModelConfig(reasoning_effort=None))
        assert kwargs["reasoning_effort"] == "high"

    # -- OpenAI reasoning models ------------------------------------------

    def test_non_reasoning_model_sends_nothing(self):
        """Models outside the catalog (gpt-4o) send no reasoning params."""
        provider = self._provider("gpt-4o")
        config = ModelConfig(reasoning_effort="high")
        assert provider._build_reasoning_kwargs(config) == {}

    def test_openai_reasoning_model_unset_sends_nothing(self):
        """No effort requested -> the server default applies, nothing sent."""
        provider = self._provider("gpt-6.3-astra")
        assert provider._build_reasoning_kwargs(ModelConfig()) == {}

    def test_openai_reasoning_model_with_effort(self):
        """A supported effort level is sent as reasoning_effort."""
        provider = self._provider("gpt-6.3-astra")
        config = ModelConfig(reasoning_effort="xhigh")
        assert provider._build_reasoning_kwargs(config) == {"reasoning_effort": "xhigh"}

    def test_effort_clamped_to_supported_level(self):
        """'minimal' is not on the OpenAI ladder, so it clamps to 'low'."""
        provider = self._provider("gpt-6.3-astra")
        config = ModelConfig(reasoning_effort="minimal")
        kwargs = provider._build_reasoning_kwargs(config)
        assert kwargs["reasoning_effort"] == "low"

    # -- Z.ai (GLM) --------------------------------------------------------

    def test_zai_glm_always_on_sends_default_effort(self):
        """GLM-5.3 thinking cannot be disabled: always send effort + enable."""
        provider = self._provider("glm-5.3")
        kwargs = provider._build_reasoning_kwargs(ModelConfig())
        assert kwargs["reasoning_effort"] == "max"
        assert kwargs["extra_body"] == {"thinking": {"type": "enabled"}}

    def test_zai_glm_effort_clamped_to_three_levels(self):
        """GLM-5.3 accepts low/high/max only -> 'medium' clamps to 'low'."""
        provider = self._provider("glm-5.3")
        config = ModelConfig(reasoning_effort="medium")
        kwargs = provider._build_reasoning_kwargs(config)
        assert kwargs["reasoning_effort"] == "low"

    def test_zai_legacy_model_without_request_sends_nothing(self):
        """GLM-5.1 thinking is switchable: no request means no parameters."""
        provider = self._provider("glm-5.1")
        assert provider._build_reasoning_kwargs(ModelConfig()) == {}

    # -- OpenRouter / unknown models ---------------------------------------

    def test_openrouter_uses_reasoning_parameter(self):
        """OpenRouter normalises effort through the `reasoning` parameter."""
        provider = self._provider("openai/gpt-6.3-astra")
        config = ModelConfig(reasoning_effort="high")
        kwargs = provider._build_reasoning_kwargs(config)
        assert kwargs == {"extra_body": {"reasoning": {"effort": "high"}}}

    def test_unknown_model_sends_nothing(self):
        """A model Kader has no data for never receives reasoning params."""
        provider = self._provider("some-future-model")
        config = ModelConfig(reasoning_effort="high")
        assert provider._build_reasoning_kwargs(config) == {}

    # -- Merging into request params ---------------------------------------

    def test_params_include_reasoning_effort(self):
        """_convert_config_to_params carries the resolved effort."""
        provider = self._provider("gpt-6.3-astra")
        config = ModelConfig(reasoning_effort="high")
        params = provider._convert_config_to_params(config)
        assert params["reasoning_effort"] == "high"

    def test_explicit_extra_wins_over_derived_reasoning(self):
        """config.extra is an escape hatch and takes precedence."""
        provider = self._provider("deepseek-v4-pro")
        config = ModelConfig(
            reasoning_effort="low",
            extra={"reasoning_effort": "high"},
        )
        params = provider._convert_config_to_params(config)
        assert params["reasoning_effort"] == "high"

    def test_extra_body_is_merged_not_replaced(self):
        """A user-supplied extra_body merges with the thinking block."""
        provider = self._provider("deepseek-v4-pro")
        config = ModelConfig(extra={"extra_body": {"thinking": {"type": "disabled"}}})
        params = provider._convert_config_to_params(config)
        assert params["extra_body"]["thinking"] == {"type": "disabled"}
        assert params["reasoning_effort"] == "high"

    def test_convert_messages_with_reasoning_content(self):
        """Test _convert_messages includes reasoning_content when present."""
        provider = OpenAICompatibleProvider(
            model="deepseek-v4-pro",
            provider_config=OpenAIProviderConfig(api_key="test-key"),
        )
        messages = [
            Message.user("Hello!"),
            Message.assistant("Hi!", reasoning_content="Let me think about that..."),
        ]
        converted = provider._convert_messages(messages)
        assert len(converted) == 2
        assert converted[0]["role"] == "user"
        assert "reasoning_content" not in converted[0]
        assert converted[1]["role"] == "assistant"
        assert converted[1]["reasoning_content"] == "Let me think about that..."

    def test_convert_messages_without_reasoning_content(self):
        """Test _convert_messages omits reasoning_content when not present."""
        provider = OpenAICompatibleProvider(
            model="deepseek-v4-pro",
            provider_config=OpenAIProviderConfig(api_key="test-key"),
        )
        messages = [
            Message.user("Hello!"),
            Message.assistant("Hi!"),
        ]
        converted = provider._convert_messages(messages)
        assert len(converted) == 2
        assert "reasoning_content" not in converted[0]
        assert "reasoning_content" not in converted[1]

    def test_message_has_reasoning_content(self):
        """Test Message stores reasoning_content when set."""
        msg = Message.assistant("Hi!", reasoning_content="thinking...")
        assert msg.reasoning_content == "thinking..."
        assert msg.role == "assistant"
        assert msg.content == "Hi!"

    def test_llm_response_to_message_preserves_reasoning_content(self):
        """Test LLMResponse.to_message preserves reasoning_content."""
        response = LLMResponse(
            content="Hi!",
            model="deepseek-v4-pro",
            usage=Usage(),
            reasoning_content="thinking...",
        )
        msg = response.to_message()
        assert msg.reasoning_content == "thinking..."

    def test_deepseek_v4_models_set(self):
        """Test DEEPSEEK_V4_MODELS contains expected models."""
        assert "deepseek-v4-pro" in DEEPSEEK_V4_MODELS
        assert "deepseek-v4-flash" in DEEPSEEK_V4_MODELS
        assert len(DEEPSEEK_V4_MODELS) == 2

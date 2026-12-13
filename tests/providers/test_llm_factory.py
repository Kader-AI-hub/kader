"""
Unit tests for the LLM provider factory's agentic model registry.
"""

from kader.providers.llm_factory import LLMProviderFactory


class TestAgenticRegistry:
    """Test cases for the static agentic model registry."""

    def test_get_agentic_models_groups_by_provider(self):
        grouped = LLMProviderFactory.get_agentic_models()
        assert grouped, "catalog returned no agentic models"
        for provider_name, models in grouped.items():
            assert models, provider_name
            for model in models:
                assert model.startswith(f"{provider_name}:"), model

    def test_flat_agentic_models_are_prefixed(self):
        flat = LLMProviderFactory.get_flat_agentic_models()
        assert flat
        assert len(flat) == len(set(flat)), "duplicate entries in agentic list"
        for model in flat:
            assert ":" in model

    def test_headline_agentic_models_are_registered(self):
        flat = set(LLMProviderFactory.get_flat_agentic_models())
        expected = {
            "openai:gpt-6.3-astra",
            "anthropic:claude-opus-5-5",
            "anthropic:claude-sonnet-5-5",
            "google:gemini-4-neon",
            "google:gemini-4-hydrogen",
            "mistral:mistral-large-4",
            "moonshot:kimi-k3.1-pro",
            "zai:glm-5.3",
        }
        missing = expected - flat
        assert not missing, f"missing agentic models: {missing}"

    def test_registry_needs_no_api_keys(self):
        """The catalog list must not depend on configured credentials."""
        # Simply calling it must not raise or return empty because no
        # provider keys are present in the test environment.
        assert LLMProviderFactory.get_flat_agentic_models()

    def test_is_agentic_model_with_prefix(self):
        assert LLMProviderFactory.is_agentic_model("openai:gpt-6.3-astra") is True
        assert LLMProviderFactory.is_agentic_model("zai:glm-5.3") is True

    def test_is_agentic_model_without_prefix(self):
        # Falls back to the default provider, then the global catalog match
        assert LLMProviderFactory.is_agentic_model("gpt-6.3-astra") is True

    def test_is_agentic_model_false_for_plain_chat_model(self):
        assert LLMProviderFactory.is_agentic_model("openai:gpt-4o") is False

    def test_is_agentic_model_false_for_unknown_model(self):
        assert LLMProviderFactory.is_agentic_model("openai:not-a-real-model") is False

    def test_is_agentic_model_false_for_legacy_model(self):
        assert (
            LLMProviderFactory.is_agentic_model("anthropic:claude-3-5-sonnet-20241022")
            is False
        )


class TestParseModelName:
    """Test cases for provider/model string parsing."""

    def test_known_provider_prefix(self):
        assert LLMProviderFactory.parse_model_name("openai:gpt-6.3-astra") == (
            "openai",
            "gpt-6.3-astra",
        )

    def test_multiple_colons_are_kept_in_model_name(self):
        provider, model = LLMProviderFactory.parse_model_name(
            "ollama:kimi-k3.1-pro:cloud"
        )
        assert provider == "ollama"
        assert model == "kimi-k3.1-pro:cloud"

    def test_default_provider_when_no_prefix(self):
        provider, model = LLMProviderFactory.parse_model_name("some-model")
        assert provider == LLMProviderFactory.DEFAULT_PROVIDER
        assert model == "some-model"

    def test_openrouter_id_kept_intact(self):
        provider, model = LLMProviderFactory.parse_model_name(
            "openrouter:anthropic/claude-sonnet-5-5"
        )
        assert provider == "openrouter"
        assert model == "anthropic/claude-sonnet-5-5"


class TestAgenticModelsText:
    """The agentic registry stays implicit in user-facing listings."""

    def test_models_text_lists_models_without_agentic_section(self):
        from kader.harness.utils import get_models_text

        # The helper lists whatever providers are reachable (and says so when
        # none are, as on a bare CI runner) - either way it must not surface
        # an agentic section.
        text = get_models_text()
        assert "Agentic Models" not in text

    def test_factory_registry_still_available_to_callers(self):
        # The registry remains part of the API; it is just not advertised in
        # the interactive listings for now.
        assert LLMProviderFactory.get_flat_agentic_models()
        assert LLMProviderFactory.is_agentic_model("openai:gpt-6.3-astra") is True


class TestProviderConfig:
    """Test cases for passing a ModelConfig through the factory."""

    def test_create_provider_carries_thinking_effort(self):
        """A configured effort becomes the provider's default config."""
        from kader.providers.base import ModelConfig

        provider = LLMProviderFactory.create_provider(
            "ollama:llama3.2", config=ModelConfig(reasoning_effort="medium")
        )

        assert provider._default_config.reasoning_effort == "medium"

        # ...and merges into the config a request actually runs with
        merged = provider._merge_config(ModelConfig(temperature=0.3))
        assert merged.reasoning_effort == "medium"
        assert merged.temperature == 0.3

    def test_create_provider_without_config_has_no_effort(self):
        provider = LLMProviderFactory.create_provider("ollama:llama3.2")

        assert provider._default_config.reasoning_effort is None

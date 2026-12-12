"""
Unit tests for the model catalog (reasoning capabilities + agentic registry).
"""

import pytest

from kader.providers.model_catalog import (
    ALL_SPECS,
    SPECS_BY_PROVIDER,
    ModelSpec,
    default_effort,
    effort_levels,
    get_spec,
    list_agentic_models,
)


class TestCatalogIntegrity:
    """Guards against malformed catalog entries."""

    def test_patterns_are_tuples_of_strings(self):
        """A bare string would make re.match iterate over single characters.

        This is a regression test: a missing trailing comma turned one
        patterns=(...) into a string and every model matched it.
        """
        for spec in ALL_SPECS:
            assert isinstance(spec.patterns, tuple), spec.model
            for pattern in spec.patterns:
                assert isinstance(pattern, str)
                assert pattern.startswith("^"), pattern

    def test_effort_levels_are_valid_ladder_values(self):
        from kader.providers.base import REASONING_EFFORT_LADDER

        for spec in ALL_SPECS:
            for level in spec.effort_levels:
                assert level in REASONING_EFFORT_LADDER, (
                    f"{spec.provider}:{spec.model} -> {level}"
                )
            if spec.default_effort:
                assert spec.default_effort in REASONING_EFFORT_LADDER

    def test_default_effort_is_a_supported_level(self):
        for spec in ALL_SPECS:
            if spec.default_effort and spec.effort_levels:
                assert spec.default_effort in spec.effort_levels, (
                    f"{spec.provider}:{spec.model}"
                )

    def test_verification_metadata_present(self):
        for spec in ALL_SPECS:
            assert spec.source, f"{spec.provider}:{spec.model} has no source"
            assert spec.verified, f"{spec.provider}:{spec.model} has no date"

    def test_index_matches_specs(self):
        indexed = sum(len(specs) for specs in SPECS_BY_PROVIDER.values())
        assert indexed == len(ALL_SPECS)


class TestGetSpec:
    """Test cases for model lookup."""

    def test_exact_match(self):
        spec = get_spec("openai", "gpt-6.3-astra")
        assert spec is not None
        assert spec.model == "gpt-6.3-astra"
        assert spec.agentic is True

    def test_dated_snapshot_matches_by_prefix(self):
        spec = get_spec("anthropic", "claude-3-5-sonnet-20241022")
        assert spec is None  # no claude 3.5 entry, must not match 5.x
        spec = get_spec("anthropic", "claude-sonnet-5-5-20260928")
        assert spec is not None
        assert spec.model == "claude-sonnet-5-5"

    def test_family_pattern_match(self):
        spec = get_spec("anthropic", "claude-opus-4-6-20260101")
        assert spec is not None
        assert spec.model == "claude-opus-4-7"

    def test_case_insensitive(self):
        assert get_spec("openai", "GPT-6.3-ASTRA") is not None

    def test_unknown_model_returns_none(self):
        assert get_spec("openai", "totally-unknown-model") is None

    def test_empty_model_returns_none(self):
        assert get_spec("openai", "") is None

    def test_global_fallback_when_provider_unknown(self):
        # DeepSeek models ride the OpenAI-compatible client and detect as
        # "unknown", but the catalog still knows them.
        spec = get_spec("unknown", "deepseek-v4-pro")
        assert spec is not None
        assert spec.provider == "deepseek"

    def test_provider_scoped_match_wins(self):
        spec = get_spec("opencode_go", "glm-5.3")
        assert spec is not None
        assert spec.provider == "opencode_go"

    def test_openrouter_id_matched(self):
        spec = get_spec("openrouter", "moonshotai/kimi-k3.1-pro")
        assert spec is not None
        assert spec.reasoning is True

    def test_global_fallback_recognises_served_elsewhere(self):
        """A model served through an unusual endpoint is still recognised.

        Capability data (reasoning, context, agentic) follows the model id
        even when it is reached through a different provider key; the
        dialect used to *send* effort always comes from the detected
        endpoint, not from this fallback.
        """
        spec = get_spec("openai", "glm-5.3")
        assert spec is not None
        assert spec.model == "glm-5.3"


class TestEffortHelpers:
    """Test cases for the effort lookup helpers."""

    def test_effort_levels(self):
        assert effort_levels("zai", "glm-5.3") == ("low", "high", "max")
        assert effort_levels("openai", "unknown-model") == ()

    def test_default_effort(self):
        assert default_effort("zai", "glm-5.3") == "max"
        assert default_effort("openai", "gpt-6.3-astra") == "medium"
        assert default_effort("openai", "unknown-model") is None


class TestAgenticRegistry:
    """Test cases for the agentic model registry."""

    def test_list_agentic_models(self):
        agentic = list_agentic_models()
        assert len(agentic) > 0
        assert all(spec.agentic for spec in agentic)

    def test_list_agentic_models_filtered_by_provider(self):
        openai_models = list_agentic_models("openai")
        assert all(spec.provider == "openai" for spec in openai_models)
        assert any(spec.model == "gpt-6.3-astra" for spec in openai_models)

    def test_agentic_models_are_reasoning_or_plain(self):
        # Sanity: agentic flag is independent of reasoning
        agentic = list_agentic_models()
        assert any(spec.reasoning for spec in agentic)
        assert any(not spec.reasoning for spec in agentic)

    def test_frontier_agentic_models_present(self):
        """The headline agentic models from the report must be registered."""
        expected = {
            ("openai", "gpt-6.3-astra"),
            ("anthropic", "claude-opus-5-5"),
            ("anthropic", "claude-sonnet-5-5"),
            ("google", "gemini-4-neon"),
            ("google", "gemini-4-hydrogen"),
            ("mistral", "mistral-large-4"),
            ("moonshot", "kimi-k3.1-pro"),
            ("zai", "glm-5.3"),
        }
        agentic = {(spec.provider, spec.model) for spec in list_agentic_models()}
        missing = expected - agentic
        assert not missing, f"missing agentic models: {missing}"

    def test_always_on_thinking_flagged(self):
        spec = get_spec("zai", "glm-5.3")
        assert spec is not None and spec.thinking_always_on is True
        spec = get_spec("openai", "gpt-6.3-astra")
        assert spec is not None and spec.thinking_always_on is False


class TestModelSpec:
    """Test cases for the ModelSpec dataclass."""

    def test_matches_requires_same_provider(self):
        spec = ModelSpec(provider="openai", model="gpt-6.3-astra")
        assert spec.matches("anthropic", "gpt-6.3-astra") is False

    def test_matches_canonical_id(self):
        spec = ModelSpec(provider="openai", model="gpt-6.3-astra")
        assert spec.matches("openai", "gpt-6.3-astra") is True

    def test_matches_partial_id(self):
        spec = ModelSpec(provider="openai", model="gpt-6.3-astra")
        assert spec.matches("openai", "gpt-6.3") is True

    def test_matches_pattern(self):
        spec = ModelSpec(provider="openai", model="x-1", patterns=(r"^gpt-6",))
        assert spec.matches("openai", "gpt-6-sol") is True

    def test_no_match(self):
        spec = ModelSpec(provider="openai", model="gpt-6.3-astra")
        assert spec.matches("openai", "claude-opus-5-5") is False


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("openai", "gpt-6.3-astra"),
        ("anthropic", "claude-sonnet-5-5"),
        ("google", "gemini-4-carbon"),
        ("zai", "glm-5.3"),
        ("moonshot", "kimi-k3.1-pro"),
    ],
)
def test_headline_models_expose_reasoning(provider, model):
    spec = get_spec(provider, model)
    assert spec is not None
    assert spec.reasoning is True
    assert spec.effort_levels, f"{provider}:{model} has no effort ladder"
    assert spec.default_effort is not None

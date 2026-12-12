"""
Unit tests for the refreshed pricing tables and pricing lookup.
"""

import pytest

from kader.providers.anthropic import ANTHROPIC_PRICING
from kader.providers.base import ModelPricing, Usage, find_pricing
from kader.providers.google import GEMINI_PRICING
from kader.providers.mistral import MISTRAL_PRICING
from kader.providers.openai_compatible import (
    GROQ_PRICING,
    MOONSHOT_PRICING,
    OPENAI_PRICING,
    OPENCODE_PRICING,
    OPENROUTER_PRICING,
    ZAI_PRICING,
)


class TestFindPricing:
    """Test cases for the shared pricing lookup."""

    TABLE = {
        "gpt-6.3-astra": ModelPricing(8.0, 40.0),
        "gpt-6.3-astra-2026-12-11": ModelPricing(8.0, 40.0),
        "gpt-6-sol": ModelPricing(2.0, 10.0),
        "claude-sonnet-5-5": ModelPricing(2.0, 10.0),
    }

    def test_exact_match(self):
        pricing = find_pricing(self.TABLE, "gpt-6.3-astra")
        assert pricing is not None
        assert pricing.input_cost_per_million == 8.0

    def test_dated_snapshot_matches(self):
        pricing = find_pricing(self.TABLE, "gpt-6.3-astra-2026-12-11")
        assert pricing is not None
        assert pricing.output_cost_per_million == 40.0

    def test_partial_id_matches(self):
        pricing = find_pricing(self.TABLE, "gpt-6.3")
        assert pricing is not None

    def test_longest_prefix_wins(self):
        # "gpt-6-sol" must not shadow the more specific "gpt-6.3-astra"
        pricing = find_pricing(self.TABLE, "gpt-6.3-astra-extra")
        assert pricing is not None
        assert pricing.input_cost_per_million == 8.0

    def test_unknown_model_returns_none(self):
        assert find_pricing(self.TABLE, "no-such-model") is None

    def test_empty_inputs(self):
        assert find_pricing(self.TABLE, None) is None
        assert find_pricing({}, "gpt-6.3-astra") is None


class TestOpenAIPricing:
    """Test cases for the GPT-6.x rate card."""

    def test_gpt_63_astra_rates(self):
        pricing = OPENAI_PRICING["gpt-6.3-astra"]
        assert pricing.input_cost_per_million == 8.00
        assert pricing.output_cost_per_million == 40.00
        assert pricing.cached_input_cost_per_million == 0.40
        assert pricing.cache_write_cost_per_million == 10.00

    def test_gpt_63_astra_long_context_tier(self):
        pricing = OPENAI_PRICING["gpt-6.3-astra"]
        assert pricing.long_context_threshold_tokens == 272_000

        below = pricing.calculate_cost(Usage(prompt_tokens=100_000))
        above = pricing.calculate_cost(Usage(prompt_tokens=300_000))
        assert below.input_cost == pytest.approx((100_000 / 1e6) * 8.00)
        assert above.input_cost == pytest.approx((300_000 / 1e6) * 16.00)

    def test_value_tier_pricing(self):
        pricing = OPENAI_PRICING["gpt-6.1-sol"]
        assert pricing.input_cost_per_million == 2.00
        assert pricing.output_cost_per_million == 10.00
        assert pricing.cached_input_cost_per_million == 0.10

    def test_cache_hit_costs_far_less_than_uncached(self):
        """The agent lever: a 90% cache hit must dominate the bill."""
        pricing = OPENAI_PRICING["gpt-6.3-astra"]
        cold = pricing.calculate_cost(Usage(prompt_tokens=100_000))
        warm = pricing.calculate_cost(
            Usage(prompt_tokens=100_000, cached_tokens=90_000)
        )
        assert warm.total_cost < cold.total_cost

    def test_gpt_4o_unchanged(self):
        # Legacy models keep their historical rates
        assert OPENAI_PRICING["gpt-4o"].input_cost_per_million == 2.50
        assert OPENAI_PRICING["gpt-4o"].output_cost_per_million == 10.00


class TestAnthropicPricing:
    """Test cases for the Claude 5.x rate card."""

    def test_current_generation_rates(self):
        assert ANTHROPIC_PRICING["claude-fable-5-2"].input_cost_per_million == 8.0
        assert ANTHROPIC_PRICING["claude-fable-5-2"].output_cost_per_million == 40.0
        assert ANTHROPIC_PRICING["claude-opus-5-5"].input_cost_per_million == 4.0
        assert ANTHROPIC_PRICING["claude-opus-5-5"].output_cost_per_million == 20.0
        assert ANTHROPIC_PRICING["claude-sonnet-5-5"].input_cost_per_million == 2.0
        assert ANTHROPIC_PRICING["claude-sonnet-5-5"].output_cost_per_million == 10.0

    def test_cache_reads_are_cheap(self):
        sonnet = ANTHROPIC_PRICING["claude-sonnet-5-5"]
        assert sonnet.cached_input_cost_per_million == 0.10  # 5% of input
        assert sonnet.cache_write_cost_per_million == 2.50  # 1.25x input

    def test_haiku_long_context_tier(self):
        haiku = ANTHROPIC_PRICING["claude-haiku-5-5"]
        assert haiku.long_context_threshold_tokens == 100_000

        below = haiku.calculate_cost(Usage(prompt_tokens=50_000))
        above = haiku.calculate_cost(Usage(prompt_tokens=200_000))
        assert below.input_cost == pytest.approx((50_000 / 1e6) * 0.10)
        assert above.input_cost == pytest.approx((200_000 / 1e6) * 0.50)

    def test_cache_reads_are_not_double_billed(self):
        """Anthropic reports cache reads outside input_tokens."""
        sonnet = ANTHROPIC_PRICING["claude-sonnet-5-5"]
        cost = sonnet.calculate_cost(Usage(prompt_tokens=100_000, cached_tokens=50_000))
        assert sonnet.cached_tokens_included_in_prompt is False
        assert cost.input_cost == pytest.approx((100_000 / 1e6) * 2.0)
        assert cost.cached_input_cost == pytest.approx((50_000 / 1e6) * 0.10)

    def test_legacy_models_kept(self):
        assert "claude-3-5-sonnet-20241022" in ANTHROPIC_PRICING
        assert (
            ANTHROPIC_PRICING["claude-3-5-sonnet-20241022"].input_cost_per_million
            == 3.0
        )


class TestGooglePricing:
    """Test cases for the Gemini 4 / 3.x rate card."""

    def test_gemini_4_rates(self):
        assert GEMINI_PRICING["gemini-4-carbon"].input_cost_per_million == 4.00
        assert GEMINI_PRICING["gemini-4-carbon"].output_cost_per_million == 20.00
        assert GEMINI_PRICING["gemini-4-neon"].input_cost_per_million == 3.00
        assert GEMINI_PRICING["gemini-4-neon"].output_cost_per_million == 15.00
        assert GEMINI_PRICING["gemini-4-hydrogen"].input_cost_per_million == 1.50
        assert GEMINI_PRICING["gemini-4-hydrogen"].output_cost_per_million == 7.50

    def test_gemini_4_implicit_cache_discount(self):
        neon = GEMINI_PRICING["gemini-4-neon"]
        assert neon.cached_input_cost_per_million == 0.15  # 95% off

    def test_gemini_31_pro_long_context_tier(self):
        pro = GEMINI_PRICING["gemini-3.1-pro"]
        assert pro.long_context_threshold_tokens == 200_000

        below = pro.calculate_cost(Usage(prompt_tokens=100_000))
        above = pro.calculate_cost(Usage(prompt_tokens=300_000))
        assert below.input_cost == pytest.approx((100_000 / 1e6) * 2.00)
        assert above.input_cost == pytest.approx((300_000 / 1e6) * 4.00)

    def test_legacy_models_kept(self):
        assert GEMINI_PRICING["gemini-2.5-flash"].input_cost_per_million == 0.15
        assert GEMINI_PRICING["gemini-2.0-flash"].input_cost_per_million == 0.10


class TestMistralPricing:
    """Test cases for the Mistral rate card."""

    def test_large_4_rates(self):
        pricing = MISTRAL_PRICING["mistral-large-4"]
        assert pricing.input_cost_per_million == 1.36
        assert pricing.output_cost_per_million == 4.18
        assert pricing.cached_input_cost_per_million == 0.07

    def test_small_4_rates(self):
        pricing = MISTRAL_PRICING["mistral-small-2603"]
        assert pricing.input_cost_per_million == 0.15
        assert pricing.output_cost_per_million == 0.60

    def test_large_latest_still_resolves(self):
        assert MISTRAL_PRICING["mistral-large-latest"].input_cost_per_million == 2.0

    def test_medium_35_rates(self):
        pricing = MISTRAL_PRICING["mistral-medium-3-5"]
        assert pricing.input_cost_per_million == 1.50
        assert pricing.output_cost_per_million == 7.50


class TestOpenAICompatiblePricing:
    """Test cases for the OpenAI-compatible provider tables."""

    def test_moonshot_k3_rates(self):
        assert MOONSHOT_PRICING["kimi-k3.1-pro"].input_cost_per_million == 2.00
        assert MOONSHOT_PRICING["kimi-k3.1-pro"].output_cost_per_million == 10.00
        assert MOONSHOT_PRICING["kimi-k3.1-pro"].cached_input_cost_per_million == 0.20
        assert MOONSHOT_PRICING["kimi-k2.7-code"].input_cost_per_million == 0.95

    def test_zai_glm_53_rates(self):
        assert ZAI_PRICING["glm-5.3"].input_cost_per_million == 1.40
        assert ZAI_PRICING["glm-5.3"].output_cost_per_million == 4.40
        assert ZAI_PRICING["glm-5.3"].cached_input_cost_per_million == 0.26
        assert ZAI_PRICING["glm-5.3-flash"].input_cost_per_million == 0.15

    def test_openrouter_agentic_pointers(self):
        assert OPENROUTER_PRICING["openai/gpt-6.3-astra"].input_cost_per_million == 8.00
        assert (
            OPENROUTER_PRICING["anthropic/claude-opus-5-5"].input_cost_per_million
            == 4.00
        )
        assert OPENROUTER_PRICING["google/gemini-4-neon"].input_cost_per_million == 3.00
        assert OPENROUTER_PRICING["z-ai/glm-5.3"].input_cost_per_million == 1.40

    def test_opencode_zen_promo_rates(self):
        # GLM-5.3 and DeepSeek V4.1 Flash run 60% off list on Zen
        assert OPENCODE_PRICING["glm-5.3"].input_cost_per_million == 0.56
        assert OPENCODE_PRICING["glm-5.3"].output_cost_per_million == 1.76
        assert OPENCODE_PRICING["deepseek-v4.1-flash"].input_cost_per_million == 0.12
        assert OPENCODE_PRICING["kimi-k3.1-pro"].input_cost_per_million == 2.00

    def test_retired_gpt_51_models_removed(self):
        """GPT-5 / GPT-5.1 / GPT-5.6 were shut down on 2026-12-11."""
        for retired in (
            "gpt-5",
            "gpt-5-codex",
            "gpt-5-nano",
            "gpt-5.1",
            "gpt-5.1-codex",
            "gpt-5.1-codex-max",
            "gpt-5.1-codex-mini",
        ):
            assert retired not in OPENCODE_PRICING, retired

    def test_groq_kimi_k2_rates(self):
        assert GROQ_PRICING["moonshotai/kimi-k2"].input_cost_per_million == 1.00
        assert GROQ_PRICING["moonshotai/kimi-k2"].cached_input_cost_per_million == 0.50


@pytest.mark.parametrize(
    ("table", "model"),
    [
        (OPENAI_PRICING, "gpt-6.3-astra"),
        (ANTHROPIC_PRICING, "claude-sonnet-5-5"),
        (GEMINI_PRICING, "gemini-4-neon"),
        (MISTRAL_PRICING, "mistral-large-4"),
        (MOONSHOT_PRICING, "kimi-k3.1-pro"),
        (ZAI_PRICING, "glm-5.3"),
        (OPENROUTER_PRICING, "openai/gpt-6.3-astra"),
        (OPENCODE_PRICING, "glm-5.3"),
        (GROQ_PRICING, "moonshotai/kimi-k2"),
    ],
)
def test_headline_model_prices_present(table, model):
    pricing = find_pricing(table, model)
    assert pricing is not None, f"{model} has no pricing"
    assert pricing.input_cost_per_million >= 0
    assert pricing.output_cost_per_million >= 0


def test_every_price_table_is_consistent():
    """All entries must expose the same field set with sane values."""
    tables = [
        OPENAI_PRICING,
        MOONSHOT_PRICING,
        ZAI_PRICING,
        OPENROUTER_PRICING,
        OPENCODE_PRICING,
        GROQ_PRICING,
        ANTHROPIC_PRICING,
        GEMINI_PRICING,
        MISTRAL_PRICING,
    ]
    for table in tables:
        for name, pricing in table.items():
            assert pricing.input_cost_per_million >= 0, name
            assert pricing.output_cost_per_million >= 0, name
            if pricing.cached_input_cost_per_million is not None:
                assert pricing.cached_input_cost_per_million >= 0, name
                assert (
                    pricing.cached_input_cost_per_million
                    <= pricing.input_cost_per_million
                ), f"{name}: cache read must not exceed input"
            if pricing.cache_write_cost_per_million is not None:
                assert pricing.cache_write_cost_per_million >= 0, name

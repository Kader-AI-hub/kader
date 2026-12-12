"""
OpenAI-Compatible LLM Provider implementation.

Provides synchronous and asynchronous access to OpenAI-compatible LLM providers
including OpenAI, Moonshot AI (kimi-k2.5), Z.ai (GLM-5), OpenRouter, OpenCode Zen,
OpenCode Go, Groq, and other providers that implement the OpenAI API specification.
"""

import os
import uuid
from dataclasses import dataclass
from typing import AsyncIterator, Iterator

from openai import AsyncOpenAI, OpenAI

# Import config to ensure ~/.kader/.env is loaded
import kader.config  # noqa: F401

from .base import (
    BaseLLMProvider,
    CostInfo,
    LLMResponse,
    Message,
    ModelConfig,
    ModelInfo,
    ModelPricing,
    StreamChunk,
    Usage,
    find_pricing,
    resolve_effort,
)
from .model_catalog import get_spec


@dataclass
class OpenAIProviderConfig:
    """Configuration for OpenAI-compatible LLM providers.

    This dataclass allows configuring different OpenAI-compatible providers
    (e.g., Moonshot AI, Z.ai) with their specific API endpoints.

    Example:
        # Z.AI configuration
        config = OpenAIProviderConfig(
            api_key="your-api-key",
            base_url="https://api.z.ai/api/paas/v4/",
        )

        # Moonshot AI configuration
        config = OpenAIProviderConfig(
            api_key="your-api-key",
            base_url="https://api.moonshot.cn/v1",
        )
    """

    api_key: str
    base_url: str | None = None
    timeout: float | None = 60.0
    max_retries: int = 3
    default_headers: dict[str, str] | None = None


# Providers that require an x-opencode-session header for every request.
# OpenCode began enforcing this on 2026-09-06 — see https://github.com/Kader-AI-hub/kader/issues/112
OPENCODE_SESSION_PROVIDERS = ("opencode", "opencode_go")


def _generate_session_id() -> str:
    """Generate a stable session id for OpenCode session attribution."""
    return f"ses_{uuid.uuid4().hex}"


# Pricing data for OpenAI models (per 1M tokens, in USD)
# Source: https://openai.com/pricing - verified 2026-12-12
# Note: GPT-5, GPT-5.1 and the GPT-5.6 family were shut down on 2026-12-11.
OPENAI_PRICING: dict[str, ModelPricing] = {
    # GPT-6.x reasoning models (reasoning tokens bill at the output rate)
    "gpt-6.3-astra": ModelPricing(
        input_cost_per_million=8.00,
        output_cost_per_million=40.00,
        cached_input_cost_per_million=0.40,
        cache_write_cost_per_million=10.00,  # 30-min retention (12h: $20)
        long_context_threshold_tokens=272_000,
        long_context_input_cost_per_million=16.00,
        long_context_output_cost_per_million=60.00,
    ),
    "gpt-6.2-astra": ModelPricing(
        input_cost_per_million=8.00,
        output_cost_per_million=40.00,
        cached_input_cost_per_million=0.40,
        cache_write_cost_per_million=10.00,
        long_context_threshold_tokens=272_000,
        long_context_input_cost_per_million=16.00,
        long_context_output_cost_per_million=60.00,
    ),
    "gpt-6.2-sol": ModelPricing(
        input_cost_per_million=2.00,
        output_cost_per_million=10.00,
        cached_input_cost_per_million=0.10,
        cache_write_cost_per_million=2.50,
        long_context_threshold_tokens=272_000,
        long_context_input_cost_per_million=4.00,
        long_context_output_cost_per_million=15.00,
    ),
    "gpt-6.1-sol": ModelPricing(
        input_cost_per_million=2.00,
        output_cost_per_million=10.00,
        cached_input_cost_per_million=0.10,
        cache_write_cost_per_million=2.50,
        long_context_threshold_tokens=272_000,
        long_context_input_cost_per_million=4.00,
        long_context_output_cost_per_million=15.00,
    ),
    "gpt-6-sol": ModelPricing(
        input_cost_per_million=2.00,
        output_cost_per_million=10.00,
        cached_input_cost_per_million=0.20,
        cache_write_cost_per_million=2.50,
        long_context_threshold_tokens=272_000,
        long_context_input_cost_per_million=4.00,
        long_context_output_cost_per_million=15.00,
    ),
    "gpt-6.1-terra": ModelPricing(
        input_cost_per_million=1.00,
        output_cost_per_million=5.00,
        cached_input_cost_per_million=0.05,
        cache_write_cost_per_million=1.25,
    ),
    "gpt-6-luna": ModelPricing(
        input_cost_per_million=0.10,
        output_cost_per_million=0.50,
        cached_input_cost_per_million=0.01,
        cache_write_cost_per_million=0.125,
    ),
    # Codex code-review model (legacy)
    "gpt-5.3-codex": ModelPricing(
        input_cost_per_million=1.75,
        output_cost_per_million=14.00,
        cached_input_cost_per_million=0.175,
    ),
    # GPT-4o models
    "gpt-4o": ModelPricing(
        input_cost_per_million=2.50,
        output_cost_per_million=10.00,
    ),
    "gpt-4o-2024-11-20": ModelPricing(
        input_cost_per_million=2.50,
        output_cost_per_million=10.00,
    ),
    "gpt-4o-mini": ModelPricing(
        input_cost_per_million=0.15,
        output_cost_per_million=0.60,
    ),
    "gpt-4o-mini-2024-07-18": ModelPricing(
        input_cost_per_million=0.15,
        output_cost_per_million=0.60,
    ),
    # GPT-4 Turbo models
    "gpt-4-turbo": ModelPricing(
        input_cost_per_million=10.00,
        output_cost_per_million=30.00,
    ),
    "gpt-4-turbo-2024-04-09": ModelPricing(
        input_cost_per_million=10.00,
        output_cost_per_million=30.00,
    ),
    "gpt-4": ModelPricing(
        input_cost_per_million=30.00,
        output_cost_per_million=60.00,
    ),
    "gpt-4-0613": ModelPricing(
        input_cost_per_million=30.00,
        output_cost_per_million=60.00,
    ),
    "gpt-4-32k": ModelPricing(
        input_cost_per_million=60.00,
        output_cost_per_million=120.00,
    ),
    # GPT-3.5 Turbo models
    "gpt-3.5-turbo": ModelPricing(
        input_cost_per_million=0.50,
        output_cost_per_million=1.50,
    ),
    "gpt-3.5-turbo-0125": ModelPricing(
        input_cost_per_million=0.50,
        output_cost_per_million=1.50,
    ),
    "gpt-3.5-turbo-1106": ModelPricing(
        input_cost_per_million=1.00,
        output_cost_per_million=2.00,
    ),
}

# Pricing data for Moonshot AI models (per 1M tokens, in USD)
# Source: https://platform.moonshot.cn/docs/pricing - verified 2026-12-08
MOONSHOT_PRICING: dict[str, ModelPricing] = {
    "moonshot-v1-8k": ModelPricing(
        input_cost_per_million=0.50,
        output_cost_per_million=0.50,
    ),
    "moonshot-v1-32k": ModelPricing(
        input_cost_per_million=1.00,
        output_cost_per_million=1.00,
    ),
    "moonshot-v1-128k": ModelPricing(
        input_cost_per_million=2.00,
        output_cost_per_million=2.00,
    ),
    # Kimi K3 generation (thinking is always on: reasoning bills as output)
    "kimi-k3.1-pro": ModelPricing(
        input_cost_per_million=2.00,
        output_cost_per_million=10.00,
        cached_input_cost_per_million=0.20,
    ),
    "kimi-k3.1-pro-highspeed": ModelPricing(
        input_cost_per_million=4.00,
        output_cost_per_million=20.00,
        cached_input_cost_per_million=0.20,
    ),
    "kimi-k3": ModelPricing(
        input_cost_per_million=3.00,
        output_cost_per_million=15.00,
        cached_input_cost_per_million=0.30,
    ),
    "kimi-k2.7-code": ModelPricing(
        input_cost_per_million=0.95,
        output_cost_per_million=4.00,
        cached_input_cost_per_million=0.19,
    ),
    "kimi-k2.7-code-highspeed": ModelPricing(
        input_cost_per_million=1.90,
        output_cost_per_million=8.00,
        cached_input_cost_per_million=0.38,
    ),
    "kimi-k2.6": ModelPricing(
        input_cost_per_million=0.95,
        output_cost_per_million=4.00,
        cached_input_cost_per_million=0.16,
    ),
    "kimi-k2.5": ModelPricing(
        input_cost_per_million=1.50,
        output_cost_per_million=1.50,
    ),
}

# Pricing data for Z.ai models (GLM series) (per 1M tokens, in USD)
# Source: https://docs.z.ai - verified 2026-12-08/12
ZAI_PRICING: dict[str, ModelPricing] = {
    # GLM-5.3 generation (thinking is always on: reasoning bills as output)
    "glm-5.3": ModelPricing(
        input_cost_per_million=1.40,
        output_cost_per_million=4.40,
        cached_input_cost_per_million=0.26,
    ),
    "glm-5.3-flash": ModelPricing(
        input_cost_per_million=0.15,
        output_cost_per_million=0.50,
        cached_input_cost_per_million=0.03,
    ),
    "glm-5.3-flashx": ModelPricing(
        input_cost_per_million=0.37,
        output_cost_per_million=1.25,
    ),
    "glm-5.2": ModelPricing(
        input_cost_per_million=1.40,
        output_cost_per_million=4.40,
        cached_input_cost_per_million=0.26,
    ),
    "glm-5.1": ModelPricing(
        input_cost_per_million=1.40,
        output_cost_per_million=4.40,
        cached_input_cost_per_million=0.26,
    ),
    # GLM-4.x generation
    "glm-4.7": ModelPricing(
        input_cost_per_million=0.60,
        output_cost_per_million=2.20,
        cached_input_cost_per_million=0.11,
    ),
    "glm-4.6": ModelPricing(
        input_cost_per_million=0.60,
        output_cost_per_million=2.20,
        cached_input_cost_per_million=0.11,
    ),
    "glm-4.5-air": ModelPricing(
        input_cost_per_million=0.20,
        output_cost_per_million=1.10,
        cached_input_cost_per_million=0.03,
    ),
    "glm-4.7-flash": ModelPricing(
        input_cost_per_million=0.00,
        output_cost_per_million=0.00,
    ),
    "glm-4.5-flash": ModelPricing(
        input_cost_per_million=0.00,
        output_cost_per_million=0.00,
    ),
    # Legacy entries kept for older model ids
    "glm-5": ModelPricing(
        input_cost_per_million=1.00,
        output_cost_per_million=1.00,
    ),
    "glm-4": ModelPricing(
        input_cost_per_million=0.50,
        output_cost_per_million=0.50,
    ),
    "glm-4-plus": ModelPricing(
        input_cost_per_million=1.00,
        output_cost_per_million=1.00,
    ),
    "glm-4-air": ModelPricing(
        input_cost_per_million=0.10,
        output_cost_per_million=0.10,
    ),
    "glm-4-flash": ModelPricing(
        input_cost_per_million=0.01,
        output_cost_per_million=0.01,
    ),
}

# Pricing data for OpenRouter models (per 1M tokens, in USD)
# Source: https://openrouter.ai/docs#pricing - verified 2026-12-08
# Note: OpenRouter lists provider prices at zero markup; the fee is charged on
# credit purchases (5.5% by card) rather than per token.
OPENROUTER_PRICING: dict[str, ModelPricing] = {
    # Current agentic frontier models
    "openai/gpt-6.3-astra": ModelPricing(
        input_cost_per_million=8.00,
        output_cost_per_million=40.00,
        cached_input_cost_per_million=0.40,
    ),
    "openai/gpt-6.2-sol": ModelPricing(
        input_cost_per_million=2.00,
        output_cost_per_million=10.00,
        cached_input_cost_per_million=0.10,
    ),
    "anthropic/claude-opus-5-5": ModelPricing(
        input_cost_per_million=4.00,
        output_cost_per_million=20.00,
        cached_input_cost_per_million=0.20,
    ),
    "anthropic/claude-sonnet-5-5": ModelPricing(
        input_cost_per_million=2.00,
        output_cost_per_million=10.00,
        cached_input_cost_per_million=0.10,
    ),
    "anthropic/claude-opus-4-5": ModelPricing(
        input_cost_per_million=5.00,
        output_cost_per_million=25.00,
    ),
    "google/gemini-4-neon": ModelPricing(
        input_cost_per_million=3.00,
        output_cost_per_million=15.00,
        cached_input_cost_per_million=0.15,
    ),
    "google/gemini-4-carbon": ModelPricing(
        input_cost_per_million=4.00,
        output_cost_per_million=20.00,
        cached_input_cost_per_million=0.20,
    ),
    "google/gemini-4-hydrogen": ModelPricing(
        input_cost_per_million=1.50,
        output_cost_per_million=7.50,
        cached_input_cost_per_million=0.075,
    ),
    "z-ai/glm-5.3": ModelPricing(
        input_cost_per_million=1.40,
        output_cost_per_million=4.40,
        cached_input_cost_per_million=0.26,
    ),
    "z-ai/glm-5.3-flash": ModelPricing(
        input_cost_per_million=0.15,
        output_cost_per_million=0.50,
        cached_input_cost_per_million=0.03,
    ),
    "moonshotai/kimi-k3.1-pro": ModelPricing(
        input_cost_per_million=2.00,
        output_cost_per_million=10.00,
        cached_input_cost_per_million=0.20,
    ),
    "moonshotai/kimi-k2.7-code": ModelPricing(
        input_cost_per_million=0.95,
        output_cost_per_million=4.00,
        cached_input_cost_per_million=0.19,
    ),
    # Anthropic models via OpenRouter
    "anthropic/claude-3.5-sonnet": ModelPricing(
        input_cost_per_million=3.00,
        output_cost_per_million=15.00,
    ),
    "anthropic/claude-3.5-haiku": ModelPricing(
        input_cost_per_million=0.80,
        output_cost_per_million=4.00,
    ),
    "anthropic/claude-3-opus": ModelPricing(
        input_cost_per_million=15.00,
        output_cost_per_million=75.00,
    ),
    "anthropic/claude-3-sonnet": ModelPricing(
        input_cost_per_million=3.00,
        output_cost_per_million=15.00,
    ),
    "anthropic/claude-3-haiku": ModelPricing(
        input_cost_per_million=0.25,
        output_cost_per_million=1.25,
    ),
    # OpenAI models via OpenRouter
    "openai/gpt-4o": ModelPricing(
        input_cost_per_million=2.50,
        output_cost_per_million=10.00,
    ),
    "openai/gpt-4o-mini": ModelPricing(
        input_cost_per_million=0.15,
        output_cost_per_million=0.60,
    ),
    "openai/gpt-4-turbo": ModelPricing(
        input_cost_per_million=10.00,
        output_cost_per_million=30.00,
    ),
    "openai/gpt-4": ModelPricing(
        input_cost_per_million=30.00,
        output_cost_per_million=60.00,
    ),
    "openai/gpt-3.5-turbo": ModelPricing(
        input_cost_per_million=0.50,
        output_cost_per_million=1.50,
    ),
    # Google models via OpenRouter
    "google/gemini-2.0-flash-001": ModelPricing(
        input_cost_per_million=0.10,
        output_cost_per_million=0.40,
    ),
    "google/gemini-2.0-flash-lite-001": ModelPricing(
        input_cost_per_million=0.075,
        output_cost_per_million=0.30,
    ),
    "google/gemini-2.0-pro-exp-02-05:free": ModelPricing(
        input_cost_per_million=0.00,
        output_cost_per_million=0.00,
    ),
    "google/gemini-1.5-pro": ModelPricing(
        input_cost_per_million=1.25,
        output_cost_per_million=5.00,
    ),
    "google/gemini-1.5-flash": ModelPricing(
        input_cost_per_million=0.075,
        output_cost_per_million=0.30,
    ),
    # Meta models via OpenRouter
    "meta-llama/llama-3.3-70b-instruct": ModelPricing(
        input_cost_per_million=0.12,
        output_cost_per_million=0.30,
    ),
    "meta-llama/llama-3.2-3b-instruct:free": ModelPricing(
        input_cost_per_million=0.00,
        output_cost_per_million=0.00,
    ),
    "meta-llama/llama-3.1-405b-instruct": ModelPricing(
        input_cost_per_million=0.80,
        output_cost_per_million=0.80,
    ),
    "meta-llama/llama-3.1-70b-instruct": ModelPricing(
        input_cost_per_million=0.18,
        output_cost_per_million=0.18,
    ),
    # Mistral models via OpenRouter
    "mistralai/mistral-large": ModelPricing(
        input_cost_per_million=2.00,
        output_cost_per_million=6.00,
    ),
    "mistralai/mistral-small": ModelPricing(
        input_cost_per_million=0.20,
        output_cost_per_million=0.60,
    ),
    # DeepSeek models via OpenRouter
    "deepseek/deepseek-chat": ModelPricing(
        input_cost_per_million=0.50,
        output_cost_per_million=2.00,
    ),
    "deepseek/deepseek-r1": ModelPricing(
        input_cost_per_million=0.55,
        output_cost_per_million=2.19,
    ),
    "deepseek/deepseek-r1:free": ModelPricing(
        input_cost_per_million=0.00,
        output_cost_per_million=0.00,
    ),
    # Qwen models via OpenRouter
    "qwen/qwen-2.5-72b-instruct": ModelPricing(
        input_cost_per_million=0.35,
        output_cost_per_million=0.40,
    ),
    "qwen/qwen-2.5-7b-instruct": ModelPricing(
        input_cost_per_million=0.10,
        output_cost_per_million=0.10,
    ),
    # Cohere models via OpenRouter
    "cohere/command-r-plus": ModelPricing(
        input_cost_per_million=2.50,
        output_cost_per_million=10.00,
    ),
    "cohere/command-r": ModelPricing(
        input_cost_per_million=0.15,
        output_cost_per_million=0.60,
    ),
    # Nous models via OpenRouter
    "nousresearch/hermes-3-llama-3.1-405b:free": ModelPricing(
        input_cost_per_million=0.00,
        output_cost_per_million=0.00,
    ),
    "nousresearch/deephermes-3-mistral-24b-preview:free": ModelPricing(
        input_cost_per_million=0.00,
        output_cost_per_million=0.00,
    ),
    # Microsoft models via OpenRouter
    "microsoft/phi-4": ModelPricing(
        input_cost_per_million=0.07,
        output_cost_per_million=0.14,
    ),
    # Hugging Face models via OpenRouter
    "huggingfaceh4/zephyr-7b-beta:free": ModelPricing(
        input_cost_per_million=0.00,
        output_cost_per_million=0.00,
    ),
}

# Pricing data for OpenCode Zen models (per 1M tokens, in USD)
# Source: https://opencode.ai/zen - verified 2026-12-08
OPENCODE_PRICING: dict[str, ModelPricing] = {
    # Current agentic models on Zen (Console/PAYG prices)
    "glm-5.3": ModelPricing(
        input_cost_per_million=0.56,  # 60% off the $1.40/$4.40 list price
        output_cost_per_million=1.76,
        cached_input_cost_per_million=0.104,
    ),
    "glm-5.3-flash": ModelPricing(
        input_cost_per_million=0.15,
        output_cost_per_million=0.50,
        cached_input_cost_per_million=0.03,
    ),
    "deepseek-v4.1-flash": ModelPricing(
        input_cost_per_million=0.12,  # 60% off the $0.30/$1.20 list price
        output_cost_per_million=0.48,
        cached_input_cost_per_million=0.0024,
    ),
    "deepseek-v4-pro": ModelPricing(
        input_cost_per_million=1.74,
        output_cost_per_million=3.48,
        cached_input_cost_per_million=0.145,
    ),
    "kimi-k3.1-pro": ModelPricing(
        input_cost_per_million=2.00,
        output_cost_per_million=10.00,
        cached_input_cost_per_million=0.20,
    ),
    "kimi-k3": ModelPricing(
        input_cost_per_million=3.00,
        output_cost_per_million=15.00,
        cached_input_cost_per_million=0.30,
    ),
    "qwen3.8-max": ModelPricing(
        input_cost_per_million=2.00,
        output_cost_per_million=6.00,
    ),
    "minimax-m3": ModelPricing(
        input_cost_per_million=0.30,
        output_cost_per_million=1.20,
        cached_input_cost_per_million=0.06,
    ),
    "mistral-large-4": ModelPricing(
        input_cost_per_million=0.68,  # 50% off the $1.36/$4.18 list price
        output_cost_per_million=2.09,
        cached_input_cost_per_million=0.07,
    ),
    # Gemini 3.8 Flash intro pricing runs through 2026-12-31, then $1.50/$7.50
    "gemini-3.8-flash": ModelPricing(
        input_cost_per_million=0.75,
        output_cost_per_million=3.75,
        cached_input_cost_per_million=0.075,
    ),
    "gemini-3.5-flash-lite": ModelPricing(
        input_cost_per_million=0.30,
        output_cost_per_million=2.50,
        cached_input_cost_per_million=0.03,
    ),
    "gpt-5.3-codex": ModelPricing(
        input_cost_per_million=1.75,
        output_cost_per_million=14.00,
        cached_input_cost_per_million=0.175,
    ),
    "gpt-5.3-spark": ModelPricing(
        input_cost_per_million=1.75,
        output_cost_per_million=14.00,
        cached_input_cost_per_million=0.175,
    ),
    "longcat-2.0": ModelPricing(
        input_cost_per_million=0.30,
        output_cost_per_million=1.20,
        cached_input_cost_per_million=0.006,
    ),
    # Claude models
    "claude-opus-4-6": ModelPricing(
        input_cost_per_million=15.00,
        output_cost_per_million=75.00,
    ),
    "claude-opus-4-5": ModelPricing(
        input_cost_per_million=15.00,
        output_cost_per_million=75.00,
    ),
    "claude-opus-4-1": ModelPricing(
        input_cost_per_million=15.00,
        output_cost_per_million=75.00,
    ),
    "claude-sonnet-4": ModelPricing(
        input_cost_per_million=3.00,
        output_cost_per_million=15.00,
    ),
    "claude-sonnet-4-5": ModelPricing(
        input_cost_per_million=3.00,
        output_cost_per_million=15.00,
    ),
    "claude-3-5-haiku": ModelPricing(
        input_cost_per_million=0.25,
        output_cost_per_million=1.25,
    ),
    "claude-haiku-4-5": ModelPricing(
        input_cost_per_million=0.25,
        output_cost_per_million=1.25,
    ),
    # Gemini models (Google list prices; Gemini 3 Flash is $0.50/$3.00)
    "gemini-3-pro": ModelPricing(
        input_cost_per_million=1.25,
        output_cost_per_million=5.00,
    ),
    "gemini-3-flash": ModelPricing(
        input_cost_per_million=0.50,
        output_cost_per_million=3.00,
        cached_input_cost_per_million=0.05,
    ),
    # GPT models
    # GPT-5, GPT-5.1 and the GPT-5.6 family were shut down on 2026-12-11 and
    # are no longer listed here; GPT-5.2 is the oldest GPT-5 line still served.
    "gpt-5.2": ModelPricing(
        input_cost_per_million=2.50,
        output_cost_per_million=10.00,
    ),
    "gpt-5.2-codex": ModelPricing(
        input_cost_per_million=2.50,
        output_cost_per_million=10.00,
    ),
    # GLM models
    "glm-4.7": ModelPricing(
        input_cost_per_million=1.00,
        output_cost_per_million=1.00,
    ),
    "glm-4.6": ModelPricing(
        input_cost_per_million=0.50,
        output_cost_per_million=0.50,
    ),
    "glm-4.7-free": ModelPricing(
        input_cost_per_million=0.00,
        output_cost_per_million=0.00,
    ),
    # MiniMax models
    "minimax-m2.1": ModelPricing(
        input_cost_per_million=0.15,
        output_cost_per_million=0.15,
    ),
    "minimax-m2.1-free": ModelPricing(
        input_cost_per_million=0.00,
        output_cost_per_million=0.00,
    ),
    # Kimi models
    "kimi-k2.5": ModelPricing(
        input_cost_per_million=1.50,
        output_cost_per_million=1.50,
    ),
    "kimi-k2.5-free": ModelPricing(
        input_cost_per_million=0.00,
        output_cost_per_million=0.00,
    ),
    "kimi-k2": ModelPricing(
        input_cost_per_million=1.00,
        output_cost_per_million=1.00,
    ),
    "kimi-k2-thinking": ModelPricing(
        input_cost_per_million=1.00,
        output_cost_per_million=1.00,
    ),
    # Other models
    "trinity-large-preview-free": ModelPricing(
        input_cost_per_million=0.00,
        output_cost_per_million=0.00,
    ),
    "big-pickle": ModelPricing(
        input_cost_per_million=0.50,
        output_cost_per_million=0.50,
    ),
    "alpha-g5": ModelPricing(
        input_cost_per_million=0.50,
        output_cost_per_million=0.50,
    ),
}

# Pricing data for Groq models (per 1M tokens, in USD)
# Source: https://groq.com/pricing - verified 2026-12-08
GROQ_PRICING: dict[str, ModelPricing] = {
    # Kimi K2 (open weights) at Groq latency
    "moonshotai/kimi-k2": ModelPricing(
        input_cost_per_million=1.00,
        output_cost_per_million=3.00,
        cached_input_cost_per_million=0.50,
    ),
    # Llama 4 models
    "meta-llama/llama-4-scout-17b-16e-instruct": ModelPricing(
        input_cost_per_million=0.11,
        output_cost_per_million=0.34,
    ),
    "meta-llama/llama-4-maverick-17b-128e-instruct": ModelPricing(
        input_cost_per_million=0.20,
        output_cost_per_million=0.60,
    ),
    # Llama 3 models
    "llama-3.3-70b-versatile": ModelPricing(
        input_cost_per_million=0.59,
        output_cost_per_million=0.79,
    ),
    "llama-3.1-8b-instant": ModelPricing(
        input_cost_per_million=0.05,
        output_cost_per_million=0.08,
    ),
    "llama-guard-4-12b": ModelPricing(
        input_cost_per_million=0.20,
        output_cost_per_million=0.20,
    ),
    # Qwen models
    "qwen-3-32b": ModelPricing(
        input_cost_per_million=0.29,
        output_cost_per_million=0.59,
    ),
    # GPT OSS models
    "gpt-oss-20b": ModelPricing(
        input_cost_per_million=0.075,
        output_cost_per_million=0.30,
    ),
    "gpt-oss-120b": ModelPricing(
        input_cost_per_million=0.15,
        output_cost_per_million=0.60,
    ),
    "gpt-oss-safeguard-20b": ModelPricing(
        input_cost_per_million=0.075,
        output_cost_per_million=0.30,
    ),
    # Kimi models
    "kimi-k2-0905": ModelPricing(
        input_cost_per_million=1.00,
        output_cost_per_million=3.00,
    ),
}

# Pricing data for OpenCode Go models (per 1M tokens, in USD)
# Note: OpenCode Go is a flat-rate subscription ($10/month) with usage limits.
# There is no per-token cost to the user; these models are included in the plan.
# Source: https://opencode.ai/go
OPENCODE_GO_PRICING: dict[str, ModelPricing] = {
    "glm-5": ModelPricing(
        input_cost_per_million=0.00,
        output_cost_per_million=0.00,
    ),
    "glm-5.1": ModelPricing(
        input_cost_per_million=0.00,
        output_cost_per_million=0.00,
    ),
    "kimi-k2.5": ModelPricing(
        input_cost_per_million=0.00,
        output_cost_per_million=0.00,
    ),
    "kimi-k2.6": ModelPricing(
        input_cost_per_million=0.00,
        output_cost_per_million=0.00,
    ),
    "mimo-v2.5": ModelPricing(
        input_cost_per_million=0.00,
        output_cost_per_million=0.00,
    ),
    "mimo-v2.5-pro": ModelPricing(
        input_cost_per_million=0.00,
        output_cost_per_million=0.00,
    ),
    "minimax-m2.5": ModelPricing(
        input_cost_per_million=0.00,
        output_cost_per_million=0.00,
    ),
    "minimax-m2.7": ModelPricing(
        input_cost_per_million=0.00,
        output_cost_per_million=0.00,
    ),
    "qwen3.5-plus": ModelPricing(
        input_cost_per_million=0.00,
        output_cost_per_million=0.00,
    ),
    "qwen3.6-plus": ModelPricing(
        input_cost_per_million=0.00,
        output_cost_per_million=0.00,
    ),
    "deepseek-v4-pro": ModelPricing(
        input_cost_per_million=0.00,
        output_cost_per_million=0.00,
    ),
    "deepseek-v4-flash": ModelPricing(
        input_cost_per_million=0.00,
        output_cost_per_million=0.00,
    ),
}

# Combine all pricing data
PROVIDER_PRICING: dict[str, dict[str, ModelPricing]] = {
    "openai": OPENAI_PRICING,
    "moonshot": MOONSHOT_PRICING,
    "zai": ZAI_PRICING,
    "openrouter": OPENROUTER_PRICING,
    "opencode": OPENCODE_PRICING,
    "opencode_go": OPENCODE_GO_PRICING,
    "groq": GROQ_PRICING,
}


# DeepSeek V4 models that require thinking mode.
# Kept for backwards compatibility; reasoning parameters are now resolved from
# kader.providers.model_catalog (see OpenAICompatibleProvider._build_reasoning_kwargs).
DEEPSEEK_V4_MODELS = {"deepseek-v4-pro", "deepseek-v4-flash"}


def _detect_provider(base_url: str | None, model: str) -> str:
    """Detect the provider based on base_url or model name.

    Args:
        base_url: The API base URL
        model: The model identifier

    Returns:
        Provider identifier ("openai", "moonshot", "zai", "openrouter", "opencode", "opencode_go", "groq", or "unknown")
    """
    if base_url:
        base_url_lower = base_url.lower()
        if "moonshot" in base_url_lower or "moonshot.cn" in base_url_lower:
            return "moonshot"
        elif "z.ai" in base_url_lower or "bigmodel" in base_url_lower:
            return "zai"
        elif "openrouter" in base_url_lower:
            return "openrouter"
        elif "opencode.ai/zen/go" in base_url_lower:
            return "opencode_go"
        elif "opencode" in base_url_lower:
            return "opencode"
        elif "groq" in base_url_lower:
            return "groq"

    # Try to detect from model name
    model_lower = model.lower()
    if model_lower.startswith("kimi") or model_lower.startswith("moonshot"):
        return "moonshot"
    elif model_lower.startswith("glm"):
        return "zai"
    elif "/" in model_lower:
        # OpenRouter uses provider/model format (e.g., "anthropic/claude-3.5-sonnet")
        return "openrouter"
    elif model_lower.startswith("gpt"):
        return "openai"

    return "unknown"


class OpenAICompatibleProvider(BaseLLMProvider):
    """OpenAI-Compatible LLM Provider.

    Provides access to OpenAI-compatible LLM providers including:
    - OpenAI (GPT-4, GPT-4o, GPT-3.5 Turbo)
    - Moonshot AI (kimi-k2.5, moonshot-v1 series)
    - Z.ai (GLM-5, GLM-4 series)
    - OpenRouter (access to 200+ models from various providers)
    - OpenCode Zen (Claude, Gemini, GPT, GLM, Kimi, and more)
    - OpenCode Go (GLM-5, Kimi K2.6, Qwen3.6 Plus, DeepSeek V4, and more)
    - Groq (Llama 4, Llama 3, Qwen, GPT OSS, and more with ultra-fast inference)
    - Any other provider implementing the OpenAI API specification

    The API key is loaded from (in order of priority):
    1. The `api_key` parameter in the provider_config
    2. The OPENAI_API_KEY environment variable (loaded from ~/.kader/.env)
    3. Provider-specific environment variables (e.g., MOONSHOT_API_KEY)

    Example:
        # OpenAI
        provider = OpenAICompatibleProvider(
            model="gpt-4o",
            provider_config=OpenAIProviderConfig(
                api_key="your-api-key"
            )
        )

        # Moonshot AI
        provider = OpenAICompatibleProvider(
            model="kimi-k2.5",
            provider_config=OpenAIProviderConfig(
                api_key="your-api-key",
                base_url="https://api.moonshot.cn/v1",
            )
        )

        # Z.ai (GLM-5)
        provider = OpenAICompatibleProvider(
            model="glm-5",
            provider_config=OpenAIProviderConfig(
                api_key="your-api-key",
                base_url="https://api.z.ai/api/paas/v4/",
            )
        )

        # OpenRouter
        provider = OpenAICompatibleProvider(
            model="anthropic/claude-3.5-sonnet",
            provider_config=OpenAIProviderConfig(
                api_key="your-api-key",
                base_url="https://openrouter.ai/api/v1",
            )
        )

        # OpenCode Zen
        provider = OpenAICompatibleProvider(
            model="claude-sonnet-4-5",
            provider_config=OpenAIProviderConfig(
                api_key="your-api-key",
                base_url="https://opencode.ai/zen/v1",
            )
        )

        # OpenCode Go (flat-rate subscription for open coding models)
        provider = OpenAICompatibleProvider(
            model="glm-5.1",
            provider_config=OpenAIProviderConfig(
                api_key="your-api-key",
                base_url="https://opencode.ai/zen/go/v1",
            )
        )

        # Groq (ultra-fast inference)
        provider = OpenAICompatibleProvider(
            model="llama-3.3-70b-versatile",
            provider_config=OpenAIProviderConfig(
                api_key="your-api-key",
                base_url="https://api.groq.com/openai/v1",
            )
        )

        # Common usage
        response = provider.invoke([Message.user("Hello!")])
        print(response.content)
    """

    def __init__(
        self,
        model: str,
        provider_config: OpenAIProviderConfig | None = None,
        default_config: ModelConfig | None = None,
    ) -> None:
        """Initialize the OpenAI-compatible provider.

        Args:
            model: The model identifier (e.g., "gpt-4o", "kimi-k2.5", "glm-5")
            provider_config: Configuration for the provider including API key,
                base_url, timeout, and max_retries.
            default_config: Default configuration for all requests
        """
        super().__init__(model=model, default_config=default_config)

        # Resolve provider configuration
        if provider_config is None:
            # Try to load from environment variables
            api_key = os.environ.get("OPENAI_API_KEY")
            base_url = os.environ.get("OPENAI_BASE_URL")
            timeout = os.environ.get("OPENAI_TIMEOUT")
            max_retries = os.environ.get("OPENAI_MAX_RETRIES")

            # Filter out empty strings
            api_key = api_key if api_key else None
            base_url = base_url if base_url else None

            provider_config = OpenAIProviderConfig(
                api_key=api_key or "",
                base_url=base_url,
                timeout=float(timeout) if timeout else 60.0,
                max_retries=int(max_retries) if max_retries else 3,
            )

        self._provider_config = provider_config
        self._detected_provider = _detect_provider(provider_config.base_url, model)

        # Initialize OpenAI clients
        client_kwargs: dict = {
            "api_key": provider_config.api_key,
            "max_retries": provider_config.max_retries,
        }

        if provider_config.base_url:
            client_kwargs["base_url"] = provider_config.base_url
        if provider_config.timeout:
            client_kwargs["timeout"] = provider_config.timeout

        opencode_headers: dict[str, str] = {}
        if self._detected_provider in OPENCODE_SESSION_PROVIDERS:
            # OpenCode requires an x-opencode-session header (stable id per
            # conversation). Generate one per provider instance so all requests
            # from the same agent run share the same session id.
            opencode_headers["x-opencode-session"] = _generate_session_id()
            opencode_headers["x-opencode-client"] = "kader"
        if opencode_headers or provider_config.default_headers:
            merged = opencode_headers | (provider_config.default_headers or {})
            client_kwargs["default_headers"] = merged

        self._client = OpenAI(**client_kwargs)
        self._async_client = AsyncOpenAI(**client_kwargs)

    def _convert_messages(self, messages: list[Message]) -> list[dict]:
        """Convert Message objects to OpenAI format."""
        converted = []
        for msg in messages:
            data = msg.to_dict()
            if msg.reasoning_content is not None:
                data["reasoning_content"] = msg.reasoning_content
            converted.append(data)
        return converted

    def _convert_config_to_params(self, config: ModelConfig) -> dict:
        """Convert ModelConfig to OpenAI API parameters."""
        params: dict = {}

        if config.temperature != 1.0:
            params["temperature"] = config.temperature
        if config.max_tokens is not None:
            params["max_tokens"] = config.max_tokens
        if config.top_p != 1.0:
            params["top_p"] = config.top_p
        if config.top_k is not None:
            params["top_k"] = config.top_k
        if config.frequency_penalty != 0.0:
            params["frequency_penalty"] = config.frequency_penalty
        if config.presence_penalty != 0.0:
            params["presence_penalty"] = config.presence_penalty
        if config.stop_sequences:
            params["stop"] = config.stop_sequences
        if config.seed is not None:
            params["seed"] = config.seed

        # Handle tools
        if config.tools:
            params["tools"] = config.tools
        if config.tool_choice is not None:
            params["tool_choice"] = config.tool_choice

        # Handle response format
        if config.response_format:
            params["response_format"] = config.response_format

        # Merge extra parameters (explicit extras win over derived ones)
        params.update(config.extra)

        # Reasoning/thinking effort for models that support it. The catalog
        # decides whether the model reasons and which levels it accepts;
        # models with no entry send nothing at all.
        for key, value in self._build_reasoning_kwargs(config).items():
            if key == "extra_body":
                params["extra_body"] = {**value, **params.get("extra_body", {})}
            else:
                params.setdefault(key, value)

        return params

    def _build_reasoning_kwargs(self, config: ModelConfig) -> dict:
        """Translate ModelConfig.reasoning_effort into request parameters.

        Returns a dict containing ``reasoning_effort`` and, for endpoints that
        require thinking to be switched on explicitly (Z.ai, DeepSeek), an
        ``extra_body`` block. Empty when the model does not reason, or when it
        has no verified effort ladder and the caller did not ask for one.

        Args:
            config: The merged request configuration

        Returns:
            Extra keyword arguments for the OpenAI-compatible request
        """
        spec = get_spec(self._detected_provider, self._model)
        if spec is None or not spec.reasoning:
            return {}

        effort = resolve_effort(
            config.reasoning_effort,
            supported=spec.effort_levels,
            default=spec.default_effort,
            context=f"{self._detected_provider}:{self._model}",
        )

        if effort is None:
            if spec.thinking_always_on and spec.default_effort:
                # Z.ai/DeepSeek style endpoints want thinking enabled on every
                # request; send the model's own default level explicitly.
                effort = spec.default_effort
            else:
                return {}

        # Choose the dialect from how the endpoint was detected, falling back
        # to the catalog's provider when detection had no clue (DeepSeek
        # models reached through a generic OpenAI-compatible client).
        dialect = self._detected_provider
        if dialect in ("unknown", ""):
            dialect = spec.provider

        if dialect in ("zai", "deepseek"):
            return {
                "reasoning_effort": effort,
                "extra_body": {"thinking": {"type": "enabled"}},
            }
        if dialect == "openrouter":
            # OpenRouter normalises reasoning via the `reasoning` parameter.
            return {"extra_body": {"reasoning": {"effort": effort}}}
        return {"reasoning_effort": effort}

    @staticmethod
    def _usage_from_openai(raw_usage) -> Usage:
        """Build a Usage from an OpenAI usage object.

        Captures cached input tokens and reasoning output tokens so cost and
        effort diagnostics are accurate for reasoning models.
        """
        if raw_usage is None:
            return Usage()

        prompt_details = getattr(raw_usage, "prompt_tokens_details", None)
        completion_details = getattr(raw_usage, "completion_tokens_details", None)
        return Usage(
            prompt_tokens=getattr(raw_usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(raw_usage, "completion_tokens", 0) or 0,
            cached_tokens=getattr(prompt_details, "cached_tokens", 0) or 0,
            reasoning_tokens=getattr(completion_details, "reasoning_tokens", 0) or 0,
        )

    def _parse_response(self, response) -> LLMResponse:
        """Parse OpenAI ChatCompletion to LLMResponse."""
        # Extract content and tool calls from the first choice
        content = ""
        tool_calls = None
        finish_reason = None
        reasoning_content = None

        if response.choices and len(response.choices) > 0:
            choice = response.choices[0]
            message = choice.message

            if message.content:
                content = message.content

            if message.tool_calls:
                tool_calls = [
                    {
                        "id": tc.id,
                        "type": tc.type,
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in message.tool_calls
                ]

            if choice.finish_reason:
                finish_reason = choice.finish_reason

            reasoning_content = getattr(message, "reasoning_content", None)
            if not reasoning_content:
                reasoning_content = None

        # Extract usage information
        usage = self._usage_from_openai(response.usage)

        # Calculate cost
        cost = self.estimate_cost(usage)

        return LLMResponse(
            content=content,
            model=response.model or self._model,
            usage=usage,
            finish_reason=finish_reason,
            cost=cost,
            tool_calls=tool_calls,
            raw_response=response,
            reasoning_content=reasoning_content,
            id=response.id,
            created=response.created,
        )

    def _parse_stream_chunk(
        self,
        chunk,
        accumulated_content: str,
        accumulated_reasoning: str = "",
    ) -> StreamChunk:
        """Parse streaming chunk to StreamChunk."""
        delta = ""
        tool_calls = None
        finish_reason = None
        usage = None
        reasoning_delta = ""

        if chunk.choices and len(chunk.choices) > 0:
            choice = chunk.choices[0]

            # Extract delta content
            if choice.delta and choice.delta.content:
                delta = choice.delta.content

            # Extract reasoning_content delta (DeepSeek V4 thinking mode)
            if choice.delta:
                delta_reasoning = getattr(choice.delta, "reasoning_content", None) or ""
                if delta_reasoning:
                    reasoning_delta = delta_reasoning

            # Extract tool calls from delta
            if choice.delta and choice.delta.tool_calls:
                tool_calls = [
                    {
                        "id": tc.id,
                        "type": tc.type or "function",
                        "function": {
                            "name": tc.function.name if tc.function else "",
                            "arguments": tc.function.arguments if tc.function else "",
                        },
                    }
                    for tc in choice.delta.tool_calls
                ]

            # Extract finish reason
            if choice.finish_reason:
                finish_reason = choice.finish_reason

        # Extract usage from final chunk (some providers include it)
        if chunk.usage:
            usage = self._usage_from_openai(chunk.usage)

        return StreamChunk(
            content=accumulated_content + delta,
            delta=delta,
            finish_reason=finish_reason,
            usage=usage,
            tool_calls=tool_calls,
            reasoning_content=accumulated_reasoning + reasoning_delta
            if (accumulated_reasoning or reasoning_delta)
            else None,
        )

    # -------------------------------------------------------------------------
    # Synchronous Methods
    # -------------------------------------------------------------------------

    def invoke(
        self,
        messages: list[Message],
        config: ModelConfig | None = None,
    ) -> LLMResponse:
        """Synchronously invoke the OpenAI-compatible model.

        Args:
            messages: List of messages in the conversation
            config: Optional configuration overrides

        Returns:
            LLMResponse with the model's response
        """
        merged_config = self._merge_config(config)
        params = self._convert_config_to_params(merged_config)

        response = self._client.chat.completions.create(
            model=self._model,
            messages=self._convert_messages(messages),
            stream=False,
            **params,
        )

        llm_response = self._parse_response(response)
        self._update_tracking(llm_response)
        return llm_response

    def stream(
        self,
        messages: list[Message],
        config: ModelConfig | None = None,
    ) -> Iterator[StreamChunk]:
        """Synchronously stream the OpenAI-compatible model response.

        Args:
            messages: List of messages in the conversation
            config: Optional configuration overrides

        Yields:
            StreamChunk objects as they arrive
        """
        merged_config = self._merge_config(config)
        params = self._convert_config_to_params(merged_config)

        response_stream = self._client.chat.completions.create(
            model=self._model,
            messages=self._convert_messages(messages),
            stream=True,
            **params,
        )

        accumulated_content = ""
        accumulated_reasoning = ""
        final_usage: Usage | None = None

        for chunk in response_stream:
            stream_chunk = self._parse_stream_chunk(
                chunk, accumulated_content, accumulated_reasoning
            )
            accumulated_content = stream_chunk.content
            if stream_chunk.reasoning_content:
                accumulated_reasoning = stream_chunk.reasoning_content

            # Capture usage from final chunk if available
            if stream_chunk.is_final and stream_chunk.usage:
                final_usage = stream_chunk.usage

            yield stream_chunk

        # Update tracking after stream completes
        # If no usage was provided, estimate it
        if final_usage is None:
            final_usage = Usage(
                prompt_tokens=0,  # Can't determine without tokenizer
                completion_tokens=len(accumulated_content) // 4,
            )

        final_response = LLMResponse(
            content=accumulated_content,
            model=self._model,
            usage=final_usage,
            finish_reason=stream_chunk.finish_reason,
            cost=self.estimate_cost(final_usage),
            reasoning_content=accumulated_reasoning or None,
        )
        self._update_tracking(final_response)

    # -------------------------------------------------------------------------
    # Asynchronous Methods
    # -------------------------------------------------------------------------

    async def ainvoke(
        self,
        messages: list[Message],
        config: ModelConfig | None = None,
    ) -> LLMResponse:
        """Asynchronously invoke the OpenAI-compatible model.

        Args:
            messages: List of messages in the conversation
            config: Optional configuration overrides

        Returns:
            LLMResponse with the model's response
        """
        merged_config = self._merge_config(config)
        params = self._convert_config_to_params(merged_config)

        response = await self._async_client.chat.completions.create(
            model=self._model,
            messages=self._convert_messages(messages),
            stream=False,
            **params,
        )

        llm_response = self._parse_response(response)
        self._update_tracking(llm_response)
        return llm_response

    async def astream(
        self,
        messages: list[Message],
        config: ModelConfig | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Asynchronously stream the OpenAI-compatible model response.

        Args:
            messages: List of messages in the conversation
            config: Optional configuration overrides

        Yields:
            StreamChunk objects as they arrive
        """
        merged_config = self._merge_config(config)
        params = self._convert_config_to_params(merged_config)

        response_stream = await self._async_client.chat.completions.create(
            model=self._model,
            messages=self._convert_messages(messages),
            stream=True,
            **params,
        )

        accumulated_content = ""
        accumulated_reasoning = ""
        final_usage: Usage | None = None

        async for chunk in response_stream:
            stream_chunk = self._parse_stream_chunk(
                chunk, accumulated_content, accumulated_reasoning
            )
            accumulated_content = stream_chunk.content
            if stream_chunk.reasoning_content:
                accumulated_reasoning = stream_chunk.reasoning_content

            # Capture usage from final chunk if available
            if stream_chunk.is_final and stream_chunk.usage:
                final_usage = stream_chunk.usage

            yield stream_chunk

        # Update tracking after stream completes
        if final_usage is None:
            final_usage = Usage(
                prompt_tokens=0,
                completion_tokens=len(accumulated_content) // 4,
            )

        final_response = LLMResponse(
            content=accumulated_content,
            model=self._model,
            usage=final_usage,
            finish_reason=stream_chunk.finish_reason,
            cost=self.estimate_cost(final_usage),
            reasoning_content=accumulated_reasoning or None,
        )
        self._update_tracking(final_response)

    # -------------------------------------------------------------------------
    # Token & Cost Methods
    # -------------------------------------------------------------------------

    def count_tokens(
        self,
        text: str | list[Message],
    ) -> int:
        """Count the number of tokens in the given text or messages.

        Note: This uses a rough estimate. For exact token counts,
        you would need the provider's tokenizer (e.g., tiktoken for OpenAI).

        Args:
            text: A string or list of messages to count tokens for

        Returns:
            Estimated number of tokens (approx 4 chars per token)
        """
        if isinstance(text, str):
            # Rough estimate: ~4 characters per token
            return len(text) // 4
        else:
            total_chars = sum(len(msg.content) for msg in text)
            return total_chars // 4

    def estimate_cost(
        self,
        usage: Usage,
    ) -> CostInfo:
        """Estimate the cost for the given token usage.

        Args:
            usage: Token usage information

        Returns:
            CostInfo with cost breakdown
        """
        # Get pricing for detected provider
        provider_pricing = PROVIDER_PRICING.get(self._detected_provider, {})
        pricing = find_pricing(provider_pricing, self._model)

        if not pricing:
            # Try other providers as fallback (model ids are unique enough)
            for provider_name, provider_prices in PROVIDER_PRICING.items():
                if provider_name == self._detected_provider:
                    continue
                candidate = find_pricing(provider_prices, self._model)
                if candidate:
                    pricing = candidate
                    self._detected_provider = provider_name
                    break

        if pricing:
            return pricing.calculate_cost(usage)

        # Return zero cost if pricing unknown
        return CostInfo(
            input_cost=0.0,
            output_cost=0.0,
            total_cost=0.0,
            currency="USD",
        )

    # -------------------------------------------------------------------------
    # Utility Methods
    # -------------------------------------------------------------------------

    def get_model_info(self) -> ModelInfo | None:
        """Get information about the current model.

        Returns:
            ModelInfo with model capabilities and pricing if available
        """
        # Get pricing from detected provider
        provider_pricing = PROVIDER_PRICING.get(self._detected_provider, {})
        pricing = find_pricing(provider_pricing, self._model)

        # Catalog data (context window, reasoning, agentic) when known
        spec = get_spec(self._detected_provider, self._model)

        # Default capabilities based on model name
        supports_vision = any(
            x in self._model.lower() for x in ["gpt-4o", "vision", "pixtral"]
        )
        if spec and spec.supports_vision:
            supports_vision = True
        supports_tools = True  # Most OpenAI-compatible providers support tools
        supports_json_mode = True
        supports_streaming = True

        # Context window sizes (approximate defaults)
        context_window = 128000  # Default for newer models
        if "gpt-4" in self._model.lower() and "32k" in self._model.lower():
            context_window = 32768
        elif "gpt-4" in self._model.lower():
            context_window = 8192
        elif "8k" in self._model.lower():
            context_window = 8192
        elif "32k" in self._model.lower():
            context_window = 32768
        elif "128k" in self._model.lower():
            context_window = 128000

        if spec and spec.context_window:
            context_window = spec.context_window

        capabilities: dict = {}
        if spec:
            capabilities = {
                "source": spec.source,
                "verified": spec.verified,
                "notes": spec.notes,
            }

        return ModelInfo(
            name=self._model,
            provider=self._detected_provider,
            context_window=context_window,
            max_output_tokens=spec.max_output_tokens if spec else None,
            pricing=pricing,
            supports_vision=supports_vision,
            supports_tools=supports_tools,
            supports_json_mode=supports_json_mode,
            supports_streaming=supports_streaming,
            supports_reasoning=spec.reasoning if spec else False,
            reasoning_effort_levels=(
                list(spec.effort_levels) if spec and spec.effort_levels else None
            ),
            default_reasoning_effort=spec.default_effort if spec else None,
            thinking_always_on=spec.thinking_always_on if spec else False,
            agentic=spec.agentic if spec else False,
            capabilities=capabilities,
        )

    @classmethod
    def get_supported_models(
        cls, provider_config: OpenAIProviderConfig | None = None
    ) -> list[str]:
        """Get list of models available from the provider.

        Args:
            provider_config: Optional provider configuration.
                If not provided, attempts to use OPENAI_API_KEY environment variable.

        Returns:
            List of available model identifiers
        """
        try:
            if provider_config is None:
                # Try to load from environment
                api_key = os.environ.get("OPENAI_API_KEY")
                base_url = os.environ.get("OPENAI_BASE_URL")
                api_key = api_key if api_key else None
                base_url = base_url if base_url else None

                if not api_key:
                    return []

                provider_config = OpenAIProviderConfig(
                    api_key=api_key, base_url=base_url
                )

            client = OpenAI(
                api_key=provider_config.api_key,
                base_url=provider_config.base_url,
            )
            models_response = client.models.list()

            return [model.id for model in models_response.data if model.id]
        except Exception:
            return []

    def list_models(self) -> list[str]:
        """List all available models from the provider."""
        return self.get_supported_models(self._provider_config)

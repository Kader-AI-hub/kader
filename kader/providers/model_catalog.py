"""
Model catalog: reasoning capabilities, context sizes and agentic flags.

A single, hand-maintained source of truth for what Kader knows about the
models it talks to. Providers look up a model here to learn:

* whether it reasons at all, which effort levels it accepts, the level it
  defaults to, and whether thinking is always on (so effort must be sent
  explicitly to keep the endpoint happy);
* its context window / max output size;
* whether it is an agentic model (tool calling + streaming + multi-step tool
  loops), i.e. a model this project recommends for agent work.

Every entry carries ``source`` and ``verified`` strings mirroring the
verification log of assets/reports/model_providers_updates.md, so unverified
data is visible rather than silently encoded as fact.

Matching is tolerant: exact id first, then prefix (dated snapshots such as
``claude-3-5-sonnet-20241022``), then a family pattern, then the same three
lookups across all providers (model ids are unique enough for that).

Unknown models simply return None, and providers then send **no** reasoning
parameters at all - the safe default.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .base import ModelPricing


@dataclass(frozen=True)
class ModelSpec:
    """What Kader knows about a single model."""

    provider: str
    model: str

    # Context / output limits (None when not verified)
    context_window: int | None = None
    max_output_tokens: int | None = None

    # Pricing (USD per 1M tokens); filled in from the pricing tables
    pricing: ModelPricing | None = None

    # Reasoning / thinking
    reasoning: bool = False
    # Effort levels Kader is able to send for this model. Empty means "no
    # verified ladder": a requested effort is passed through untouched and an
    # unset effort sends nothing.
    effort_levels: tuple[str, ...] = ()
    default_effort: str | None = None
    # True when the model reasons on every call and cannot disable thinking.
    # Endpoints in this state often require thinking to be enabled explicitly.
    thinking_always_on: bool = False

    # Agentic coding suitability (tools + streaming + multi-step tool loops)
    agentic: bool = False
    supports_tools: bool = True
    supports_streaming: bool = True
    supports_vision: bool = False

    # Extra regular expressions matched against the requested model id
    patterns: tuple[str, ...] = ()

    # Verification metadata (see module docstring)
    source: str = ""
    verified: str = ""
    notes: str = ""

    def matches(self, provider: str, model: str) -> bool:
        """Check whether this spec covers ``model`` on ``provider``."""
        if self.provider != provider:
            return False
        return _covers(self.model, self.patterns, model)


def _covers(canonical: str, patterns: tuple[str, ...], model: str) -> bool:
    """Match a requested model id against a canonical id or its patterns."""
    model = model.lower()
    canonical = canonical.lower()
    if model == canonical:
        return True
    # Dated/variant snapshots: canonical id is a prefix of the request, or the
    # request is a prefix of the canonical id (partial ids typed by users).
    if model.startswith(canonical) or canonical.startswith(model):
        return True
    for pattern in patterns:
        if re.match(pattern, model):
            return True
    return False


# ---------------------------------------------------------------------------
# Model entries
# ---------------------------------------------------------------------------
#
# Ordering matters only for equal-length prefix matches (first wins), so the
# most specific entries come first within each provider group.

_SPECS: tuple[ModelSpec, ...] = (
    # ----------------------------------------------------------------- OpenAI
    # GPT-6.x family (Responses/Chat Completions `reasoning_effort`).
    # OpenAI lists low/medium/high/xhigh/max for the 6.x generation; whether
    # `none` is accepted on 6.3 Astra is not confirmed, so it is left out and
    # a request for it clamps to `low`.
    ModelSpec(
        provider="openai",
        model="gpt-6.3-astra",
        context_window=1_050_000,
        max_output_tokens=128_000,
        reasoning=True,
        effort_levels=("low", "medium", "high", "xhigh", "max"),
        default_effort="medium",
        agentic=True,
        supports_vision=True,
        source="openai.com pricing + model reference",
        verified="2026-12-12",
        notes=(
            "New flagship (2026-12-11). Persistent mode (up to 24h/request) "
            "requires omitting the effort parameter."
        ),
    ),
    ModelSpec(
        provider="openai",
        model="gpt-6.2-astra",
        context_window=1_050_000,
        max_output_tokens=128_000,
        reasoning=True,
        effort_levels=("low", "medium", "high", "xhigh", "max"),
        default_effort="medium",
        agentic=True,
        supports_vision=True,
        source="openai.com pricing + model reference",
        verified="2026-12-12",
        notes="Superseded by gpt-6.3-astra; still needed for Ultrafast mode.",
    ),
    ModelSpec(
        provider="openai",
        model="gpt-6.2-sol",
        context_window=1_050_000,
        max_output_tokens=128_000,
        reasoning=True,
        effort_levels=("low", "medium", "high", "xhigh", "max"),
        default_effort="medium",
        agentic=True,
        source="openai.com pricing",
        verified="2026-12-12",
        notes="Value agent tier.",
    ),
    ModelSpec(
        provider="openai",
        model="gpt-6.1-sol",
        context_window=1_050_000,
        max_output_tokens=128_000,
        reasoning=True,
        effort_levels=("low", "medium", "high", "xhigh", "max"),
        default_effort="medium",
        agentic=True,
        source="openai.com pricing",
        verified="2026-12-12",
        notes="Value agent tier.",
    ),
    ModelSpec(
        provider="openai",
        model="gpt-6-sol",
        context_window=1_050_000,
        max_output_tokens=128_000,
        reasoning=True,
        effort_levels=("low", "medium", "high", "xhigh", "max"),
        default_effort="medium",
        agentic=True,
        source="openai.com pricing",
        verified="2026-12-12",
        notes="Legacy tier.",
    ),
    ModelSpec(
        provider="openai",
        model="gpt-6.1-terra",
        context_window=1_050_000,
        max_output_tokens=128_000,
        reasoning=True,
        effort_levels=("low", "medium", "high", "xhigh", "max"),
        default_effort="medium",
        agentic=True,
        source="openai.com pricing",
        verified="2026-12-12",
    ),
    ModelSpec(
        provider="openai",
        model="gpt-6-luna",
        context_window=1_050_000,
        max_output_tokens=128_000,
        reasoning=True,
        effort_levels=("low", "medium", "high", "xhigh", "max"),
        default_effort="medium",
        agentic=True,
        source="openai.com pricing",
        verified="2026-12-12",
        notes="High-volume agent steps and routing.",
    ),
    ModelSpec(
        provider="openai",
        model="gpt-5.3-codex",
        context_window=400_000,
        reasoning=True,
        effort_levels=("low", "medium", "high"),
        default_effort="medium",
        agentic=False,
        source="openai.com pricing",
        verified="2026-12-12",
        notes="Code-review model; legacy.",
    ),
    # ------------------------------------------------------------- Anthropic
    # Adaptive thinking: `thinking: {type: "adaptive"}` + `output_config.effort`.
    # `type: "disabled"` returns 400 on these models, hence always_on=True.
    ModelSpec(
        provider="anthropic",
        model="claude-fable-5-2",
        context_window=200_000,
        max_output_tokens=128_000,
        reasoning=True,
        effort_levels=("low", "medium", "high", "xhigh", "max"),
        default_effort="high",
        thinking_always_on=True,
        agentic=True,
        supports_vision=True,
        patterns=(r"^claude-fable-5",),
        source="platform.claude.com extended-thinking docs",
        verified="2026-12-12",
        notes="Frontier reasoning tier; safeguards-tier model.",
    ),
    ModelSpec(
        provider="anthropic",
        model="claude-opus-5-5",
        context_window=1_000_000,
        max_output_tokens=128_000,
        reasoning=True,
        effort_levels=("low", "medium", "high", "xhigh", "max"),
        default_effort="medium",
        thinking_always_on=True,
        agentic=True,
        supports_vision=True,
        source="platform.claude.com extended-thinking docs",
        verified="2026-12-12",
        notes="Default effort is medium (unlike most Claude models).",
    ),
    ModelSpec(
        provider="anthropic",
        model="claude-sonnet-5-5",
        context_window=1_000_000,
        max_output_tokens=128_000,
        reasoning=True,
        effort_levels=("low", "medium", "high", "xhigh", "max"),
        default_effort="high",
        thinking_always_on=True,
        agentic=True,
        supports_vision=True,
        source="platform.claude.com extended-thinking docs",
        verified="2026-12-12",
    ),
    ModelSpec(
        provider="anthropic",
        model="claude-haiku-5-5",
        context_window=200_000,
        max_output_tokens=128_000,
        reasoning=True,
        effort_levels=("low", "medium", "high", "xhigh", "max"),
        default_effort="medium",
        thinking_always_on=True,
        agentic=True,
        supports_vision=True,
        source="platform.claude.com extended-thinking docs",
        verified="2026-12-12",
        notes=(
            "Sub-agent fan-out tier; prompt pricing steps up above 100K "
            "(see pricing table)."
        ),
    ),
    ModelSpec(
        provider="anthropic",
        model="claude-opus-5",
        context_window=1_000_000,
        max_output_tokens=128_000,
        reasoning=True,
        effort_levels=("low", "medium", "high", "xhigh", "max"),
        default_effort="high",
        thinking_always_on=True,
        agentic=True,
        supports_vision=True,
        source="platform.claude.com extended-thinking docs",
        verified="2026-12-12",
        notes="Legacy flagship.",
    ),
    ModelSpec(
        provider="anthropic",
        model="claude-sonnet-5",
        context_window=200_000,
        reasoning=True,
        effort_levels=("low", "medium", "high", "xhigh", "max"),
        default_effort="high",
        thinking_always_on=True,
        agentic=True,
        supports_vision=True,
        source="platform.claude.com extended-thinking docs",
        verified="2026-12-12",
        notes="Legacy.",
    ),
    # Claude 4.6/4.7 generation (adaptive thinking, budget_tokens deprecated)
    ModelSpec(
        provider="anthropic",
        model="claude-opus-4-7",
        context_window=200_000,
        reasoning=True,
        effort_levels=("low", "medium", "high", "xhigh", "max"),
        default_effort="high",
        thinking_always_on=True,
        agentic=True,
        supports_vision=True,
        patterns=(r"^claude-opus-4-[67]", r"^claude-sonnet-4-[67]"),
        source="platform.claude.com extended-thinking docs",
        verified="2026-12-12",
        notes="Adaptive generation; xhigh arrived with Opus 4.7.",
    ),
    # ---------------------------------------------------------------- Google
    # Gemini 4: `thinking_level` only (LOW/MEDIUM/HIGH, +XHIGH on Neon and
    # Hydrogen). Thinking cannot be disabled; output prices include it.
    ModelSpec(
        provider="google",
        model="gemini-4-carbon",
        context_window=1_048_576,
        max_output_tokens=65_536,
        reasoning=True,
        effort_levels=("low", "medium", "high"),
        default_effort="medium",
        thinking_always_on=True,
        agentic=True,
        supports_vision=True,
        source="Google Cloud Vertex thinking docs + Gemini API pricing",
        verified="2026-12-10",
        notes="Deep-reasoning flagship; no XHIGH level.",
    ),
    ModelSpec(
        provider="google",
        model="gemini-4-neon",
        context_window=1_048_576,
        max_output_tokens=65_536,
        reasoning=True,
        effort_levels=("low", "medium", "high", "xhigh"),
        default_effort="high",
        thinking_always_on=True,
        agentic=True,
        supports_vision=True,
        source="Google Cloud Vertex thinking docs + Gemini API pricing",
        verified="2026-12-10",
        notes=(
            "Default thinking_level is HIGH - set it explicitly when "
            "migrating from a model that defaulted lower."
        ),
    ),
    ModelSpec(
        provider="google",
        model="gemini-4-hydrogen",
        context_window=1_048_576,
        max_output_tokens=65_536,
        reasoning=True,
        effort_levels=("low", "medium", "high", "xhigh"),
        default_effort="high",
        thinking_always_on=True,
        agentic=True,
        supports_vision=True,
        source="Google Cloud Vertex thinking docs + Gemini API pricing",
        verified="2026-12-10",
        notes="Sub-agent tier; only Gemini 4 model with a free API tier.",
    ),
    ModelSpec(
        provider="google",
        model="gemini-4-argon",
        context_window=1_048_576,
        max_output_tokens=65_536,
        reasoning=True,
        effort_levels=("low", "medium", "high"),
        default_effort="medium",
        thinking_always_on=True,
        agentic=True,
        supports_vision=True,
        source="Google Cloud Vertex thinking docs",
        verified="2026-12-10",
        notes=(
            "Deprecated 2026-12-01; API calls auto-route to Carbon from 2026-12-15."
        ),
    ),
    ModelSpec(
        provider="google",
        model="gemini-3.8-flash",
        context_window=1_048_576,
        reasoning=True,
        effort_levels=("low", "medium", "high"),
        default_effort="high",
        thinking_always_on=True,
        agentic=True,
        supports_vision=True,
        source="ai.google.dev pricing",
        verified="2026-12-10",
        notes="`minimal` errors on some 3.8 models, so it is not offered.",
    ),
    ModelSpec(
        provider="google",
        model="gemini-3.5-flash",
        context_window=1_048_576,
        reasoning=True,
        effort_levels=("low", "medium", "high"),
        default_effort="medium",
        thinking_always_on=True,
        agentic=True,
        supports_vision=True,
        source="ai.google.dev pricing",
        verified="2026-12-08",
        notes="`low` was retuned for coding-agent traffic.",
    ),
    ModelSpec(
        provider="google",
        model="gemini-3.1-pro",
        context_window=1_048_576,
        reasoning=True,
        effort_levels=("low", "medium", "high"),
        default_effort="high",
        thinking_always_on=True,
        agentic=True,
        supports_vision=True,
        patterns=(r"^gemini-3\.1-pro",),
        source="ai.google.dev pricing",
        verified="2026-12-08",
        notes="Superseded by Gemini 4 for new agentic workloads.",
    ),
    ModelSpec(
        provider="google",
        model="gemini-3-flash",
        context_window=1_048_576,
        reasoning=True,
        effort_levels=("low", "medium", "high"),
        default_effort="high",
        thinking_always_on=True,
        agentic=True,
        supports_vision=True,
        patterns=(r"^gemini-3-flash", r"^gemini-3\.1-flash-lite"),
        source="ai.google.dev pricing",
        verified="2026-12-08",
    ),
    # ---------------------------------------------------------------- Mistral
    # The API supports `reasoning_effort` on Large 4 / Small 4 / Medium 3.5,
    # but the pinned SDK (mistralai<=1.12.0) does not expose the parameter, so
    # effort_levels stays empty: Kader does not send it (see notes).
    ModelSpec(
        provider="mistral",
        model="mistral-large-4",
        reasoning=True,
        effort_levels=(),
        agentic=True,
        supports_vision=True,
        source="docs.mistral.ai reasoning docs",
        verified="2026-12-12",
        notes=(
            "API supports reasoning_effort low/medium/high (default high), "
            "but mistralai<=1.12.0 does not expose it, so Kader sends none."
        ),
    ),
    ModelSpec(
        provider="mistral",
        model="mistral-small-2603",
        reasoning=True,
        effort_levels=(),
        agentic=True,
        supports_vision=True,
        patterns=(r"^mistral-small-4",),
        source="docs.mistral.ai reasoning docs",
        verified="2026-12-12",
        notes=(
            "API supports reasoning_effort (none/high); blocked by the SDK "
            "pin, so Kader sends none."
        ),
    ),
    ModelSpec(
        provider="mistral",
        model="mistral-medium-3-5",
        reasoning=True,
        effort_levels=(),
        agentic=True,
        supports_vision=True,
        patterns=(r"^mistral-medium-3\.5",),
        source="docs.mistral.ai reasoning docs",
        verified="2026-12-12",
        notes=(
            "API supports reasoning_effort; blocked by the SDK pin, so "
            "Kader sends none."
        ),
    ),
    # ------------------------------------------------------------- Moonshot
    # Top-level `reasoning_effort`, thinking always on, no `thinking` param.
    ModelSpec(
        provider="moonshot",
        model="kimi-k3.1-pro",
        context_window=1_048_576,
        max_output_tokens=943_718,
        reasoning=True,
        effort_levels=("low", "high", "max"),
        default_effort="max",
        thinking_always_on=True,
        agentic=True,
        supports_vision=True,
        source="platform.moonshot.cn Kimi thinking docs",
        verified="2026-12-12",
        notes=(
            "Three levels only (no medium); default max on the API platform. "
            "Always-on thinking - budget for reasoning tokens on every step."
        ),
    ),
    ModelSpec(
        provider="moonshot",
        model="kimi-k3",
        context_window=1_048_576,
        reasoning=True,
        effort_levels=("low", "high", "max"),
        default_effort="max",
        thinking_always_on=True,
        agentic=True,
        supports_vision=True,
        source="platform.moonshot.cn Kimi thinking docs",
        verified="2026-12-12",
        notes="Superseded by kimi-k3.1-pro.",
    ),
    ModelSpec(
        provider="moonshot",
        model="kimi-k2.7-code",
        context_window=262_144,
        reasoning=True,
        effort_levels=(),
        thinking_always_on=True,
        agentic=True,
        source="platform.moonshot.cn pricing",
        verified="2026-12-08",
        notes=(
            "Always-on thinking; no effort ladder verified, so an unset "
            "effort sends nothing and a requested one is passed through."
        ),
    ),
    # ----------------------------------------------------------------- Z.ai
    # `thinking.type` only accepts `enabled` on GLM-5.3 (disabled errors) and
    # `reasoning_effort` is low/high/max with max as the default.
    ModelSpec(
        provider="zai",
        model="glm-5.3",
        context_window=1_048_576,
        max_output_tokens=131_072,
        reasoning=True,
        effort_levels=("low", "high", "max"),
        default_effort="max",
        thinking_always_on=True,
        agentic=True,
        source="docs.z.ai GLM-5.3 docs",
        verified="2026-12-12",
        notes="Thinking cannot be disabled; Z.ai recommends max for coding.",
    ),
    ModelSpec(
        provider="zai",
        model="glm-5.3-flash",
        context_window=1_048_576,
        reasoning=True,
        effort_levels=("low", "high", "max"),
        default_effort="max",
        thinking_always_on=True,
        agentic=True,
        source="docs.z.ai GLM-5.3 docs",
        verified="2026-12-12",
        notes="High-volume agent loops; thinking cannot be disabled.",
    ),
    ModelSpec(
        provider="zai",
        model="glm-5.2",
        context_window=1_048_576,
        reasoning=True,
        effort_levels=("low", "high", "max"),
        default_effort="max",
        thinking_always_on=False,
        agentic=True,
        source="docs.z.ai pricing",
        verified="2026-12-08",
        notes="GLM-5.2 still accepts thinking.type=disabled.",
    ),
    ModelSpec(
        provider="zai",
        model="glm-5.1",
        context_window=200_000,
        reasoning=True,
        effort_levels=("low", "high", "max"),
        default_effort="max",
        thinking_always_on=False,
        agentic=True,
        source="docs.z.ai pricing",
        verified="2026-12-08",
        notes="Thinking is switchable on this generation.",
    ),
    # --------------------------------------------------------------- DeepSeek
    # DeepSeek V4 keeps the historical behaviour: thinking is enabled
    # explicitly and effort defaults to high when unset. No ladder is
    # published, so a requested value is passed through verbatim.
    ModelSpec(
        provider="deepseek",
        model="deepseek-v4-pro",
        context_window=1_048_576,
        reasoning=True,
        effort_levels=(),
        default_effort="high",
        thinking_always_on=True,
        agentic=True,
        source="DeepSeek API docs",
        verified="2026-12-08",
    ),
    ModelSpec(
        provider="deepseek",
        model="deepseek-v4-flash",
        context_window=1_048_576,
        reasoning=True,
        effort_levels=(),
        default_effort="high",
        thinking_always_on=True,
        agentic=True,
        source="DeepSeek API docs",
        verified="2026-12-08",
        notes="Also served as deepseek-v4.1-flash on Ollama/OpenCode.",
        patterns=(r"^deepseek-v4\.1-flash$",),
    ),
    # ------------------------------------------------------------ OpenRouter
    # OpenRouter normalises `reasoning.effort` per upstream model.
    ModelSpec(
        provider="openrouter",
        model="openai/gpt-6.3-astra",
        reasoning=True,
        effort_levels=("low", "medium", "high", "xhigh", "max"),
        default_effort="medium",
        agentic=True,
        supports_vision=True,
        source="openrouter.ai docs",
        verified="2026-12-08",
    ),
    ModelSpec(
        provider="openrouter",
        model="anthropic/claude-opus-5-5",
        reasoning=True,
        effort_levels=("low", "medium", "high", "xhigh", "max"),
        default_effort="medium",
        thinking_always_on=True,
        agentic=True,
        supports_vision=True,
        patterns=(r"^anthropic/claude-(opus|sonnet|fable|haiku)-5",),
        source="openrouter.ai docs",
        verified="2026-12-08",
        notes="Maps reasoning.effort to output_config.effort upstream.",
    ),
    ModelSpec(
        provider="openrouter",
        model="google/gemini-4-neon",
        reasoning=True,
        effort_levels=("low", "medium", "high", "xhigh"),
        default_effort="high",
        thinking_always_on=True,
        agentic=True,
        supports_vision=True,
        patterns=(r"^google/gemini-4-(carbon|hydrogen|argon)",),
        source="openrouter.ai docs",
        verified="2026-12-08",
    ),
    ModelSpec(
        provider="openrouter",
        model="z-ai/glm-5.3",
        reasoning=True,
        effort_levels=("low", "high", "max"),
        default_effort="max",
        thinking_always_on=True,
        agentic=True,
        patterns=(r"^z-ai/glm-5\.3",),
        source="openrouter.ai docs",
        verified="2026-12-08",
    ),
    ModelSpec(
        provider="openrouter",
        model="moonshotai/kimi-k3.1-pro",
        reasoning=True,
        effort_levels=("low", "high", "max"),
        default_effort="max",
        thinking_always_on=True,
        agentic=True,
        supports_vision=True,
        patterns=(r"^moonshotai/kimi-k3",),
        source="openrouter.ai docs",
        verified="2026-12-08",
    ),
    # ------------------------------------------------------------ OpenCode Zen
    # Reasoning knobs follow the upstream model; OpenCode maps
    # none/minimal/low -> low etc. on its endpoints.
    ModelSpec(
        provider="opencode",
        model="claude-sonnet-5-5",
        reasoning=True,
        effort_levels=("low", "medium", "high", "xhigh", "max"),
        default_effort="high",
        thinking_always_on=True,
        agentic=True,
        supports_vision=True,
        patterns=(r"^claude-(opus|sonnet|fable|haiku)-5", r"^claude-opus-4-[67]"),
        source="opencode.ai/zen",
        verified="2026-12-08",
    ),
    ModelSpec(
        provider="opencode",
        model="gpt-6.3-astra",
        reasoning=True,
        effort_levels=("low", "medium", "high", "xhigh", "max"),
        default_effort="medium",
        agentic=True,
        supports_vision=True,
        patterns=(r"^gpt-6",),
        source="opencode.ai/zen",
        verified="2026-12-08",
    ),
    ModelSpec(
        provider="opencode",
        model="glm-5.3",
        reasoning=True,
        effort_levels=("low", "high", "max"),
        default_effort="max",
        thinking_always_on=True,
        agentic=True,
        patterns=(r"^glm-5\.3",),
        source="opencode.ai/zen",
        verified="2026-12-08",
    ),
    # ----------------------------------------------------------------- Groq
    # Open-model catalog; gpt-oss exposes a reasoning toggle.
    ModelSpec(
        provider="groq",
        model="gpt-oss-120b",
        context_window=131_072,
        reasoning=True,
        effort_levels=(),
        agentic=True,
        patterns=(r"^gpt-oss-120b",),
        source="groq.com pricing",
        verified="2026-12-08",
        notes="Reasoning toggle (oai-harmony); no effort ladder published.",
    ),
    ModelSpec(
        provider="groq",
        model="moonshotai/kimi-k2",
        context_window=1_048_576,
        reasoning=False,
        agentic=True,
        source="groq.com pricing",
        verified="2026-12-08",
        notes="Non-reasoning flagship at Groq latency.",
    ),
    # ------------------------------------------------------- OpenCode Go / Zen
    # Subscription models: cost is metered by the plan, not per token.
    ModelSpec(
        provider="opencode_go",
        model="glm-5.3",
        reasoning=True,
        effort_levels=("low", "high", "max"),
        default_effort="max",
        thinking_always_on=True,
        agentic=True,
        patterns=(r"^glm-5",),
        source="opencode.ai/go",
        verified="2026-12-08",
    ),
    ModelSpec(
        provider="opencode_go",
        model="deepseek-v4-pro",
        reasoning=True,
        effort_levels=(),
        default_effort="high",
        thinking_always_on=True,
        agentic=True,
        patterns=(r"^deepseek-v4",),
        source="opencode.ai/go",
        verified="2026-12-08",
    ),
    # ---------------------------------------------------------------- Ollama
    # Cloud models (the local catalog is dynamic). Ollama's `think` parameter
    # accepts bool | low | medium | high, which OllamaProvider maps itself.
    ModelSpec(
        provider="ollama",
        model="kimi-k3.1-pro",
        context_window=1_048_576,
        reasoning=True,
        effort_levels=(),
        thinking_always_on=True,
        agentic=True,
        supports_vision=True,
        source="ollama.com/pricing",
        verified="2026-12-08",
    ),
    ModelSpec(
        provider="ollama",
        model="glm-5.3",
        context_window=1_048_576,
        reasoning=True,
        effort_levels=(),
        default_effort="max",
        thinking_always_on=True,
        agentic=True,
        source="ollama.com/pricing",
        verified="2026-12-08",
    ),
    ModelSpec(
        provider="ollama",
        model="deepseek-v4-pro",
        context_window=1_048_576,
        reasoning=True,
        effort_levels=(),
        agentic=True,
        source="ollama.com/pricing",
        verified="2026-12-08",
    ),
    ModelSpec(
        provider="ollama",
        model="deepseek-v4.1-flash",
        context_window=1_048_576,
        reasoning=True,
        effort_levels=(),
        agentic=True,
        source="ollama.com/pricing",
        verified="2026-12-08",
    ),
    ModelSpec(
        provider="ollama",
        model="kimi-k2.7-code",
        context_window=262_144,
        reasoning=True,
        effort_levels=(),
        thinking_always_on=True,
        agentic=True,
        source="ollama.com/pricing",
        verified="2026-12-08",
    ),
)


# Index: provider -> specs (preserving declaration order)
SPECS_BY_PROVIDER: dict[str, list[ModelSpec]] = {}
for _spec in _SPECS:
    SPECS_BY_PROVIDER.setdefault(_spec.provider, []).append(_spec)

ALL_SPECS: tuple[ModelSpec, ...] = _SPECS


def _rank(spec: ModelSpec, model: str) -> tuple[int, int]:
    """Rank how well a spec covers ``model`` (higher is better).

    3 = exact canonical id, 2 = dated/variant snapshot of the canonical id,
    1 = the user typed a prefix of the canonical id, 0 = matched a family
    pattern. Ties break towards the longest canonical id (most specific).
    """
    requested = model.lower()
    canonical = spec.model.lower()
    if requested == canonical:
        return (3, len(canonical))
    if requested.startswith(canonical):
        return (2, len(canonical))
    if canonical.startswith(requested):
        return (1, len(canonical))
    return (0, len(canonical))


def get_spec(provider: str, model: str) -> ModelSpec | None:
    """Look up a model spec for a provider, falling back to a global search.

    Args:
        provider: Provider key (e.g. "openai", "anthropic"). Unknown keys are
            tolerated - the search then matches on the model id alone.
        model: The model id as passed by the user (may include dates or
            provider prefixes).

    Returns:
        The matching ModelSpec, or None when Kader has no data for it.
    """
    if not model:
        return None
    model = model.strip()

    scoped = [
        (spec, _rank(spec, model))
        for spec in SPECS_BY_PROVIDER.get(provider, [])
        if spec.matches(provider, model)
    ]
    if scoped:
        return max(scoped, key=lambda item: item[1])[0]

    # Fall back to a global match: DeepSeek models, for example, are served
    # through the OpenAI-compatible provider but are detected as "unknown".
    candidates = [
        (spec, _rank(spec, model))
        for spec in ALL_SPECS
        if spec.matches(spec.provider, model)
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[1])[0]


def list_agentic_models(provider: str | None = None) -> list[ModelSpec]:
    """List catalog entries suitable for agentic coding.

    Args:
        provider: Restrict the listing to a single provider key.

    Returns:
        ModelSpec entries with ``agentic=True`` (optionally filtered).
    """
    return [
        spec
        for spec in ALL_SPECS
        if spec.agentic and (provider is None or spec.provider == provider)
    ]


def effort_levels(provider: str, model: str) -> tuple[str, ...]:
    """Return the effort levels Kader can send for a model (empty if none)."""
    spec = get_spec(provider, model)
    return spec.effort_levels if spec else ()


def default_effort(provider: str, model: str) -> str | None:
    """Return the effort level a model defaults to, if known."""
    spec = get_spec(provider, model)
    return spec.default_effort if spec else None


__all__ = [
    "ALL_SPECS",
    "SPECS_BY_PROVIDER",
    "ModelSpec",
    "default_effort",
    "effort_levels",
    "get_spec",
    "list_agentic_models",
]

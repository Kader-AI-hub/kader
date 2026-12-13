"""
Reasoning / Thinking Effort Example

Demonstrates Kader's unified reasoning-effort parameter:

- Setting ModelConfig.reasoning_effort on any provider
- The shared effort vocabulary (none..max) and per-provider dialects
- The clamp + warn policy for levels a model does not support
- Reading the thinking trace back from the response
- Inspecting the model catalog (effort ladder, always-on thinking)
- Listing the agentic models Kader is designed to run agents on

No API key is required for the catalog / clamping demos; the live demos at
the end only run when the matching key is configured in ~/.kader/.env.

API Key Setup (only needed for the live demos):
    OPENAI_API_KEY='...'   ANTHROPIC_API_KEY='...'   GEMINI_API_KEY='...'
"""

import os
import sys

# Add project root to path for direct execution
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from kader.providers import (
    REASONING_EFFORT_LADDER,
    LLMProviderFactory,
    Message,
    ModelConfig,
    get_spec,
    resolve_effort,
)


def demo_effort_vocabulary():
    """The shared vocabulary and the clamp + warn policy."""
    print("\n=== Effort vocabulary ===")
    print("Accepted levels:", " / ".join(REASONING_EFFORT_LADDER))

    print("\n=== Clamping (never breaks a run) ===")
    examples = [
        ("xhigh", ["low", "medium", "high"]),
        ("none", ["low", "high", "max"]),  # always-on thinking model
        ("medium", ["low", "high"]),  # prefers the cheaper side
        ("bogus", ["low", "medium", "high"]),
    ]
    for requested, supported in examples:
        resolved = resolve_effort(requested, supported=supported, default="medium")
        print(f"  requested={requested!r} on {supported} -> {resolved!r}")


def demo_model_catalog():
    """What Kader knows about a model's reasoning capabilities."""
    print("\n=== Model catalog ===")
    for provider, model in [
        ("openai", "gpt-6.3-astra"),
        ("anthropic", "claude-sonnet-5-5"),
        ("google", "gemini-4-neon"),
        ("zai", "glm-5.3"),
        ("moonshot", "kimi-k3.1-pro"),
    ]:
        spec = get_spec(provider, model)
        if spec is None:
            print(f"  {provider}:{model} - no data")
            continue
        print(
            f"  {provider}:{model}\n"
            f"      levels={spec.effort_levels or '(not adjustable)'} "
            f"default={spec.default_effort} "
            f"always_on={spec.thinking_always_on} agentic={spec.agentic}"
        )


def demo_agentic_registry():
    """Models Kader is designed to run tool-using agents on."""
    print("\n=== Agentic models (static registry, no API key needed) ===")
    grouped = LLMProviderFactory.get_agentic_models()
    for provider, models in grouped.items():
        print(f"  {provider}: {', '.join(models)}")

    print(
        "\n  is_agentic_model('zai:glm-5.3') ->",
        LLMProviderFactory.is_agentic_model("zai:glm-5.3"),
    )
    print(
        "  is_agentic_model('openai:gpt-4o') ->",
        LLMProviderFactory.is_agentic_model("openai:gpt-4o"),
    )


def demo_live_effort():
    """Live calls: effort on a reasoning model + reading the thinking trace."""
    print("\n=== Live demos (only if an API key is configured) ===")

    openai_key = os.environ.get("OPENAI_API_KEY")
    if openai_key:
        from kader.providers.openai_compatible import (
            OpenAICompatibleProvider,
            OpenAIProviderConfig,
        )

        provider = OpenAICompatibleProvider(
            model="gpt-6.3-astra",
            provider_config=OpenAIProviderConfig(api_key=openai_key),
            # Provider-wide default; any request can still override it
            default_config=ModelConfig(reasoning_effort="low"),
        )
        response = provider.invoke(
            [Message.user("Say hello in five words.")],
            config=ModelConfig(reasoning_effort="medium"),
        )
        print(f"  gpt-6.3-astra: {response.content!r}")
        print(f"  usage: {response.usage}")
        if response.reasoning_content:
            print(f"  reasoning: {response.reasoning_content[:120]}...")
    else:
        print("  OPENAI_API_KEY not set - skipping OpenAI demo")

    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
    if anthropic_key:
        from kader.providers.anthropic import AnthropicProvider

        provider = AnthropicProvider(
            model="claude-sonnet-5-5",
            default_config=ModelConfig(reasoning_effort="high"),
        )
        response = provider.invoke([Message.user("Say hello in five words.")])
        print(f"  claude-sonnet-5-5: {response.content!r}")
        print(f"  usage: {response.usage}")
        if response.reasoning_content:
            print(f"  reasoning: {response.reasoning_content[:120]}...")
    else:
        print("  ANTHROPIC_API_KEY not set - skipping Anthropic demo")


def main():
    print("Reasoning / thinking effort in Kader")
    demo_effort_vocabulary()
    demo_model_catalog()
    demo_agentic_registry()
    demo_live_effort()
    print("\nDone.")


if __name__ == "__main__":
    main()

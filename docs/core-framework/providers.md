# Providers

Kader supports multiple LLM providers through a unified interface.

## Supported Providers

| Provider | Description |
|----------|-------------|
| OllamaProvider | Local LLM inference |
| GoogleProvider | Google Gemini models |
| AnthropicProvider | Anthropic Claude models |
| MistralProvider | Mistral AI models |
| OpenAICompatibleProvider | OpenAI and compatible APIs |

## OllamaProvider

For local LLM inference. Best for privacy, speed, and offline capability.

```python
from kader.providers import OllamaProvider, Message

provider = OllamaProvider(
    model="llama3.2",
    host="http://localhost:11434",
)

messages = [
    Message.system("You are helpful."),
    Message.user("What is Ollama?"),
]
response = provider.invoke(messages)
print(response.content)

# Streaming
for chunk in provider.stream(messages):
    print(chunk.content, end="", flush=True)

# Async
import asyncio
response = await provider.ainvoke(messages)
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model` | str | required | Model name |
| `host` | str | "http://localhost:11434" | Ollama server |
| `api_key` | str | None | Key for Ollama Cloud |
| `default_config` | ModelConfig | None | Defaults for every request |

## GoogleProvider

Google Gemini models via the Google GenAI SDK.

```python
from kader.providers import GoogleProvider, Message, ModelConfig

provider = GoogleProvider(
    model="gemini-2.0-flash",
    default_config=ModelConfig(temperature=0.7, max_tokens=2048),
)

response = provider.invoke([Message.user("Hello from Gemini!")])
```

Requires `GEMINI_API_KEY` in environment.

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model` | str | required | Model name |
| `api_key` | str | None | Used instead of `GEMINI_API_KEY` |
| `default_config` | ModelConfig | None | Defaults for every request, such as `temperature` and `max_tokens` |

## AnthropicProvider

Anthropic Claude models via the Anthropic SDK.

```python
from kader.providers import AnthropicProvider, Message, ModelConfig

provider = AnthropicProvider(
    model="claude-3-5-sonnet-20241022",
    default_config=ModelConfig(temperature=0.7),
)

response = provider.invoke([Message.user("Hello from Claude!")])
```

Requires `ANTHROPIC_API_KEY` in environment.

## MistralProvider

Mistral AI models for cloud inference.

```python
from kader.providers import MistralProvider, Message, ModelConfig

provider = MistralProvider(
    model="mistral-large-latest",
    default_config=ModelConfig(temperature=0.7),
)

response = provider.invoke([Message.user("Hello from Mistral!")])
```

Requires `MISTRAL_API_KEY` in environment.

## OpenAICompatibleProvider

Connect to OpenAI, Groq, OpenRouter, Moonshot AI, and other OpenAI-compatible APIs.

```python
from kader.providers import OpenAICompatibleProvider, Message, OpenAIProviderConfig

# Standard OpenAI
openai_provider = OpenAICompatibleProvider(
    model="gpt-4o",
    provider_config=OpenAIProviderConfig(
        api_key="your-openai-key",
    ),
)

# Groq (fast inference)
groq_provider = OpenAICompatibleProvider(
    model="llama-3.3-70b-versatile",
    provider_config=OpenAIProviderConfig(
        api_key="your-groq-key",
        base_url="https://api.groq.com/openai/v1",
    ),
)

# OpenRouter (200+ models)
openrouter_provider = OpenAICompatibleProvider(
    model="anthropic/claude-3.5-sonnet",
    provider_config=OpenAIProviderConfig(
        api_key="your-openrouter-key",
        base_url="https://openrouter.ai/api/v1",
    ),
)

# Moonshot AI (Kimi)
moonshot_provider = OpenAICompatibleProvider(
    model="kimi-k2.5",
    provider_config=OpenAIProviderConfig(
        api_key="your-moonshot-key",
        base_url="https://api.moonshot.cn/v1",
    ),
)
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model` | str | required | Model name |
| `provider_config` | OpenAIProviderConfig | None | API key, `base_url`, `timeout` and `max_retries` |
| `default_config` | ModelConfig | None | Defaults for every request |

## Message Helper

Use the `Message` class to create messages:

```python
from kader.providers import Message

messages = [
    Message.system("You are a helpful assistant."),
    Message.user("What is Python?"),
    Message.assistant("Python is a programming language."),
    Message.user("Tell me more."),
]
```

## Reasoning / thinking effort

Every provider accepts one effort vocabulary on `ModelConfig`, and each
provider translates it to its own dialect:

```python
from kader.providers import Message, ModelConfig

config = ModelConfig(reasoning_effort="high")
response = provider.invoke([Message.user("Refactor this module")], config=config)

# Or set it as the provider-wide default
provider = OpenAICompatibleProvider(
    model="gpt-6.3-astra",
    provider_config=OpenAIProviderConfig(api_key="..."),
    default_config=ModelConfig(reasoning_effort="medium"),
)
```

Accepted values (`ReasoningEffort`), from least to most reasoning compute:

`none` · `minimal` · `low` · `medium` · `high` · `xhigh` · `max`

| Provider | Parameter sent | Notes |
|----------|----------------|-------|
| OpenAI / OpenAI-compatible | `reasoning_effort` | Not sent unless the model is registered as reasoning (non-reasoning models would reject it) |
| Z.ai (GLM-5.3) | `reasoning_effort` + `thinking: {type: enabled}` | Thinking cannot be disabled; defaults to the model's own level (`max`) |
| OpenRouter | `reasoning: {effort}` | OpenRouter normalises effort per upstream model |
| DeepSeek V4 | `reasoning_effort` + `thinking: {type: enabled}` | Historical behaviour kept: effort defaults to `high` |
| Anthropic (adaptive models) | `thinking: {type: adaptive}` + `output_config.effort` | `budget_tokens` is deprecated there; a requested budget is ignored with a warning |
| Anthropic (legacy models) | `thinking: {type: enabled, budget_tokens}` | Set `ModelConfig.thinking_budget`; effort is ignored |
| Google Gemini | `thinking_config.thinking_level` | Mapped onto the installed SDK's enum, so `xhigh` clamps to `high` until `google-genai` grows the level |
| Ollama | `think` | `none` → `false`, `xhigh`/`max` → `high` |
| Mistral | *(not sent)* | The API supports `reasoning_effort`, but the pinned `mistralai<=1.12.0` SDK does not expose it |

**Clamp + warn.** Asking for a level a model does not support never breaks a
run: Kader maps it to the nearest supported level (preferring the cheaper
side) and logs a warning. Asking for `none` on an always-on model clamps to
that model's lowest level. Unknown models receive no reasoning parameters at
all.

```python
from kader.providers import resolve_effort

resolve_effort("xhigh", supported=["low", "medium", "high"])  # -> "high"
resolve_effort("none", supported=["low", "high", "max"])      # -> "low"
resolve_effort("medium", supported=["low", "high"])           # -> "low" (cheaper side)
```

The thinking trace comes back on the response:

```python
response = provider.invoke([Message.user("...")], config=config)
print(response.reasoning_content)  # None when the model did not return thoughts
```

Thinking tokens are billed as output on every provider; `Usage.reasoning_tokens`
carries them where the provider reports them, `Usage.cached_tokens` and
`Usage.cache_write_tokens` carry cache detail, and cost math bills cached
tokens once at the cached rate.

## Model catalog and agentic models

`kader.providers.model_catalog` holds what Kader knows about each model:
context window, effort ladder, default level, whether thinking is always on,
and whether it is an agentic model (tool calling + streaming + multi-step tool
loops). Every entry records a `source` and a `verified` date.

```python
from kader.providers import get_spec, list_agentic_models
from kader.providers import LLMProviderFactory

spec = get_spec("anthropic", "claude-sonnet-5-5-20260928")  # dated ids match
spec.effort_levels        # ("low", "medium", "high", "xhigh", "max")
spec.default_effort       # "high"
spec.thinking_always_on   # True
spec.agentic              # True

list_agentic_models("google")            # agentic Google models
LLMProviderFactory.get_flat_agentic_models()   # ["openai:gpt-6.3-astra", ...]
LLMProviderFactory.is_agentic_model("zai:glm-5.3")  # True
```

The registry is static, so it works without any provider API key; live
listings (`get_all_models()`, `list_models()`) still come from the providers.

### Endpoint overrides

OpenAI-compatible endpoints can be overridden with `<PROVIDER>_BASE_URL`
environment variables, e.g. `MOONSHOT_BASE_URL=https://api.moonshot.ai/v1`
for Moonshot's international platform.

### Pricing

Rate cards in this module were refreshed against provider pricing pages
(verified December 2026) and include cache-read, cache-write and
long-context tiers where the provider has them. Models retired on
2026-12-11 (GPT-5, GPT-5.1, GPT-5.6) were removed from the tables. Use
`find_pricing(table, model)` for exact-then-prefix lookup.

OpenCode Go is a subscription bundle rather than a per-token endpoint, so it
has no rate card: usage there is reported at zero cost
(`openai_compatible.BUNDLE_PROVIDERS`) and never falls through to another
provider's price for the same model id.


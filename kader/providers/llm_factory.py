"""LLM Provider Factory for Kader.

Factory pattern implementation for creating LLM provider instances
with automatic provider detection based on model name format.
"""

import os
from typing import Optional

from .anthropic import AnthropicProvider
from .base import BaseLLMProvider, ModelConfig
from .google import GoogleProvider
from .mistral import MistralProvider
from .model_catalog import get_spec, list_agentic_models
from .ollama import DEFAULT_CLOUD_HOST, DEFAULT_LOCAL_HOST, OllamaProvider
from .openai_compatible import OpenAICompatibleProvider, OpenAIProviderConfig


class LLMProviderFactory:
    """
    Factory for creating LLM provider instances.

    Supports multiple providers with automatic detection based on model name format.
    Model names can be specified as:
    - "provider:model" (e.g., "google:gemini-2.5-flash", "ollama:kimi-k2.5:cloud")
    - "model" (defaults to Ollama for backward compatibility)

    Supported providers:
    - ollama: Local models via Ollama
    - google: Google Gemini models
    - mistral: Mistral AI models
    - anthropic: Anthropic Claude models
    - openai: OpenAI models (GPT-4, GPT-4o, etc.)
    - moonshot: Moonshot AI models (kimi-k2.5, etc.)
    - zai: Z.ai models (GLM-5, GLM-4, etc.)
    - openrouter: OpenRouter models (access to 200+ models)
    - opencode: OpenCode Zen models (Claude, Gemini, GPT, and more)
    - groq: Groq models (Llama 4, Llama 3, Qwen, GPT OSS with ultra-fast inference)

    Example:
        factory = LLMProviderFactory()
        provider = factory.create_provider("google:gemini-2.5-flash")

        # Or with default provider (Ollama)
        provider = factory.create_provider("kimi-k2.5:cloud")

        # OpenAI-compatible providers
        provider = factory.create_provider("openai:gpt-4o")
        provider = factory.create_provider("moonshot:kimi-k2.5")
        provider = factory.create_provider("zai:glm-5")
        provider = factory.create_provider("openrouter:anthropic/claude-3.5-sonnet")
        provider = factory.create_provider("opencode:claude-sonnet-4-5")
        provider = factory.create_provider("groq:llama-3.3-70b-versatile")

    Endpoints can be overridden with ``<PROVIDER>_BASE_URL`` environment
    variables (e.g. ``MOONSHOT_BASE_URL=https://api.moonshot.ai/v1`` for
    Moonshot's international platform).
    """

    # Registered provider classes
    PROVIDERS: dict[str, type[BaseLLMProvider]] = {
        "ollama": OllamaProvider,
        "google": GoogleProvider,
        "mistral": MistralProvider,
        "anthropic": AnthropicProvider,
        "openai": OpenAICompatibleProvider,
        "moonshot": OpenAICompatibleProvider,
        "zai": OpenAICompatibleProvider,
        "openrouter": OpenAICompatibleProvider,
        "opencode": OpenAICompatibleProvider,
        "opencode_go": OpenAICompatibleProvider,
        "groq": OpenAICompatibleProvider,
    }

    # OpenAI-compatible provider configurations
    PROVIDER_CONFIGS: dict[str, dict] = {
        "openai": {
            "base_url": None,  # Uses default OpenAI URL
            "env_key": "OPENAI_API_KEY",
        },
        "moonshot": {
            "base_url": "https://api.moonshot.cn/v1",
            "env_key": "MOONSHOT_API_KEY",
        },
        "zai": {
            "base_url": "https://api.z.ai/api/paas/v4/",
            "env_key": "ZAI_API_KEY",
        },
        "openrouter": {
            "base_url": "https://openrouter.ai/api/v1",
            "env_key": "OPENROUTER_API_KEY",
        },
        "opencode": {
            "base_url": "https://opencode.ai/zen/v1",
            "env_key": "OPENCODE_API_KEY",
        },
        "opencode_go": {
            "base_url": "https://opencode.ai/zen/go/v1",
            "env_key": "OPENCODE_GO_API_KEY",
        },
        "groq": {
            "base_url": "https://api.groq.com/openai/v1",
            "env_key": "GROQ_API_KEY",
        },
    }

    # Default provider when no prefix is specified
    DEFAULT_PROVIDER = "ollama"

    @classmethod
    def parse_model_name(cls, model_string: str) -> tuple[str, str]:
        """
        Parse model string to extract provider and model name.

        Args:
            model_string: Model string in format "provider:model" or just "model"

        Returns:
            Tuple of (provider_name, model_name)
        """
        # Check if the string starts with a known provider prefix
        for provider_name in cls.PROVIDERS.keys():
            prefix = f"{provider_name}:"
            if model_string.lower().startswith(prefix):
                return provider_name, model_string[len(prefix) :]

        # No known provider prefix found, use default
        return cls.DEFAULT_PROVIDER, model_string

    @classmethod
    def create_provider(
        cls,
        model_string: str,
        config: Optional[ModelConfig] = None,
    ) -> BaseLLMProvider:
        """
        Create an LLM provider instance.

        Args:
            model_string: Model identifier (e.g., "google:gemini-2.5-flash" or "kimi-k2.5:cloud")
            config: Optional model configuration

        Returns:
            Configured provider instance

        Raises:
            ValueError: If provider is not supported or API key is missing
        """
        provider_name, model_name = cls.parse_model_name(model_string)

        provider_class = cls.PROVIDERS.get(provider_name)
        if not provider_class:
            supported = ", ".join(cls.PROVIDERS.keys())
            raise ValueError(
                f"Unknown provider: {provider_name}. Supported: {supported}"
            )

        # Handle OpenAI-compatible providers
        if provider_class == OpenAICompatibleProvider:
            return cls._create_openai_compatible_provider(
                provider_name, model_name, config
            )

        # Handle Anthropic provider (needs api_key from env)
        if provider_class == AnthropicProvider:
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError(
                    "ANTHROPIC API key not found. "
                    "Please set ANTHROPIC_API_KEY in your ~/.kader/.env file"
                )
            return AnthropicProvider(
                model=model_name,
                api_key=api_key,
                default_config=config,
            )

        # Handle Ollama provider (needs api_key for cloud models)
        if provider_name == "ollama":
            ollama_api_key = os.environ.get("OLLAMA_API_KEY")

            # Strip :cloud suffix if present (we add it for display purposes)
            actual_model_name = model_name.replace(":cloud", "")

            # Use cloud host if API key is available
            host = DEFAULT_CLOUD_HOST if ollama_api_key else None

            return OllamaProvider(
                model=actual_model_name,
                host=host,
                api_key=ollama_api_key,
                default_config=config,
            )

        return provider_class(model=model_name, default_config=config)

    @classmethod
    def _create_openai_compatible_provider(
        cls,
        provider_name: str,
        model_name: str,
        config: Optional[ModelConfig] = None,
    ) -> OpenAICompatibleProvider:
        """
        Create an OpenAI-compatible provider with proper configuration.

        Args:
            provider_name: Name of the provider (openai, moonshot, zai, openrouter, opencode, groq)
            model_name: The model identifier
            config: Optional model configuration

        Returns:
            Configured OpenAICompatibleProvider instance

        Raises:
            ValueError: If API key is not configured
        """
        provider_config = cls.PROVIDER_CONFIGS.get(provider_name, {})
        env_key = provider_config.get("env_key", "OPENAI_API_KEY")
        base_url = provider_config.get("base_url")

        # Allow overriding the endpoint per provider, e.g. Moonshot's
        # international platform (https://api.moonshot.ai/v1) instead of the
        # CN endpoint configured by default: MOONSHOT_BASE_URL=...
        base_url_override = os.environ.get(f"{provider_name.upper()}_BASE_URL")
        if base_url_override:
            base_url = base_url_override

        # Get API key from environment
        api_key = os.environ.get(env_key)
        if not api_key:
            raise ValueError(
                f"{provider_name.upper()} API key not found. "
                f"Please set {env_key} in your ~/.kader/.env file"
            )

        # Create provider configuration
        openai_config = OpenAIProviderConfig(
            api_key=api_key,
            base_url=base_url,
        )

        return OpenAICompatibleProvider(
            model=model_name,
            provider_config=openai_config,
            default_config=config,
        )

    @classmethod
    def get_all_models(cls) -> dict[str, list[str]]:
        """
        Get all available models from all registered providers.

        Returns:
            Dictionary mapping provider names to their available models
            (with provider prefix included in model names)
        """
        models: dict[str, list[str]] = {}

        # Get Ollama models (local first)
        try:
            ollama_models = OllamaProvider.get_supported_models(host=DEFAULT_LOCAL_HOST)
            models["ollama"] = [f"ollama:{m}" for m in ollama_models]
        except Exception:
            models["ollama"] = []

        # Also try Ollama Cloud if API key is available
        ollama_api_key = os.environ.get("OLLAMA_API_KEY")
        if ollama_api_key:
            try:
                cloud_models = OllamaProvider.get_supported_models(
                    host=DEFAULT_CLOUD_HOST, api_key=ollama_api_key
                )
                existing = set(models.get("ollama", []))
                for m in cloud_models:
                    # Add :cloud suffix to distinguish from local models
                    prefixed = f"ollama:{m}:cloud"
                    if prefixed.replace(":cloud", "") not in existing:
                        models["ollama"].append(prefixed)
            except Exception:
                pass  # Cloud failed, but local models still available

        # Get Google models
        try:
            google_models = GoogleProvider.get_supported_models()
            models["google"] = [f"google:{m}" for m in google_models]
        except Exception:
            models["google"] = []

        # Get Mistral models
        try:
            mistral_models = MistralProvider.get_supported_models()
            models["mistral"] = [f"mistral:{m}" for m in mistral_models]
        except Exception:
            models["mistral"] = []

        # Get Anthropic models
        try:
            anthropic_models = AnthropicProvider.get_supported_models()
            models["anthropic"] = [f"anthropic:{m}" for m in anthropic_models]
        except Exception:
            models["anthropic"] = []

        # Get OpenAI-compatible provider models
        for provider_name in [
            "openai",
            "moonshot",
            "zai",
            "openrouter",
            "opencode",
            "opencode_go",
            "groq",
        ]:
            try:
                provider_config = cls.PROVIDER_CONFIGS.get(provider_name, {})
                env_key = provider_config.get("env_key", "OPENAI_API_KEY")
                base_url = provider_config.get("base_url")

                api_key = os.environ.get(env_key)
                if api_key:
                    config = OpenAIProviderConfig(
                        api_key=api_key,
                        base_url=base_url,
                    )
                    provider_models = OpenAICompatibleProvider.get_supported_models(
                        config
                    )
                    models[provider_name] = [
                        f"{provider_name}:{m}" for m in provider_models
                    ]
                else:
                    models[provider_name] = []
            except Exception:
                models[provider_name] = []

        return models

    @classmethod
    def get_flat_model_list(cls) -> list[str]:
        """
        Get a flattened list of all available models with provider prefixes.

        Returns:
            List of model strings in "provider:model" format
        """
        all_models = cls.get_all_models()
        flat_list: list[str] = []
        for models in all_models.values():
            flat_list.extend(models)
        return flat_list

    @classmethod
    def get_agentic_models(cls) -> dict[str, list[str]]:
        """
        Get the catalog's agentic models, grouped by provider.

        Unlike get_all_models() this needs no API keys: it answers "which
        models is this project designed to run agents on?" from the static
        model catalog (tools + streaming + multi-step tool loops).

        Returns:
            Mapping of provider name to "provider:model" strings
        """
        grouped: dict[str, list[str]] = {}
        for spec in list_agentic_models():
            grouped.setdefault(spec.provider, []).append(
                f"{spec.provider}:{spec.model}"
            )
        return grouped

    @classmethod
    def get_flat_agentic_models(cls) -> list[str]:
        """
        Get a flattened list of the catalog's agentic models.

        Returns:
            List of model strings in "provider:model" format
        """
        flat: list[str] = []
        for models in cls.get_agentic_models().values():
            flat.extend(models)
        return flat

    @classmethod
    def is_agentic_model(cls, model_string: str) -> bool:
        """
        Check whether a model string is registered as an agentic model.

        Args:
            model_string: Model identifier, with or without a provider prefix

        Returns:
            True when the catalog marks the model as agentic
        """
        provider_name, model_name = cls.parse_model_name(model_string)
        spec = get_spec(provider_name, model_name)
        return bool(spec and spec.agentic)

    @classmethod
    def is_provider_available(cls, provider_name: str) -> bool:
        """
        Check if a provider is available and configured.

        Args:
            provider_name: Name of the provider to check

        Returns:
            True if provider is available and has models, False otherwise
        """
        provider_name = provider_name.lower()
        if provider_name not in cls.PROVIDERS:
            return False

        # Handle OpenAI-compatible providers
        if cls.PROVIDERS[provider_name] == OpenAICompatibleProvider:
            try:
                provider_config = cls.PROVIDER_CONFIGS.get(provider_name, {})
                env_key = provider_config.get("env_key", "OPENAI_API_KEY")
                base_url = provider_config.get("base_url")

                api_key = os.environ.get(env_key)
                if not api_key:
                    return False

                config = OpenAIProviderConfig(
                    api_key=api_key,
                    base_url=base_url,
                )
                models = OpenAICompatibleProvider.get_supported_models(config)
                return len(models) > 0
            except Exception:
                return False

        # Try to get models to verify provider is working
        try:
            provider_class = cls.PROVIDERS[provider_name]

            # Special handling for Ollama: check both local and cloud
            if provider_name == "ollama":
                local_models = provider_class.get_supported_models(
                    host=DEFAULT_LOCAL_HOST
                )
                if local_models:
                    return True
                # Also try cloud if API key is available
                ollama_api_key = os.environ.get("OLLAMA_API_KEY")
                if ollama_api_key:
                    cloud_models = provider_class.get_supported_models(
                        host=DEFAULT_CLOUD_HOST, api_key=ollama_api_key
                    )
                    return len(cloud_models) > 0
                return False

            models = provider_class.get_supported_models()
            return len(models) > 0
        except Exception:
            return False

    @classmethod
    def get_provider_env_key(cls, provider_name: str) -> str:
        """
        Get the environment variable name for a provider's API key.

        Args:
            provider_name: Name of the provider (e.g., "openai", "google")

        Returns:
            Environment variable name (e.g., "OPENAI_API_KEY", "GEMINI_API_KEY")
        """
        provider_name = provider_name.lower()

        # OpenAI-compatible providers use PROVIDER_CONFIGS env_key
        if provider_name in cls.PROVIDER_CONFIGS:
            return cls.PROVIDER_CONFIGS[provider_name]["env_key"]

        # Non-OpenAI-compatible providers
        provider_env_keys = {
            "ollama": "OLLAMA_API_KEY",
            "google": "GEMINI_API_KEY",
            "mistral": "MISTRAL_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
        }
        if provider_name in provider_env_keys:
            return provider_env_keys[provider_name]

        raise ValueError(f"Unknown provider: {provider_name}")

    @classmethod
    def get_provider_name(cls, model_string: str) -> str:
        """
        Get the provider name for a given model string.

        Args:
            model_string: Model string in format "provider:model" or just "model"

        Returns:
            Provider name (e.g., "ollama", "google")
        """
        provider_name, _ = cls.parse_model_name(model_string)
        return provider_name

"""
Ollama LLM Provider implementation.

Provides synchronous and asynchronous access to Ollama models,
including both local and cloud (ollama.com) models.
"""

import os
from typing import AsyncIterator, Iterator

from ollama import AsyncClient, Client
from ollama._types import Options

from .base import (
    BaseLLMProvider,
    CostInfo,
    LLMResponse,
    Message,
    ModelConfig,
    ModelInfo,
    StreamChunk,
    Usage,
    resolve_effort,
)
from .model_catalog import get_spec

DEFAULT_LOCAL_HOST = "http://localhost:11434"
DEFAULT_CLOUD_HOST = "https://ollama.com"

# Ollama's `think` parameter accepts bool | "low" | "medium" | "high".
OLLAMA_THINK_LEVELS: tuple[str, ...] = ("none", "low", "medium", "high")


class OllamaProvider(BaseLLMProvider):
    """
    Ollama LLM Provider.

    Provides access to locally-running Ollama models with full support
    for synchronous and asynchronous operations, including streaming.

    Example:
        provider = OllamaProvider(model="llama3.2")
        response = provider.invoke([Message.user("Hello!")])
        print(response.content)
    """

    def __init__(
        self,
        model: str,
        host: str | None = None,
        api_key: str | None = None,
        default_config: ModelConfig | None = None,
    ) -> None:
        """
        Initialize the Ollama provider.

        Args:
            model: The Ollama model identifier (e.g., "llama3.2", "gpt-oss:120b-cloud")
            host: Optional Ollama server host (default: http://localhost:11434)
            api_key: Optional API key for Ollama Cloud (ollama.com)
            default_config: Default configuration for all requests
        """
        super().__init__(model=model, default_config=default_config)
        self._host = host
        self._api_key = api_key or os.environ.get("OLLAMA_API_KEY")

        headers = None
        if self._api_key:
            headers = {"Authorization": f"Bearer {self._api_key}"}

        if host:
            self._client = Client(host=host, headers=headers)
            self._async_client = AsyncClient(host=host, headers=headers)
        else:
            self._client = Client()
            self._async_client = AsyncClient()

    def _convert_messages(self, messages: list[Message]) -> list[dict]:
        """Convert Message objects to Ollama format."""
        return [msg.to_dict() for msg in messages]

    def _convert_config_to_options(self, config: ModelConfig) -> Options:
        """Convert ModelConfig to Ollama Options."""
        return Options(
            temperature=config.temperature if config.temperature != 1.0 else None,
            num_predict=config.max_tokens,
            top_p=config.top_p if config.top_p != 1.0 else None,
            top_k=config.top_k,
            frequency_penalty=config.frequency_penalty
            if config.frequency_penalty != 0.0
            else None,
            presence_penalty=config.presence_penalty
            if config.presence_penalty != 0.0
            else None,
            stop=config.stop_sequences,
            seed=config.seed,
        )

    def _resolve_think(self, config: ModelConfig) -> bool | str | None:
        """Map Kader's effort vocabulary onto Ollama's ``think`` parameter.

        Args:
            config: The merged request configuration

        Returns:
            False (thinking off), "low"/"medium"/"high", or None to let the
            model/server use its own default
        """
        effort = resolve_effort(
            config.reasoning_effort,
            supported=OLLAMA_THINK_LEVELS,
            context=f"ollama:{self._model}",
        )
        if effort is None:
            return None
        if effort == "none":
            return False
        return effort

    def _parse_response(self, response) -> LLMResponse:
        """Parse Ollama ChatResponse to LLMResponse."""
        # Extract usage information
        usage = Usage(
            prompt_tokens=getattr(response, "prompt_eval_count", 0) or 0,
            completion_tokens=getattr(response, "eval_count", 0) or 0,
        )

        # Extract content from message
        content = ""
        tool_calls = None
        reasoning_content = None
        if hasattr(response, "message"):
            content = response.message.content or ""
            thinking = getattr(response.message, "thinking", None)
            reasoning_content = (
                thinking if isinstance(thinking, str) and thinking else None
            )
            if hasattr(response.message, "tool_calls") and response.message.tool_calls:
                tool_calls = [
                    {
                        "id": f"call_{i}",
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for i, tc in enumerate(response.message.tool_calls)
                ]

        # Determine finish reason
        finish_reason = "stop"
        if getattr(response, "done_reason", None):
            done_reason = response.done_reason
            if done_reason == "stop":
                finish_reason = "stop"
            elif done_reason == "length":
                finish_reason = "length"

        return LLMResponse(
            content=content,
            model=getattr(response, "model", self._model),
            usage=usage,
            finish_reason=finish_reason,
            tool_calls=tool_calls,
            raw_response=response,
            reasoning_content=reasoning_content,
            created=getattr(response, "created_at", None),
        )

    def _parse_stream_chunk(
        self, chunk, accumulated_content: str, accumulated_reasoning: str = ""
    ) -> StreamChunk:
        """Parse streaming chunk to StreamChunk."""
        delta = ""
        reasoning_delta = ""
        if hasattr(chunk, "message") and chunk.message.content:
            delta = chunk.message.content
        if hasattr(chunk, "message"):
            thinking = getattr(chunk.message, "thinking", None)
            reasoning_delta = thinking if isinstance(thinking, str) else ""

        usage = None
        if getattr(chunk, "done", False):
            usage = Usage(
                prompt_tokens=getattr(chunk, "prompt_eval_count", 0) or 0,
                completion_tokens=getattr(chunk, "eval_count", 0) or 0,
            )

        finish_reason = None
        if getattr(chunk, "done", False):
            finish_reason = "stop"
            done_reason = getattr(chunk, "done_reason", None)
            if done_reason == "length":
                finish_reason = "length"

        return StreamChunk(
            content=accumulated_content + delta,
            delta=delta,
            finish_reason=finish_reason,
            usage=usage,
            reasoning_content=(
                accumulated_reasoning + reasoning_delta
                if (accumulated_reasoning or reasoning_delta)
                else None
            ),
        )

    # -------------------------------------------------------------------------
    # Synchronous Methods
    # -------------------------------------------------------------------------

    def invoke(
        self,
        messages: list[Message],
        config: ModelConfig | None = None,
    ) -> LLMResponse:
        """
        Synchronously invoke the Ollama model.

        Args:
            messages: List of messages in the conversation
            config: Optional configuration overrides

        Returns:
            LLMResponse with the model's response
        """
        merged_config = self._merge_config(config)
        options = self._convert_config_to_options(merged_config)
        think = self._resolve_think(merged_config)

        # Handle response format properly for Ollama
        format_param = None
        if merged_config.response_format:
            resp_format_type = merged_config.response_format.get("type")
            if resp_format_type == "json_object":
                format_param = "json"
            elif resp_format_type == "text":
                format_param = ""  # Default, no special format
            # For 'object' type and other types, don't set format (Ollama doesn't support all OpenAI formats)

        response = self._client.chat(
            model=self._model,
            messages=self._convert_messages(messages),
            options=options,
            tools=merged_config.tools,
            format=format_param,
            think=think,
            stream=False,
        )

        llm_response = self._parse_response(response)
        self._update_tracking(llm_response)
        return llm_response

    def stream(
        self,
        messages: list[Message],
        config: ModelConfig | None = None,
    ) -> Iterator[StreamChunk]:
        """
        Synchronously stream the Ollama model response.

        Args:
            messages: List of messages in the conversation
            config: Optional configuration overrides

        Yields:
            StreamChunk objects as they arrive
        """
        merged_config = self._merge_config(config)
        options = self._convert_config_to_options(merged_config)
        think = self._resolve_think(merged_config)

        # Handle response format properly for Ollama
        format_param = None
        if merged_config.response_format:
            resp_format_type = merged_config.response_format.get("type")
            if resp_format_type == "json_object":
                format_param = "json"
            elif resp_format_type == "text":
                format_param = ""  # Default, no special format
            # For 'object' type and other types, don't set format (Ollama doesn't support all OpenAI formats)

        response_stream = self._client.chat(
            model=self._model,
            messages=self._convert_messages(messages),
            options=options,
            tools=merged_config.tools,
            format=format_param,
            think=think,
            stream=True,
        )

        accumulated_content = ""
        accumulated_reasoning = ""
        for chunk in response_stream:
            stream_chunk = self._parse_stream_chunk(
                chunk, accumulated_content, accumulated_reasoning
            )
            accumulated_content = stream_chunk.content
            if stream_chunk.reasoning_content:
                accumulated_reasoning = stream_chunk.reasoning_content
            yield stream_chunk

            # Update tracking on final chunk
            if stream_chunk.is_final and stream_chunk.usage:
                final_response = LLMResponse(
                    content=accumulated_content,
                    model=self._model,
                    usage=stream_chunk.usage,
                    finish_reason=stream_chunk.finish_reason,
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
        """
        Asynchronously invoke the Ollama model.

        Args:
            messages: List of messages in the conversation
            config: Optional configuration overrides

        Returns:
            LLMResponse with the model's response
        """
        merged_config = self._merge_config(config)
        options = self._convert_config_to_options(merged_config)
        think = self._resolve_think(merged_config)

        # Handle response format properly for Ollama
        format_param = None
        if merged_config.response_format:
            resp_format_type = merged_config.response_format.get("type")
            if resp_format_type == "json_object":
                format_param = "json"
            elif resp_format_type == "text":
                format_param = ""  # Default, no special format
            # For 'object' type and other types, don't set format (Ollama doesn't support all OpenAI formats)

        response = await self._async_client.chat(
            model=self._model,
            messages=self._convert_messages(messages),
            options=options,
            tools=merged_config.tools,
            format=format_param,
            think=think,
            stream=False,
        )

        llm_response = self._parse_response(response)
        self._update_tracking(llm_response)
        return llm_response

    async def astream(
        self,
        messages: list[Message],
        config: ModelConfig | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """
        Asynchronously stream the Ollama model response.

        Args:
            messages: List of messages in the conversation
            config: Optional configuration overrides

        Yields:
            StreamChunk objects as they arrive
        """
        merged_config = self._merge_config(config)
        options = self._convert_config_to_options(merged_config)
        think = self._resolve_think(merged_config)

        # Handle response format properly for Ollama
        format_param = None
        if merged_config.response_format:
            resp_format_type = merged_config.response_format.get("type")
            if resp_format_type == "json_object":
                format_param = "json"
            elif resp_format_type == "text":
                format_param = ""  # Default, no special format
            # For 'object' type and other types, don't set format (Ollama doesn't support all OpenAI formats)

        response_stream = await self._async_client.chat(
            model=self._model,
            messages=self._convert_messages(messages),
            options=options,
            tools=merged_config.tools,
            format=format_param,
            think=think,
            stream=True,
        )

        accumulated_content = ""
        accumulated_reasoning = ""
        async for chunk in response_stream:
            stream_chunk = self._parse_stream_chunk(
                chunk, accumulated_content, accumulated_reasoning
            )
            accumulated_content = stream_chunk.content
            if stream_chunk.reasoning_content:
                accumulated_reasoning = stream_chunk.reasoning_content
            yield stream_chunk

            # Update tracking on final chunk
            if stream_chunk.is_final and stream_chunk.usage:
                final_response = LLMResponse(
                    content=accumulated_content,
                    model=self._model,
                    usage=stream_chunk.usage,
                    finish_reason=stream_chunk.finish_reason,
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
        """
        Estimate token count for text or messages.

        Note: Ollama doesn't provide a direct tokenization API,
        so this is an approximation based on character count.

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
        """
        Estimate cost for usage.

        Note: Ollama runs locally, so there's no API cost.

        Args:
            usage: Token usage information

        Returns:
            CostInfo with zero cost (Ollama is free/local)
        """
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
        """Get information about the current model."""
        spec = get_spec("ollama", self._model)
        try:
            info = self._client.show(self._model)
            return ModelInfo(
                name=self._model,
                provider="ollama",
                context_window=info.get("model_info", {}).get("context_length", 4096),
                max_output_tokens=info.get("model_info", {}).get("max_output_tokens"),
                supports_tools=True,
                supports_streaming=True,
                supports_reasoning=spec.reasoning if spec else False,
                reasoning_effort_levels=(
                    list(spec.effort_levels) if spec and spec.effort_levels else None
                ),
                default_reasoning_effort=spec.default_effort if spec else None,
                thinking_always_on=spec.thinking_always_on if spec else False,
                agentic=spec.agentic if spec else False,
                capabilities={
                    "family": info.get("details", {}).get("family"),
                    "parameter_size": info.get("details", {}).get("parameter_size"),
                    "quantization": info.get("details", {}).get("quantization_level"),
                    **(
                        {"source": spec.source, "verified": spec.verified}
                        if spec
                        else {}
                    ),
                },
            )
        except Exception:
            return None

    @classmethod
    def get_supported_models(
        cls, host: str | None = None, api_key: str | None = None
    ) -> list[str]:
        """
        Get list of models available on the Ollama server.

        Args:
            host: Optional Ollama server host (e.g., "http://localhost:11434" or "https://ollama.com")
            api_key: Optional API key for Ollama Cloud

        Returns:
            List of available model names
        """
        api_key = api_key or os.environ.get("OLLAMA_API_KEY")
        headers = None
        if api_key:
            headers = {"Authorization": f"Bearer {api_key}"}

        try:
            client = (
                Client(host=host, headers=headers) if host else Client(headers=headers)
            )
            response = client.list()
            models = [model.model for model in response.models]
            models_config = {}
            for model in models:
                models_config[model] = client.show(model)
            accepted_capabilities = ["completion", "tools"]
            return [
                model
                for model, config in models_config.items()
                if set(accepted_capabilities).issubset(set(config.capabilities))
            ]
        except Exception:
            return []

    def list_models(self) -> list[str]:
        """List all available models on the Ollama server."""
        return self.get_supported_models(self._host, self._api_key)

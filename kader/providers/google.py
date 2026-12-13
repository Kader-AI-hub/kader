"""
Google LLM Provider implementation.

Provides synchronous and asynchronous access to Google Gemini models
via the Google Gen AI SDK.
"""

import os
from typing import AsyncIterator, Iterator

from google import genai
from google.api_core import exceptions as google_exceptions
from google.api_core import retry
from google.genai import types
from loguru import logger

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

# Thinking levels the installed google-genai SDK accepts (ThinkingLevel enum).
# The catalog may know higher levels (e.g. XHIGH on Gemini 4 Neon) that this
# SDK version cannot express; those clamp down to the highest level it has.
SDK_THINKING_LEVELS: tuple[str, ...] = ("minimal", "low", "medium", "high")


def _is_retryable_error(exc: Exception) -> bool:
    """
    Check if an exception is retryable.

    Retries on transient errors (network issues, 500s, 503s)
    and rate limit errors (429).
    """
    # Check for standard transient errors
    if retry.if_transient_error(exc):
        return True

    # Check for rate limit errors (429)
    # The error message contains 'RESOURCE_EXHAUSTED' or '429'
    if isinstance(exc, google_exceptions.GoogleAPIError):
        error_message = str(exc).lower()
        if any(
            keyword in error_message
            for keyword in ["resource_exhausted", "429", "quota", "rate limit"]
        ):
            return True

    # Check for ClientError from google.genai with 429 status
    error_str = str(exc).lower()
    if "429" in error_str or "resource_exhausted" in error_str:
        return True

    return False


# Retry configuration for transient and rate limit errors
GEMINI_RETRY_CONFIG = retry.Retry(
    predicate=_is_retryable_error,
    initial=5.0,
    maximum=60.0,
    multiplier=2.0,
    timeout=600,
)

GEMINI_RETRY_CONFIG_ASYNC = retry.AsyncRetry(
    predicate=_is_retryable_error,
    initial=5.0,
    maximum=60.0,
    multiplier=2.0,
    timeout=600,
)

# Pricing data for Gemini models (per 1M tokens, in USD)
# Source: https://ai.google.dev/pricing - verified 2026-12-10
# Gemini 4 output prices include thinking tokens; thinking cannot be disabled.
GEMINI_PRICING: dict[str, ModelPricing] = {
    # Gemini 4 family (agentic frontier; implicit caching only)
    "gemini-4-carbon": ModelPricing(
        input_cost_per_million=4.00,
        output_cost_per_million=20.00,
        cached_input_cost_per_million=0.20,
    ),
    "gemini-4-neon": ModelPricing(
        input_cost_per_million=3.00,
        output_cost_per_million=15.00,
        cached_input_cost_per_million=0.15,
    ),
    "gemini-4-hydrogen": ModelPricing(
        input_cost_per_million=1.50,
        output_cost_per_million=7.50,
        cached_input_cost_per_million=0.075,
    ),
    # Deprecated 2026-12-01; calls auto-route to Carbon from 2026-12-15
    "gemini-4-argon": ModelPricing(
        input_cost_per_million=4.00,
        output_cost_per_million=20.00,
        cached_input_cost_per_million=0.20,
    ),
    # Gemini 3.x family. 3.8 Flash intro pricing ($0.75/$3.75) runs through
    # 2026-12-31 and then moves to $1.50/$7.50.
    "gemini-3.8-flash": ModelPricing(
        input_cost_per_million=0.75,
        output_cost_per_million=3.75,
        cached_input_cost_per_million=0.075,
    ),
    "gemini-3.5-flash": ModelPricing(
        input_cost_per_million=1.50,
        output_cost_per_million=9.00,
        cached_input_cost_per_million=0.15,
    ),
    "gemini-3.5-flash-lite": ModelPricing(
        input_cost_per_million=0.30,
        output_cost_per_million=2.50,
        cached_input_cost_per_million=0.03,
    ),
    "gemini-3-flash": ModelPricing(
        input_cost_per_million=0.50,
        output_cost_per_million=3.00,
        cached_input_cost_per_million=0.05,
    ),
    "gemini-3.1-flash-lite": ModelPricing(
        input_cost_per_million=0.25,
        output_cost_per_million=1.50,
        cached_input_cost_per_million=0.03,
    ),
    # Gemini 3.1 Pro steps up above 200K input
    "gemini-3.1-pro": ModelPricing(
        input_cost_per_million=2.00,
        output_cost_per_million=12.00,
        cached_input_cost_per_million=0.20,
        long_context_threshold_tokens=200_000,
        long_context_input_cost_per_million=4.00,
        long_context_output_cost_per_million=18.00,
    ),
    # Gemini 2.5 / 2.0 generation (still served; legacy)
    "gemini-2.5-flash": ModelPricing(
        input_cost_per_million=0.15,
        output_cost_per_million=0.60,
        cached_input_cost_per_million=0.0375,
    ),
    "gemini-2.5-flash-preview-05-20": ModelPricing(
        input_cost_per_million=0.15,
        output_cost_per_million=0.60,
        cached_input_cost_per_million=0.0375,
    ),
    "gemini-2.5-pro": ModelPricing(
        input_cost_per_million=1.25,
        output_cost_per_million=10.00,
        cached_input_cost_per_million=0.3125,
    ),
    "gemini-2.5-pro-preview-05-06": ModelPricing(
        input_cost_per_million=1.25,
        output_cost_per_million=10.00,
        cached_input_cost_per_million=0.3125,
    ),
    "gemini-2.0-flash": ModelPricing(
        input_cost_per_million=0.10,
        output_cost_per_million=0.40,
        cached_input_cost_per_million=0.025,
    ),
    "gemini-2.0-flash-lite": ModelPricing(
        input_cost_per_million=0.075,
        output_cost_per_million=0.30,
        cached_input_cost_per_million=0.01875,
    ),
    "gemini-1.5-flash": ModelPricing(
        input_cost_per_million=0.075,
        output_cost_per_million=0.30,
        cached_input_cost_per_million=0.01875,
    ),
    "gemini-1.5-pro": ModelPricing(
        input_cost_per_million=1.25,
        output_cost_per_million=5.00,
        cached_input_cost_per_million=0.3125,
    ),
}


class GoogleProvider(BaseLLMProvider):
    """
    Google LLM Provider.

    Provides access to Google Gemini models with full support
    for synchronous and asynchronous operations, including streaming.

    The API key is loaded from (in order of priority):
    1. The `api_key` parameter passed to the constructor
    2. The GEMINI_API_KEY environment variable (loaded from ~/.kader/.env)
    3. The GOOGLE_API_KEY environment variable

    Example:
        provider = GoogleProvider(model="gemini-2.5-flash")
        response = provider.invoke([Message.user("Hello!")])
        print(response.content)
    """

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        default_config: ModelConfig | None = None,
    ) -> None:
        """
        Initialize the Google provider.

        Args:
            model: The Gemini model identifier (e.g., "gemini-2.5-flash")
            api_key: Optional API key. If not provided, uses GEMINI_API_KEY
                     from ~/.kader/.env or GOOGLE_API_KEY environment variable.
            default_config: Default configuration for all requests
        """
        super().__init__(model=model, default_config=default_config)

        # Resolve API key: parameter > GEMINI_API_KEY > GOOGLE_API_KEY
        if api_key is None:
            api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get(
                "GOOGLE_API_KEY"
            )
            # Filter out empty strings from the .env default
            if api_key == "":
                api_key = None

        self._api_key = api_key
        self._client = genai.Client(api_key=api_key) if api_key else genai.Client()

    def _convert_messages(
        self, messages: list[Message]
    ) -> tuple[list[types.Content], str | None]:
        """
        Convert Message objects to Google GenAI Content format.

        Returns:
            Tuple of (contents list, system_instruction if present)
        """
        contents: list[types.Content] = []
        system_instruction: str | None = None

        for msg in messages:
            if msg.role == "system":
                # System messages are handled separately in Google's API
                system_instruction = msg.content
            elif msg.role == "user":
                contents.append(
                    types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=msg.content)],
                    )
                )
            elif msg.role == "assistant":
                parts: list[types.Part] = []
                if msg.content:
                    parts.append(types.Part.from_text(text=msg.content))
                if msg.tool_calls:
                    for tc in msg.tool_calls:
                        # Build function call part with thought_signature if available
                        func_call = types.FunctionCall(
                            name=tc["function"]["name"],
                            args=tc["function"]["arguments"]
                            if isinstance(tc["function"]["arguments"], dict)
                            else {},
                        )
                        # Include thought_signature if it was captured from the model response
                        thought_sig = tc.get("thought_signature")
                        if thought_sig:
                            parts.append(
                                types.Part(
                                    function_call=func_call,
                                    thought_signature=thought_sig,
                                )
                            )
                        else:
                            parts.append(types.Part(function_call=func_call))
                contents.append(types.Content(role="model", parts=parts))
            elif msg.role == "tool":
                contents.append(
                    types.Content(
                        role="tool",
                        parts=[
                            types.Part.from_function_response(
                                name=msg.name or "tool",
                                response={"result": msg.content},
                            )
                        ],
                    )
                )

        return contents, system_instruction

    def _convert_config_to_generate_config(
        self, config: ModelConfig, system_instruction: str | None = None
    ) -> types.GenerateContentConfig:
        """Convert ModelConfig to Google GenerateContentConfig."""
        generate_config = types.GenerateContentConfig(
            temperature=config.temperature if config.temperature != 1.0 else None,
            max_output_tokens=config.max_tokens,
            top_p=config.top_p if config.top_p != 1.0 else None,
            top_k=config.top_k,
            stop_sequences=config.stop_sequences,
            system_instruction=system_instruction,
        )

        # Handle tools - convert from dict format to Google's FunctionDeclaration format
        if config.tools:
            google_tools = self._convert_tools_to_google_format(config.tools)
            if google_tools:
                generate_config.tools = google_tools

        # Handle response format
        if config.response_format:
            resp_format_type = config.response_format.get("type")
            if resp_format_type == "json_object":
                generate_config.response_mime_type = "application/json"

        self._apply_thinking_config(generate_config, config)

        return generate_config

    def _apply_thinking_config(
        self, generate_config: types.GenerateContentConfig, config: ModelConfig
    ) -> None:
        """Set thinking parameters on a GenerateContentConfig in place.

        Reasoning models get ``thinking_level`` (mapped from Kader's effort
        vocabulary onto Google's enum) with ``include_thoughts`` so the
        thinking trace can be surfaced as ``reasoning_content``. Legacy models
        keep the numeric ``thinking_budget`` path.

        Args:
            generate_config: Config being built (mutated in place)
            config: The merged request configuration
        """
        spec = get_spec("google", self._model)

        if spec is None or not spec.reasoning:
            if config.thinking_budget is not None:
                generate_config.thinking_config = types.ThinkingConfig(
                    thinking_budget=config.thinking_budget
                )
            return

        # Levels the installed SDK can express (see SDK_THINKING_LEVELS)
        supported = tuple(
            level for level in spec.effort_levels if level in SDK_THINKING_LEVELS
        )
        default = (
            spec.default_effort if spec.default_effort in SDK_THINKING_LEVELS else None
        )
        effort = resolve_effort(
            config.reasoning_effort,
            supported=supported or None,
            default=default,
            context=f"google:{self._model}",
        )

        thinking_kwargs: dict = {"include_thoughts": True}
        if effort in SDK_THINKING_LEVELS:
            thinking_kwargs["thinking_level"] = effort.upper()
        if config.thinking_budget is not None:
            logger.warning(
                f"thinking_budget is not supported by {self._model}; ignoring it"
            )

        generate_config.thinking_config = types.ThinkingConfig(**thinking_kwargs)

    def _convert_tools_to_google_format(
        self, tools: list[dict]
    ) -> list[types.Tool] | None:
        """
        Convert tool definitions from dict format to Google's Tool format.

        Args:
            tools: List of tool definitions (from to_google_format or to_openai_format)

        Returns:
            List of Google Tool objects, or None if no valid tools
        """
        if not tools:
            return None

        function_declarations: list[types.FunctionDeclaration] = []

        for tool in tools:
            # Handle OpenAI format (type: "function", function: {...})
            if tool.get("type") == "function" and "function" in tool:
                func_def = tool["function"]
                name = func_def.get("name", "")
                description = func_def.get("description", "")
                parameters = func_def.get("parameters", {})
            # Handle Google format (directly has name, description, parameters)
            elif "name" in tool:
                name = tool.get("name", "")
                description = tool.get("description", "")
                parameters = tool.get("parameters", {})
            else:
                continue

            if not name:
                continue

            # Create FunctionDeclaration
            try:
                func_decl = types.FunctionDeclaration(
                    name=name,
                    description=description,
                    parameters=parameters if parameters else None,
                )
                function_declarations.append(func_decl)
            except Exception:
                # Skip invalid function declarations
                continue

        if not function_declarations:
            return None

        # Wrap all function declarations in a single Tool
        return [types.Tool(function_declarations=function_declarations)]

    @staticmethod
    def _usage_from_metadata(usage_metadata) -> Usage:
        """Build a Usage from Google's usage metadata.

        Thinking tokens are reported separately in ``thoughts_token_count``
        and are billed as output, so they are folded into the completion
        total when Google's own totals show they were not already counted.
        """

        def _int(value) -> int:
            try:
                return int(value)
            except (TypeError, ValueError):
                return 0

        prompt = _int(getattr(usage_metadata, "prompt_token_count", 0))
        candidates = _int(getattr(usage_metadata, "candidates_token_count", 0))
        thoughts = _int(getattr(usage_metadata, "thoughts_token_count", 0))
        total = _int(getattr(usage_metadata, "total_token_count", 0))

        completion = candidates
        if thoughts and total and prompt + candidates + thoughts == total:
            completion = candidates + thoughts

        return Usage(
            prompt_tokens=prompt,
            completion_tokens=completion,
            cached_tokens=_int(
                getattr(usage_metadata, "cached_content_token_count", 0)
            ),
            reasoning_tokens=thoughts,
        )

    def _parse_response(self, response, model: str) -> LLMResponse:
        """Parse Google GenAI response to LLMResponse."""
        # Extract content
        content = ""
        tool_calls = None
        thought_parts: list[str] = []

        if response.candidates and len(response.candidates) > 0:
            candidate = response.candidates[0]
            if candidate.content and candidate.content.parts:
                text_parts = []
                function_calls = []

                for part in candidate.content.parts:
                    if hasattr(part, "text") and part.text:
                        if getattr(part, "thought", None) is True:
                            thought_parts.append(part.text)
                        else:
                            text_parts.append(part.text)
                    if hasattr(part, "function_call") and part.function_call:
                        fc = part.function_call
                        function_call_data = {
                            "id": f"call_{len(function_calls)}",
                            "type": "function",
                            "function": {
                                "name": fc.name,
                                "arguments": dict(fc.args) if fc.args else {},
                            },
                        }
                        # Capture thought_signature if present (required for resending)
                        if (
                            hasattr(part, "thought_signature")
                            and part.thought_signature
                        ):
                            function_call_data["thought_signature"] = (
                                part.thought_signature
                            )
                        function_calls.append(function_call_data)

                content = "".join(text_parts)
                if function_calls:
                    tool_calls = function_calls

        # Extract usage
        usage = Usage()
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            usage = self._usage_from_metadata(response.usage_metadata)

        # Determine finish reason
        finish_reason = "stop"
        if response.candidates and len(response.candidates) > 0:
            candidate = response.candidates[0]
            if hasattr(candidate, "finish_reason") and candidate.finish_reason:
                reason = str(candidate.finish_reason).lower()
                if "stop" in reason:
                    finish_reason = "stop"
                elif "length" in reason or "max_tokens" in reason:
                    finish_reason = "length"
                elif "tool" in reason or "function" in reason:
                    finish_reason = "tool_calls"
                elif "safety" in reason or "filter" in reason:
                    finish_reason = "content_filter"

        # Calculate cost
        cost = self.estimate_cost(usage)

        return LLMResponse(
            content=content,
            model=model,
            usage=usage,
            finish_reason=finish_reason,
            cost=cost,
            tool_calls=tool_calls,
            raw_response=response,
            reasoning_content="".join(thought_parts) or None,
        )

    def _parse_stream_chunk(
        self,
        chunk,
        accumulated_content: str,
        model: str,
        accumulated_reasoning: str = "",
    ) -> StreamChunk:
        """Parse streaming chunk to StreamChunk."""
        delta = ""
        tool_calls = None
        reasoning_delta = ""

        if chunk.candidates and len(chunk.candidates) > 0:
            candidate = chunk.candidates[0]
            if candidate.content and candidate.content.parts:
                for part in candidate.content.parts:
                    if hasattr(part, "text") and part.text:
                        if getattr(part, "thought", None) is True:
                            reasoning_delta = part.text
                        else:
                            delta = part.text
                    if hasattr(part, "function_call") and part.function_call:
                        fc = part.function_call
                        tool_call_data = {
                            "id": "call_0",
                            "type": "function",
                            "function": {
                                "name": fc.name,
                                "arguments": dict(fc.args) if fc.args else {},
                            },
                        }
                        # Capture thought_signature if present (required for resending)
                        if (
                            hasattr(part, "thought_signature")
                            and part.thought_signature
                        ):
                            tool_call_data["thought_signature"] = part.thought_signature
                        tool_calls = [tool_call_data]

        # Extract usage from final chunk
        usage = None
        if hasattr(chunk, "usage_metadata") and chunk.usage_metadata:
            usage = self._usage_from_metadata(chunk.usage_metadata)

        # Determine finish reason
        finish_reason = None
        if chunk.candidates and len(chunk.candidates) > 0:
            candidate = chunk.candidates[0]
            if hasattr(candidate, "finish_reason") and candidate.finish_reason:
                reason = str(candidate.finish_reason).lower()
                if "stop" in reason:
                    finish_reason = "stop"
                elif "length" in reason:
                    finish_reason = "length"

        return StreamChunk(
            content=accumulated_content + delta,
            delta=delta,
            finish_reason=finish_reason,
            usage=usage,
            tool_calls=tool_calls,
            reasoning_content=(
                accumulated_reasoning + reasoning_delta
                if (accumulated_reasoning or reasoning_delta)
                else None
            ),
        )

    # -------------------------------------------------------------------------
    # Synchronous Methods
    # -------------------------------------------------------------------------

    @GEMINI_RETRY_CONFIG
    def invoke(
        self,
        messages: list[Message],
        config: ModelConfig | None = None,
    ) -> LLMResponse:
        """
        Synchronously invoke the Google Gemini model.

        Args:
            messages: List of messages in the conversation
            config: Optional configuration overrides

        Returns:
            LLMResponse with the model's response
        """
        merged_config = self._merge_config(config)
        contents, system_instruction = self._convert_messages(messages)
        generate_config = self._convert_config_to_generate_config(
            merged_config, system_instruction
        )

        response = self._client.models.generate_content(
            model=self._model,
            contents=contents,
            config=generate_config,
        )

        llm_response = self._parse_response(response, self._model)
        self._update_tracking(llm_response)
        return llm_response

    def stream(
        self,
        messages: list[Message],
        config: ModelConfig | None = None,
    ) -> Iterator[StreamChunk]:
        """
        Synchronously stream the Google Gemini model response.

        Args:
            messages: List of messages in the conversation
            config: Optional configuration overrides

        Yields:
            StreamChunk objects as they arrive
        """
        merged_config = self._merge_config(config)
        contents, system_instruction = self._convert_messages(messages)
        generate_config = self._convert_config_to_generate_config(
            merged_config, system_instruction
        )

        @GEMINI_RETRY_CONFIG
        def _generate_with_retry():
            return self._client.models.generate_content_stream(
                model=self._model,
                contents=contents,
                config=generate_config,
            )

        response_stream = _generate_with_retry()

        accumulated_content = ""
        accumulated_reasoning = ""
        for chunk in response_stream:
            stream_chunk = self._parse_stream_chunk(
                chunk, accumulated_content, self._model, accumulated_reasoning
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
                    cost=self.estimate_cost(stream_chunk.usage),
                    reasoning_content=accumulated_reasoning or None,
                )
                self._update_tracking(final_response)

    # -------------------------------------------------------------------------
    # Asynchronous Methods
    # -------------------------------------------------------------------------

    @GEMINI_RETRY_CONFIG_ASYNC
    async def ainvoke(
        self,
        messages: list[Message],
        config: ModelConfig | None = None,
    ) -> LLMResponse:
        """
        Asynchronously invoke the Google Gemini model.

        Args:
            messages: List of messages in the conversation
            config: Optional configuration overrides

        Returns:
            LLMResponse with the model's response
        """
        merged_config = self._merge_config(config)
        contents, system_instruction = self._convert_messages(messages)
        generate_config = self._convert_config_to_generate_config(
            merged_config, system_instruction
        )

        response = await self._client.aio.models.generate_content(
            model=self._model,
            contents=contents,
            config=generate_config,
        )

        llm_response = self._parse_response(response, self._model)
        self._update_tracking(llm_response)
        return llm_response

    async def astream(
        self,
        messages: list[Message],
        config: ModelConfig | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """
        Asynchronously stream the Google Gemini model response.

        Args:
            messages: List of messages in the conversation
            config: Optional configuration overrides

        Yields:
            StreamChunk objects as they arrive
        """
        merged_config = self._merge_config(config)
        contents, system_instruction = self._convert_messages(messages)
        generate_config = self._convert_config_to_generate_config(
            merged_config, system_instruction
        )

        @GEMINI_RETRY_CONFIG_ASYNC
        async def _generate_with_retry():
            return await self._client.aio.models.generate_content_stream(
                model=self._model,
                contents=contents,
                config=generate_config,
            )

        response_stream = await _generate_with_retry()

        accumulated_content = ""
        accumulated_reasoning = ""
        async for chunk in response_stream:
            stream_chunk = self._parse_stream_chunk(
                chunk, accumulated_content, self._model, accumulated_reasoning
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
                    cost=self.estimate_cost(stream_chunk.usage),
                    reasoning_content=accumulated_reasoning or None,
                )
                self._update_tracking(final_response)

    # -------------------------------------------------------------------------
    # Token & Cost Methods
    # -------------------------------------------------------------------------

    @GEMINI_RETRY_CONFIG
    def count_tokens(
        self,
        text: str | list[Message],
    ) -> int:
        """
        Count the number of tokens in the given text or messages.

        Args:
            text: A string or list of messages to count tokens for

        Returns:
            Number of tokens
        """
        try:
            if isinstance(text, str):
                response = self._client.models.count_tokens(
                    model=self._model,
                    contents=text,
                )
            else:
                contents, _ = self._convert_messages(text)
                response = self._client.models.count_tokens(
                    model=self._model,
                    contents=contents,
                )
            return getattr(response, "total_tokens", 0) or 0
        except Exception:
            # Fallback to character-based estimation
            if isinstance(text, str):
                return len(text) // 4
            else:
                total_chars = sum(len(msg.content) for msg in text)
                return total_chars // 4

    def estimate_cost(
        self,
        usage: Usage,
    ) -> CostInfo:
        """
        Estimate the cost for the given token usage.

        Args:
            usage: Token usage information

        Returns:
            CostInfo with cost breakdown
        """
        # Try to find exact pricing, then fall back to prefix matching
        pricing = find_pricing(GEMINI_PRICING, self._model)

        if not pricing:
            # Default to gemini-2.5-flash pricing if unknown model
            pricing = GEMINI_PRICING.get(
                "gemini-2.5-flash",
                ModelPricing(
                    input_cost_per_million=0.15,
                    output_cost_per_million=0.60,
                ),
            )

        return pricing.calculate_cost(usage)

    # -------------------------------------------------------------------------
    # Utility Methods
    # -------------------------------------------------------------------------

    def get_model_info(self) -> ModelInfo | None:
        """Get information about the current model."""
        spec = get_spec("google", self._model)
        try:
            model_info = self._client.models.get(model=self._model)

            capabilities: dict = {
                "display_name": getattr(model_info, "display_name", None),
                "description": getattr(model_info, "description", None),
            }
            if spec:
                capabilities.update(
                    {
                        "source": spec.source,
                        "verified": spec.verified,
                        "notes": spec.notes,
                    }
                )

            return ModelInfo(
                name=self._model,
                provider="google",
                context_window=getattr(model_info, "input_token_limit", 0) or 128000,
                max_output_tokens=getattr(model_info, "output_token_limit", None),
                pricing=find_pricing(GEMINI_PRICING, self._model),
                supports_tools=True,
                supports_streaming=True,
                supports_json_mode=True,
                supports_vision=True,
                supports_reasoning=spec.reasoning if spec else False,
                reasoning_effort_levels=(
                    list(spec.effort_levels) if spec and spec.effort_levels else None
                ),
                default_reasoning_effort=spec.default_effort if spec else None,
                thinking_always_on=spec.thinking_always_on if spec else False,
                agentic=spec.agentic if spec else False,
                capabilities=capabilities,
            )
        except Exception:
            return None

    @classmethod
    def get_supported_models(cls, api_key: str | None = None) -> list[str]:
        """
        Get list of models available from Google.

        Args:
            api_key: Optional API key

        Returns:
            List of available model names that support generation
        """
        try:
            client = genai.Client(api_key=api_key) if api_key else genai.Client()
            models = []

            for model in client.models.list():
                model_name = getattr(model, "name", "")
                # Filter to only include gemini models that support generateContent
                if model_name and "gemini" in model_name.lower():
                    supported_methods = getattr(
                        model, "supported_generation_methods", []
                    )
                    if supported_methods is None:
                        supported_methods = []
                    # Include models that support content generation
                    if (
                        any("generateContent" in method for method in supported_methods)
                        or not supported_methods
                    ):
                        # Extract just the model ID from full path
                        # e.g., "models/gemini-2.5-flash" -> "gemini-2.5-flash"
                        if "/" in model_name:
                            model_name = model_name.split("/")[-1]
                        models.append(model_name)

            return models
        except Exception:
            return []

    def list_models(self) -> list[str]:
        """List all available Gemini models."""
        return self.get_supported_models(self._api_key)

"""The LLMProvider interface: the only thing the rest of the app knows about LLMs."""

from collections.abc import Sequence
from typing import Protocol

import httpx
from pydantic import JsonValue

from app.llm.types import (
    LLMResponse,
    Message,
    TextResponse,
    ToolCall,
    ToolCallsResponse,
    ToolDefinition,
    Usage,
)

ERROR_BODY_MAX_CHARS = 500


class LLMError(Exception):
    """A provider call failed: network error, HTTP error status or unusable response."""


class LLMProvider(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def model(self) -> str: ...

    async def chat(
        self, messages: Sequence[Message], tools: Sequence[ToolDefinition] = ()
    ) -> LLMResponse:
        """Send the conversation and the available tools; get text or tool calls back.

        Each response carries the token usage and the latency of the call.
        Raises LLMError on failure.
        """
        ...

    async def aclose(self) -> None:
        """Release network resources."""
        ...


def make_response(
    *,
    provider: str,
    model: str,
    text: str,
    tool_calls: list[ToolCall],
    usage: Usage,
    latency_ms: float,
    finish_reason: str | None = None,
) -> LLMResponse:
    """Build the right response type from what a provider returned."""
    if tool_calls:
        return ToolCallsResponse(
            provider=provider,
            model=model,
            usage=usage,
            latency_ms=latency_ms,
            tool_calls=tool_calls,
            text=text or None,
        )
    if not text:
        raise LLMError(
            f"{provider} returned neither text nor tool calls (finish reason: {finish_reason})"
        )
    return TextResponse(
        provider=provider, model=model, usage=usage, latency_ms=latency_ms, text=text
    )


async def post_json(
    client: httpx.AsyncClient,
    url: str,
    payload: JsonValue,
    *,
    provider: str,
    headers: dict[str, str] | None = None,
) -> JsonValue:
    """POST a JSON payload and return the decoded JSON body, mapping failures to LLMError."""
    try:
        response = await client.post(url, json=payload, headers=headers)
    except httpx.HTTPError as exc:
        raise LLMError(f"{provider} request failed: {exc!r}") from exc

    if response.is_error:
        body = response.text[:ERROR_BODY_MAX_CHARS]
        raise LLMError(f"{provider} returned HTTP {response.status_code}: {body}")

    try:
        data: JsonValue = response.json()
    except ValueError as exc:
        raise LLMError(f"{provider} returned a non-JSON body") from exc
    return data

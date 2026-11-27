"""Ollama provider, using `/api/chat` with its `tools` parameter (non-streaming)."""

import json
import time
from collections.abc import Sequence

import httpx
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from app.llm.base import LLMError, make_response, post_json
from app.llm.types import (
    AssistantMessage,
    JsonObject,
    LLMResponse,
    Message,
    SystemMessage,
    ToolCall,
    ToolDefinition,
    ToolMessage,
    Usage,
    UserMessage,
    new_tool_call_id,
)

# --- Native response shapes (only the fields we read) -----------------------------------


class _OllamaModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class _Function(_OllamaModel):
    name: str
    # Most models return an object; some return a JSON-encoded string.
    arguments: JsonObject | str = Field(default_factory=dict)


class _ToolCall(_OllamaModel):
    id: str | None = None
    function: _Function


class _ResponseMessage(_OllamaModel):
    content: str = ""
    tool_calls: list[_ToolCall] = Field(default_factory=list)


class _ChatResponse(_OllamaModel):
    message: _ResponseMessage
    prompt_eval_count: int = 0
    eval_count: int = 0
    done_reason: str | None = None


# --- Internal format -> Ollama ----------------------------------------------------------


def _to_ollama_message(message: Message) -> JsonObject:
    if isinstance(message, SystemMessage | UserMessage):
        return {"role": message.role, "content": message.content}
    if isinstance(message, ToolMessage):
        return {"role": "tool", "content": message.content, "tool_name": message.name}

    assert isinstance(message, AssistantMessage)
    native: JsonObject = {"role": "assistant", "content": message.content or ""}
    if message.tool_calls:
        native["tool_calls"] = [
            {"function": {"name": call.name, "arguments": call.arguments}}
            for call in message.tool_calls
        ]
    return native


def to_ollama_request(
    model: str, messages: Sequence[Message], tools: Sequence[ToolDefinition]
) -> JsonObject:
    request: JsonObject = {
        "model": model,
        "messages": [_to_ollama_message(m) for m in messages],
        "stream": False,
    }
    if tools:
        request["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in tools
        ]
    return request


def _parse_arguments(arguments: JsonObject | str, tool_name: str) -> JsonObject:
    if isinstance(arguments, dict):
        return arguments
    try:
        parsed: JsonValue = json.loads(arguments) if arguments.strip() else {}
    except ValueError as exc:
        raise LLMError(f"ollama returned invalid JSON arguments for {tool_name!r}") from exc
    if not isinstance(parsed, dict):
        raise LLMError(f"ollama returned non-object arguments for {tool_name!r}")
    return parsed


# --- Provider ---------------------------------------------------------------------------


class OllamaProvider:
    name = "ollama"

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        timeout_seconds: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model = model
        self._url = f"{base_url.rstrip('/')}/api/chat"
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_seconds)

    async def chat(
        self, messages: Sequence[Message], tools: Sequence[ToolDefinition] = ()
    ) -> LLMResponse:
        payload = to_ollama_request(self.model, messages, tools)

        started = time.perf_counter()
        raw = await post_json(self._client, self._url, payload, provider=self.name)
        latency_ms = (time.perf_counter() - started) * 1000

        try:
            parsed = _ChatResponse.model_validate(raw)
        except ValidationError as exc:
            raise LLMError(f"ollama returned an unexpected payload: {exc}") from exc

        tool_calls = [
            ToolCall(
                id=call.id or new_tool_call_id(),
                name=call.function.name,
                arguments=_parse_arguments(call.function.arguments, call.function.name),
            )
            for call in parsed.message.tool_calls
        ]
        usage = Usage(input_tokens=parsed.prompt_eval_count, output_tokens=parsed.eval_count)
        return make_response(
            provider=self.name,
            model=self.model,
            text=parsed.message.content.strip(),
            tool_calls=tool_calls,
            usage=usage,
            latency_ms=latency_ms,
            finish_reason=parsed.done_reason,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

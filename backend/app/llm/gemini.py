"""Gemini provider, using the REST `generateContent` endpoint with native function calling."""

import json
import time
from collections.abc import Sequence

import httpx
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError
from pydantic.alias_generators import to_camel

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

GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


# --- Native response shapes (only the fields we read) -----------------------------------


class _GeminiModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="ignore")


class _FunctionCall(_GeminiModel):
    name: str
    args: JsonObject = Field(default_factory=dict)
    id: str | None = None


class _Part(_GeminiModel):
    text: str | None = None
    thought: bool = False
    function_call: _FunctionCall | None = None
    thought_signature: str | None = None


class _Content(_GeminiModel):
    parts: list[_Part] = Field(default_factory=list)


class _Candidate(_GeminiModel):
    content: _Content | None = None
    finish_reason: str | None = None


class _UsageMetadata(_GeminiModel):
    prompt_token_count: int = 0
    candidates_token_count: int = 0
    thoughts_token_count: int = 0


class _PromptFeedback(_GeminiModel):
    block_reason: str | None = None


class _GenerateContentResponse(_GeminiModel):
    candidates: list[_Candidate] = Field(default_factory=list)
    usage_metadata: _UsageMetadata = Field(default_factory=_UsageMetadata)
    prompt_feedback: _PromptFeedback | None = None


# --- Internal format -> Gemini ----------------------------------------------------------


def _tool_result_object(content: str) -> JsonObject:
    """Gemini wants a JSON object as function response; wrap anything else."""
    try:
        parsed: JsonValue = json.loads(content)
    except ValueError:
        return {"result": content}
    return parsed if isinstance(parsed, dict) else {"result": parsed}


def _assistant_parts(message: AssistantMessage) -> list[JsonValue]:
    parts: list[JsonValue] = []
    if message.content:
        parts.append({"text": message.content})
    for call in message.tool_calls:
        part: JsonObject = {"functionCall": {"name": call.name, "args": call.arguments}}
        if call.signature is not None:
            part["thoughtSignature"] = call.signature
        parts.append(part)
    return parts or [{"text": ""}]


def to_gemini_request(messages: Sequence[Message], tools: Sequence[ToolDefinition]) -> JsonObject:
    system_texts: list[str] = []
    contents: list[JsonValue] = []
    # Parts of the "user" content currently collecting tool results, if any.
    tool_result_parts: list[JsonValue] | None = None

    for message in messages:
        if isinstance(message, ToolMessage):
            # All results of one tool-call turn must go in a single content, in order.
            if tool_result_parts is None:
                tool_result_parts = []
                contents.append({"role": "user", "parts": tool_result_parts})
            tool_result_parts.append(
                {
                    "functionResponse": {
                        "name": message.name,
                        "response": _tool_result_object(message.content),
                    }
                }
            )
            continue

        tool_result_parts = None
        if isinstance(message, SystemMessage):
            system_texts.append(message.content)
        elif isinstance(message, UserMessage):
            contents.append({"role": "user", "parts": [{"text": message.content}]})
        else:
            contents.append({"role": "model", "parts": _assistant_parts(message)})

    request: JsonObject = {"contents": contents}
    if system_texts:
        request["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_texts)}]}
    if tools:
        declarations: list[JsonValue] = [
            # parametersJsonSchema accepts plain JSON Schema (as produced by Pydantic),
            # unlike `parameters` which only accepts an OpenAPI subset.
            {"name": t.name, "description": t.description, "parametersJsonSchema": t.parameters}
            for t in tools
        ]
        request["tools"] = [{"functionDeclarations": declarations}]
    return request


# --- Provider ---------------------------------------------------------------------------


class GeminiProvider:
    name = "gemini"

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        timeout_seconds: float = 60.0,
        base_url: str = GEMINI_API_BASE_URL,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model = model
        self._api_key = api_key
        self._url = f"{base_url}/models/{model}:generateContent"
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_seconds)

    async def chat(
        self, messages: Sequence[Message], tools: Sequence[ToolDefinition] = ()
    ) -> LLMResponse:
        payload = to_gemini_request(messages, tools)

        started = time.perf_counter()
        # API key in a header rather than the URL, so it never shows up in logged URLs.
        raw = await post_json(
            self._client,
            self._url,
            payload,
            provider=self.name,
            headers={"x-goog-api-key": self._api_key},
        )
        latency_ms = (time.perf_counter() - started) * 1000

        try:
            parsed = _GenerateContentResponse.model_validate(raw)
        except ValidationError as exc:
            raise LLMError(f"gemini returned an unexpected payload: {exc}") from exc

        if not parsed.candidates:
            block_reason = parsed.prompt_feedback.block_reason if parsed.prompt_feedback else None
            raise LLMError(f"gemini returned no candidate (block reason: {block_reason})")

        candidate = parsed.candidates[0]
        parts = candidate.content.parts if candidate.content else []
        text = "".join(p.text for p in parts if p.text and not p.thought)
        tool_calls = [
            ToolCall(
                id=p.function_call.id or new_tool_call_id(),
                name=p.function_call.name,
                arguments=p.function_call.args,
                signature=p.thought_signature,
            )
            for p in parts
            if p.function_call is not None
        ]

        meta = parsed.usage_metadata
        usage = Usage(
            input_tokens=meta.prompt_token_count,
            # Thinking tokens are billed as output tokens.
            output_tokens=meta.candidates_token_count + meta.thoughts_token_count,
        )
        return make_response(
            provider=self.name,
            model=self.model,
            text=text,
            tool_calls=tool_calls,
            usage=usage,
            latency_ms=latency_ms,
            finish_reason=candidate.finish_reason,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

"""GeminiProvider against a mocked HTTP API (respx): no real network call."""

import json
from collections.abc import AsyncIterator

import httpx
import pytest
import respx

from app.llm import (
    AssistantMessage,
    LLMError,
    Message,
    SystemMessage,
    TextResponse,
    ToolCall,
    ToolCallsResponse,
    ToolDefinition,
    ToolMessage,
    UserMessage,
)
from app.llm.gemini import GEMINI_API_BASE_URL, GeminiProvider

MODEL = "gemini-test"
URL = f"{GEMINI_API_BASE_URL}/models/{MODEL}:generateContent"

WEATHER_TOOL = ToolDefinition(
    name="get_weather",
    description="Weather forecast for a city.",
    parameters={"type": "object", "properties": {"city": {"type": "string"}}},
)


@pytest.fixture
async def provider() -> AsyncIterator[GeminiProvider]:
    gemini = GeminiProvider(api_key="test-key", model=MODEL)
    yield gemini
    await gemini.aclose()


def _gemini_reply(parts: list[dict[str, object]], finish_reason: str = "STOP") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "candidates": [
                {"content": {"role": "model", "parts": parts}, "finishReason": finish_reason}
            ],
            "usageMetadata": {
                "promptTokenCount": 42,
                "candidatesTokenCount": 7,
                "thoughtsTokenCount": 3,
                "totalTokenCount": 52,
            },
        },
    )


@respx.mock
async def test_builds_native_request(provider: GeminiProvider) -> None:
    route = respx.post(URL).mock(return_value=_gemini_reply([{"text": "Voilà."}]))
    messages: list[Message] = [
        SystemMessage(content="Tu es un agent de voyage."),
        UserMessage(content="Météo à Paris et Lyon ?"),
        AssistantMessage(
            tool_calls=[
                ToolCall(id="a", name="get_weather", arguments={"city": "Paris"}, signature="sig"),
                ToolCall(id="b", name="get_weather", arguments={"city": "Lyon"}),
            ]
        ),
        ToolMessage(tool_call_id="a", name="get_weather", content='{"temp_c": 21}'),
        ToolMessage(tool_call_id="b", name="get_weather", content="pas de données"),
    ]

    await provider.chat(messages, [WEATHER_TOOL])

    request = route.calls.last.request
    assert request.headers["x-goog-api-key"] == "test-key"
    assert "test-key" not in str(request.url)
    body = json.loads(request.content)
    assert body["systemInstruction"] == {"parts": [{"text": "Tu es un agent de voyage."}]}
    assert body["contents"] == [
        {"role": "user", "parts": [{"text": "Météo à Paris et Lyon ?"}]},
        {
            "role": "model",
            "parts": [
                {
                    "functionCall": {"name": "get_weather", "args": {"city": "Paris"}},
                    "thoughtSignature": "sig",
                },
                {"functionCall": {"name": "get_weather", "args": {"city": "Lyon"}}},
            ],
        },
        # Both tool results grouped in a single turn; non-object results are wrapped.
        {
            "role": "user",
            "parts": [
                {"functionResponse": {"name": "get_weather", "response": {"temp_c": 21}}},
                {
                    "functionResponse": {
                        "name": "get_weather",
                        "response": {"result": "pas de données"},
                    }
                },
            ],
        },
    ]
    assert body["tools"] == [
        {
            "functionDeclarations": [
                {
                    "name": "get_weather",
                    "description": "Weather forecast for a city.",
                    "parametersJsonSchema": WEATHER_TOOL.parameters,
                }
            ]
        }
    ]


@respx.mock
async def test_parses_text_reply_with_usage_and_latency(provider: GeminiProvider) -> None:
    respx.post(URL).mock(
        return_value=_gemini_reply(
            [{"text": "réflexion interne", "thought": True}, {"text": "Il fera beau."}]
        )
    )

    response = await provider.chat([UserMessage(content="Météo ?")])

    assert isinstance(response, TextResponse)
    assert response.text == "Il fera beau."
    assert response.provider == "gemini"
    assert response.model == MODEL
    assert response.usage.input_tokens == 42
    assert response.usage.output_tokens == 10  # candidates + thoughts
    assert response.latency_ms >= 0


@respx.mock
async def test_parses_function_calls(provider: GeminiProvider) -> None:
    respx.post(URL).mock(
        return_value=_gemini_reply(
            [
                {"text": "Je regarde."},
                {
                    "functionCall": {"name": "get_weather", "args": {"city": "Paris"}},
                    "thoughtSignature": "opaque",
                },
                {"functionCall": {"id": "gem-1", "name": "get_weather", "args": {"city": "Nice"}}},
            ]
        )
    )

    response = await provider.chat([UserMessage(content="Météo ?")], [WEATHER_TOOL])

    assert isinstance(response, ToolCallsResponse)
    assert response.text == "Je regarde."
    first, second = response.tool_calls
    assert (first.name, first.arguments, first.signature) == (
        "get_weather",
        {"city": "Paris"},
        "opaque",
    )
    assert first.id.startswith("call_")
    assert second.id == "gem-1"


@respx.mock
async def test_http_error_becomes_llm_error(provider: GeminiProvider) -> None:
    respx.post(URL).mock(return_value=httpx.Response(429, json={"error": "quota"}))

    with pytest.raises(LLMError, match="HTTP 429"):
        await provider.chat([UserMessage(content="hi")])


@respx.mock
async def test_network_error_becomes_llm_error(provider: GeminiProvider) -> None:
    respx.post(URL).mock(side_effect=httpx.ConnectTimeout("timeout"))

    with pytest.raises(LLMError, match="request failed"):
        await provider.chat([UserMessage(content="hi")])


@respx.mock
async def test_blocked_prompt_becomes_llm_error(provider: GeminiProvider) -> None:
    respx.post(URL).mock(
        return_value=httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})
    )

    with pytest.raises(LLMError, match="SAFETY"):
        await provider.chat([UserMessage(content="hi")])


@respx.mock
async def test_empty_candidate_becomes_llm_error(provider: GeminiProvider) -> None:
    respx.post(URL).mock(return_value=_gemini_reply([], finish_reason="MAX_TOKENS"))

    with pytest.raises(LLMError, match="MAX_TOKENS"):
        await provider.chat([UserMessage(content="hi")])

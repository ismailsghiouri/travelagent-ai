"""OllamaProvider against a mocked HTTP API (respx): no real network call."""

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
from app.llm.ollama import OllamaProvider

BASE_URL = "http://ollama.test:11434"
URL = f"{BASE_URL}/api/chat"
MODEL = "llama-test"

WEATHER_TOOL = ToolDefinition(
    name="get_weather",
    description="Weather forecast for a city.",
    parameters={"type": "object", "properties": {"city": {"type": "string"}}},
)


@pytest.fixture
async def provider() -> AsyncIterator[OllamaProvider]:
    ollama = OllamaProvider(base_url=f"{BASE_URL}/", model=MODEL)
    yield ollama
    await ollama.aclose()


def _ollama_reply(message: dict[str, object]) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": MODEL,
            "message": {"role": "assistant", **message},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 30,
            "eval_count": 5,
        },
    )


@respx.mock
async def test_builds_native_request(provider: OllamaProvider) -> None:
    route = respx.post(URL).mock(return_value=_ollama_reply({"content": "Voilà."}))
    messages: list[Message] = [
        SystemMessage(content="Tu es un agent de voyage."),
        UserMessage(content="Météo à Paris ?"),
        AssistantMessage(
            tool_calls=[ToolCall(id="a", name="get_weather", arguments={"city": "Paris"})]
        ),
        ToolMessage(tool_call_id="a", name="get_weather", content='{"temp_c": 21}'),
    ]

    await provider.chat(messages, [WEATHER_TOOL])

    body = json.loads(route.calls.last.request.content)
    assert body["model"] == MODEL
    assert body["stream"] is False
    assert body["messages"] == [
        {"role": "system", "content": "Tu es un agent de voyage."},
        {"role": "user", "content": "Météo à Paris ?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}],
        },
        {"role": "tool", "content": '{"temp_c": 21}', "tool_name": "get_weather"},
    ]
    assert body["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather forecast for a city.",
                "parameters": WEATHER_TOOL.parameters,
            },
        }
    ]


@respx.mock
async def test_parses_text_reply_with_usage_and_latency(provider: OllamaProvider) -> None:
    respx.post(URL).mock(return_value=_ollama_reply({"content": "  Il fera beau.\n"}))

    response = await provider.chat([UserMessage(content="Météo ?")])

    assert isinstance(response, TextResponse)
    assert response.text == "Il fera beau."
    assert response.provider == "ollama"
    assert response.usage.input_tokens == 30
    assert response.usage.output_tokens == 5
    assert response.latency_ms >= 0


@respx.mock
async def test_parses_tool_calls_with_object_or_string_arguments(
    provider: OllamaProvider,
) -> None:
    respx.post(URL).mock(
        return_value=_ollama_reply(
            {
                "content": "",
                "tool_calls": [
                    {"function": {"name": "get_weather", "arguments": {"city": "Paris"}}},
                    {"function": {"name": "get_weather", "arguments": '{"city": "Lyon"}'}},
                ],
            }
        )
    )

    response = await provider.chat([UserMessage(content="Météo ?")], [WEATHER_TOOL])

    assert isinstance(response, ToolCallsResponse)
    assert response.text is None
    assert [c.arguments for c in response.tool_calls] == [{"city": "Paris"}, {"city": "Lyon"}]
    assert len({c.id for c in response.tool_calls}) == 2


@respx.mock
async def test_invalid_json_arguments_become_llm_error(provider: OllamaProvider) -> None:
    respx.post(URL).mock(
        return_value=_ollama_reply(
            {"content": "", "tool_calls": [{"function": {"name": "x", "arguments": "{oops"}}]}
        )
    )

    with pytest.raises(LLMError, match="invalid JSON arguments"):
        await provider.chat([UserMessage(content="hi")])


@respx.mock
async def test_http_error_becomes_llm_error(provider: OllamaProvider) -> None:
    respx.post(URL).mock(return_value=httpx.Response(404, json={"error": "model not found"}))

    with pytest.raises(LLMError, match="HTTP 404"):
        await provider.chat([UserMessage(content="hi")])


@respx.mock
async def test_unexpected_payload_becomes_llm_error(provider: OllamaProvider) -> None:
    respx.post(URL).mock(return_value=httpx.Response(200, json={"unexpected": True}))

    with pytest.raises(LLMError, match="unexpected payload"):
        await provider.chat([UserMessage(content="hi")])

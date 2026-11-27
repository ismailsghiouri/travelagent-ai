import pytest

from app.llm import (
    LLMError,
    LLMProvider,
    Message,
    SystemMessage,
    TextResponse,
    ToolCall,
    ToolCallsResponse,
    ToolDefinition,
    ToolMessage,
    UserMessage,
)
from app.llm.fake import FakeProvider

WEATHER_TOOL = ToolDefinition(
    name="get_weather",
    description="Weather forecast for a city.",
    parameters={"type": "object", "properties": {"city": {"type": "string"}}},
)


def test_fake_provider_satisfies_the_interface() -> None:
    provider: LLMProvider = FakeProvider([])

    assert provider.name == "fake"


async def test_replays_tool_calls_then_text_and_records_inputs() -> None:
    call = ToolCall(id="call_1", name="get_weather", arguments={"city": "Paris"})
    provider = FakeProvider([[call], "Il fera beau à Paris."])
    history: list[Message] = [
        SystemMessage(content="Tu es un agent."),
        UserMessage(content="Météo à Paris ?"),
    ]

    first = await provider.chat(history, [WEATHER_TOOL])

    assert isinstance(first, ToolCallsResponse)
    assert first.tool_calls == [call]
    assert first.text is None

    history += [
        first.to_message(),
        ToolMessage(tool_call_id="call_1", name="get_weather", content='{"temp_c": 21}'),
    ]
    second = await provider.chat(history, [WEATHER_TOOL])

    assert isinstance(second, TextResponse)
    assert second.text == "Il fera beau à Paris."
    assert provider.remaining == 0
    assert len(provider.calls) == 2
    assert provider.calls[0].tools == [WEATHER_TOOL]
    assert provider.calls[1].messages[-1].role == "tool"


async def test_reports_usage_and_latency() -> None:
    provider = FakeProvider(["deux mots"])

    response = await provider.chat([UserMessage(content="un deux trois")])

    assert response.provider == "fake"
    assert response.model == "fake-model"
    assert response.usage.input_tokens == 3
    assert response.usage.output_tokens == 2
    assert response.usage.total_tokens == 5
    assert response.latency_ms >= 0


async def test_raises_scripted_error() -> None:
    provider = FakeProvider([LLMError("boom")])

    with pytest.raises(LLMError, match="boom"):
        await provider.chat([UserMessage(content="hi")])


async def test_raises_when_script_is_exhausted() -> None:
    provider = FakeProvider(["only one"])
    await provider.chat([UserMessage(content="hi")])

    with pytest.raises(LLMError, match="exhausted"):
        await provider.chat([UserMessage(content="again")])


async def test_empty_text_reply_is_an_error() -> None:
    provider = FakeProvider([""])

    with pytest.raises(LLMError, match="neither text nor tool calls"):
        await provider.chat([UserMessage(content="hi")])


async def test_aclose_marks_provider_closed() -> None:
    provider = FakeProvider([])

    await provider.aclose()

    assert provider.closed

import pytest
from pydantic import TypeAdapter, ValidationError

from app.llm import (
    AssistantMessage,
    LLMResponse,
    Message,
    TextResponse,
    ToolCall,
    ToolCallsResponse,
    ToolMessage,
    Usage,
)


def test_messages_are_parsed_by_role() -> None:
    adapter: TypeAdapter[Message] = TypeAdapter(Message)

    message = adapter.validate_python(
        {"role": "tool", "tool_call_id": "call_1", "name": "get_weather", "content": "{}"}
    )

    assert isinstance(message, ToolMessage)


def test_responses_are_parsed_by_kind() -> None:
    adapter: TypeAdapter[LLMResponse] = TypeAdapter(LLMResponse)
    payload = {
        "kind": "tool_calls",
        "provider": "fake",
        "model": "m",
        "usage": {"input_tokens": 1, "output_tokens": 2},
        "latency_ms": 3.0,
        "tool_calls": [{"id": "call_1", "name": "get_weather", "arguments": {"city": "Paris"}}],
    }

    response = adapter.validate_python(payload)

    assert isinstance(response, ToolCallsResponse)
    assert response.tool_calls[0].arguments == {"city": "Paris"}


def test_tool_calls_response_requires_at_least_one_call() -> None:
    with pytest.raises(ValidationError):
        ToolCallsResponse(provider="fake", model="m", usage=Usage(), latency_ms=0, tool_calls=[])


def test_tool_call_gets_an_id_when_none_is_given() -> None:
    first = ToolCall(name="get_weather")
    second = ToolCall(name="get_weather")

    assert first.id.startswith("call_")
    assert first.id != second.id


def test_responses_convert_to_assistant_messages() -> None:
    call = ToolCall(id="call_1", name="get_weather", arguments={"city": "Paris"})
    tool_response = ToolCallsResponse(
        provider="fake",
        model="m",
        usage=Usage(),
        latency_ms=0,
        tool_calls=[call],
        text="Je vérifie.",
    )
    text_response = TextResponse(provider="fake", model="m", usage=Usage(), latency_ms=0, text="Ok")

    assert tool_response.to_message() == AssistantMessage(content="Je vérifie.", tool_calls=[call])
    assert text_response.to_message() == AssistantMessage(content="Ok")


def test_usage_can_be_summed() -> None:
    total = Usage(input_tokens=10, output_tokens=2) + Usage(input_tokens=5, output_tokens=1)

    assert total == Usage(input_tokens=15, output_tokens=3)
    assert total.total_tokens == 18

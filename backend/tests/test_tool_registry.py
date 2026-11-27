"""ToolRegistry: schema generation, argument validation and error handling, with toy tools."""

import asyncio
import json

import httpx
import pytest
from pydantic import BaseModel, Field, JsonValue

from app.llm import ToolCall
from app.tools import Tool, ToolError, ToolRegistry


class EchoArgs(BaseModel):
    text: str = Field(description="Text to repeat.")
    times: int = Field(default=1, ge=1, le=5)


class EchoTool(Tool[EchoArgs]):
    name = "echo"
    description = "Repeat a text."
    args_model = EchoArgs

    async def run(self, args: EchoArgs) -> dict[str, JsonValue]:
        return {"echo": " ".join([args.text] * args.times)}


class NoArgs(BaseModel):
    pass


class FailingTool(Tool[NoArgs]):
    """Raises whatever exception it was built with."""

    name = "failing"
    description = "Always fails."
    args_model = NoArgs

    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    async def run(self, args: NoArgs) -> str:
        raise self.exc


class SlowTool(Tool[NoArgs]):
    name = "slow"
    description = "Takes too long."
    args_model = NoArgs
    timeout_seconds = 0.01

    async def run(self, args: NoArgs) -> str:
        await asyncio.sleep(1)
        return "too late"


class BigTool(Tool[NoArgs]):
    name = "big"
    description = "Returns a huge text."
    args_model = NoArgs

    async def run(self, args: NoArgs) -> str:
        return "x" * 10_000


def _error(content: str) -> str:
    message = json.loads(content)["error"]
    assert isinstance(message, str)
    return message


def test_definitions_expose_the_pydantic_json_schema() -> None:
    registry = ToolRegistry([EchoTool()])

    [definition] = registry.definitions()

    assert definition.name == "echo"
    assert definition.description == "Repeat a text."
    assert definition.parameters["type"] == "object"
    assert definition.parameters["required"] == ["text"]
    assert definition.parameters["properties"] == {
        "text": {"type": "string", "title": "Text", "description": "Text to repeat."},
        "times": {
            "type": "integer",
            "title": "Times",
            "default": 1,
            "minimum": 1,
            "maximum": 5,
        },
    }


def test_duplicate_names_are_rejected() -> None:
    registry = ToolRegistry([EchoTool()])

    with pytest.raises(ValueError, match="echo"):
        registry.register(EchoTool())


async def test_runs_a_valid_call() -> None:
    registry = ToolRegistry([EchoTool()])
    call = ToolCall(id="call_1", name="echo", arguments={"text": "hi", "times": 2})

    result = await registry.execute(call)

    assert result.ok
    assert json.loads(result.content) == {"echo": "hi hi"}
    assert result.duration_ms >= 0
    message = result.to_message()
    assert (message.tool_call_id, message.name) == ("call_1", "echo")


async def test_invalid_arguments_become_a_readable_error() -> None:
    registry = ToolRegistry([EchoTool()])

    result = await registry.execute(ToolCall(name="echo", arguments={"times": 9}))

    assert not result.ok
    message = _error(result.content)
    assert "Invalid arguments for echo" in message
    assert "text: Field required" in message
    assert "times: Input should be less than or equal to 5" in message


async def test_unknown_tool_lists_available_tools() -> None:
    registry = ToolRegistry([EchoTool()])

    result = await registry.execute(ToolCall(name="teleport", arguments={}))

    assert not result.ok
    assert _error(result.content) == "Unknown tool 'teleport'. Available tools: echo."


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (ToolError("City not found."), "City not found."),
        (
            httpx.ConnectError("boom"),
            "failing failed: could not reach the external service (ConnectError).",
        ),
        (
            httpx.ReadTimeout("slow"),
            "failing failed: the external service did not respond in time.",
        ),
        (
            httpx.HTTPStatusError(
                "server error",
                request=httpx.Request("GET", "https://api.test"),
                response=httpx.Response(503),
            ),
            "failing failed: the external service returned HTTP 503.",
        ),
        (RuntimeError("bug"), "failing failed with an internal error."),
    ],
)
async def test_tool_failures_are_returned_not_raised(exc: Exception, expected: str) -> None:
    registry = ToolRegistry([FailingTool(exc)])

    result = await registry.execute(ToolCall(name="failing", arguments={}))

    assert not result.ok
    assert _error(result.content) == expected


async def test_tool_timeout() -> None:
    registry = ToolRegistry([SlowTool()])

    result = await registry.execute(ToolCall(name="slow", arguments={}))

    assert not result.ok
    assert _error(result.content) == "slow timed out after 0.01 s."


async def test_long_results_are_truncated() -> None:
    registry = ToolRegistry([BigTool()])

    result = await registry.execute(ToolCall(name="big", arguments={}))

    assert result.ok
    assert len(result.content) < 4100
    assert result.content.endswith("[truncated, 10000 chars in total]")

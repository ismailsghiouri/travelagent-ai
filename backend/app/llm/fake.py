"""Scripted provider for tests: replays canned replies in order, never touches the network."""

import json
import time
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from app.llm.base import LLMError, make_response
from app.llm.types import (
    AssistantMessage,
    LLMResponse,
    Message,
    ToolCall,
    ToolDefinition,
    Usage,
)

# A text reply, a list of tool calls, or an error to raise.
ScriptedReply = str | list[ToolCall] | LLMError


@dataclass(frozen=True)
class RecordedCall:
    """What the provider received on one `chat` call, for assertions."""

    messages: list[Message]
    tools: list[ToolDefinition]


def _approx_tokens(text: str) -> int:
    """Deterministic stand-in for a tokenizer: one token per whitespace-separated word."""
    return len(text.split())


def _message_text(message: Message) -> str:
    if isinstance(message, AssistantMessage):
        calls = " ".join(f"{c.name} {json.dumps(c.arguments)}" for c in message.tool_calls)
        return f"{message.content or ''} {calls}"
    return message.content


class FakeProvider:
    name = "fake"

    def __init__(self, script: Iterable[ScriptedReply], *, model: str = "fake-model") -> None:
        self.model = model
        self.calls: list[RecordedCall] = []
        self.closed = False
        self._script: deque[ScriptedReply] = deque(script)

    @property
    def remaining(self) -> int:
        return len(self._script)

    async def chat(
        self, messages: Sequence[Message], tools: Sequence[ToolDefinition] = ()
    ) -> LLMResponse:
        started = time.perf_counter()
        self.calls.append(RecordedCall(messages=list(messages), tools=list(tools)))
        if not self._script:
            raise LLMError(f"FakeProvider script exhausted after {len(self.calls) - 1} call(s)")

        reply = self._script.popleft()
        if isinstance(reply, LLMError):
            raise reply

        text = reply if isinstance(reply, str) else ""
        tool_calls = reply if isinstance(reply, list) else []
        output_text = text + " ".join(f"{c.name} {json.dumps(c.arguments)}" for c in tool_calls)
        usage = Usage(
            input_tokens=sum(_approx_tokens(_message_text(m)) for m in messages),
            output_tokens=_approx_tokens(output_text),
        )
        return make_response(
            provider=self.name,
            model=self.model,
            text=text,
            tool_calls=tool_calls,
            usage=usage,
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    async def aclose(self) -> None:
        self.closed = True

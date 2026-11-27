"""Structured events emitted by the agent loop, one per thing that happens during a run.

They are the single trace of a run: streamed to the UI as they happen and persisted as-is.
Each event is a frozen Pydantic model with a `type` discriminator, so a list of events
round-trips through JSON with `AgentEventAdapter`.
"""

import datetime as dt
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from app.llm.types import JsonObject, Usage


def _now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


class _EventBase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    # Loop iteration the event belongs to (1-based): one step = one LLM call + its tools.
    step: int = Field(ge=1)
    at: dt.datetime = Field(default_factory=_now)


class ThoughtEvent(_EventBase):
    """The LLM decided to call tools; `text` is the note it wrote next to them, if any."""

    type: Literal["thought"] = "thought"
    text: str | None
    usage: Usage
    latency_ms: float


class ToolCallEvent(_EventBase):
    type: Literal["tool_call"] = "tool_call"
    tool_call_id: str
    name: str
    arguments: JsonObject


class ToolResultEvent(_EventBase):
    type: Literal["tool_result"] = "tool_result"
    tool_call_id: str
    name: str
    ok: bool
    # Exactly what was sent back to the LLM (already truncated by the registry).
    content: str
    duration_ms: float
    # Answered from the tool cache: the tool itself did not run.
    cached: bool = False


class FinalAnswerEvent(_EventBase):
    type: Literal["final_answer"] = "final_answer"
    text: str
    usage: Usage
    latency_ms: float


ErrorCode = Literal["max_steps", "token_budget", "loop_detected", "llm_error"]


class ErrorEvent(_EventBase):
    """The run stopped without a final answer. `message` is shown to the user (French)."""

    type: Literal["error"] = "error"
    code: ErrorCode
    message: str


AgentEvent = Annotated[
    ThoughtEvent | ToolCallEvent | ToolResultEvent | FinalAnswerEvent | ErrorEvent,
    Field(discriminator="type"),
]

AgentEventAdapter: TypeAdapter[list[AgentEvent]] = TypeAdapter(list[AgentEvent])

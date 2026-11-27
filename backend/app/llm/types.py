"""Provider-independent message, tool and response types.

Every provider converts to and from these types; nothing outside `app.llm` ever sees a
provider-native payload. They live in their own module so that both the providers and the
agent loop can import them without circular imports.
"""

from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, JsonValue

JsonObject = dict[str, JsonValue]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def new_tool_call_id() -> str:
    """Id for providers that do not assign one, so tool results can be matched to calls."""
    return f"call_{uuid4().hex[:12]}"


class ToolCall(_Frozen):
    """A request from the LLM to run one tool with JSON arguments."""

    id: str = Field(default_factory=new_tool_call_id)
    name: str
    arguments: JsonObject = Field(default_factory=dict)
    # Opaque provider token that must be sent back with the call in the history
    # (Gemini "thought signatures"). Never inspected outside the provider that produced it.
    signature: str | None = None


# --- Messages ---------------------------------------------------------------------------


class SystemMessage(_Frozen):
    role: Literal["system"] = "system"
    content: str


class UserMessage(_Frozen):
    role: Literal["user"] = "user"
    content: str


class AssistantMessage(_Frozen):
    role: Literal["assistant"] = "assistant"
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)


class ToolMessage(_Frozen):
    """Result of one tool call, serialized as a string (usually JSON)."""

    role: Literal["tool"] = "tool"
    tool_call_id: str
    name: str
    content: str


Message = Annotated[
    SystemMessage | UserMessage | AssistantMessage | ToolMessage,
    Field(discriminator="role"),
]


# --- Tools ------------------------------------------------------------------------------


class ToolDefinition(_Frozen):
    """What the LLM sees of a tool: name, description and JSON Schema of its arguments."""

    name: str
    description: str
    parameters: JsonObject


# --- Responses --------------------------------------------------------------------------


class Usage(_Frozen):
    """Token counts reported by the provider for one call (0 when not reported)."""

    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


class _ResponseBase(_Frozen):
    provider: str
    model: str
    usage: Usage
    latency_ms: float


class TextResponse(_ResponseBase):
    """The LLM answered with text: this is a final answer."""

    kind: Literal["text"] = "text"
    text: str

    def to_message(self) -> AssistantMessage:
        return AssistantMessage(content=self.text)


class ToolCallsResponse(_ResponseBase):
    """The LLM wants tools to be run before it answers."""

    kind: Literal["tool_calls"] = "tool_calls"
    tool_calls: list[ToolCall] = Field(min_length=1)
    # Some models write a short note next to their tool calls; kept for the history.
    text: str | None = None

    def to_message(self) -> AssistantMessage:
        return AssistantMessage(content=self.text, tool_calls=self.tool_calls)


LLMResponse = Annotated[TextResponse | ToolCallsResponse, Field(discriminator="kind")]

"""LLM layer: a provider-independent interface and its Gemini / Ollama implementations."""

from app.llm.base import LLMError, LLMProvider
from app.llm.factory import create_provider
from app.llm.types import (
    AssistantMessage,
    LLMResponse,
    Message,
    SystemMessage,
    TextResponse,
    ToolCall,
    ToolCallsResponse,
    ToolDefinition,
    ToolMessage,
    Usage,
    UserMessage,
)

__all__ = [
    "AssistantMessage",
    "LLMError",
    "LLMProvider",
    "LLMResponse",
    "Message",
    "SystemMessage",
    "TextResponse",
    "ToolCall",
    "ToolCallsResponse",
    "ToolDefinition",
    "ToolMessage",
    "Usage",
    "UserMessage",
    "create_provider",
]

"""Tool interface and registry: the bridge between LLM tool calls and Python code.

The registry turns each tool's Pydantic argument model into the JSON Schema sent to the LLM,
then validates and runs the tool calls the LLM sends back. Every failure (unknown tool, bad
arguments, timeout, network error, bug in a tool) becomes a `ToolResult` with `ok=False` and
a message the LLM can read and act on: executing a tool never raises.

With a `ToolCache`, a call whose tool and validated arguments match a fresh entry is answered
from the database without running the tool; successful results are stored for next time.
"""

import asyncio
import json
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any, ClassVar, Generic, TypeVar

import httpx
from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from app.llm.types import ToolCall, ToolDefinition, ToolMessage
from app.tools.cache import ToolCache

logger = logging.getLogger(__name__)

DEFAULT_TOOL_TIMEOUT_SECONDS = 15.0
# Tool output sent back to the LLM is capped so one verbose tool cannot flood the context.
MAX_RESULT_CHARS = 4000

ArgsT = TypeVar("ArgsT", bound=BaseModel)

# What a tool may return: a Pydantic model or any JSON value (a str is sent as-is).
ToolOutput = BaseModel | JsonValue


class ToolError(Exception):
    """An expected failure whose message is meant for the LLM (e.g. "city not found")."""


class Tool(ABC, Generic[ArgsT]):
    """One capability the agent can use.

    Subclasses set `name`, `description` (written for the LLM) and `args_model`, and
    implement `run`. Arguments arrive already validated.
    """

    name: ClassVar[str]
    description: ClassVar[str]
    args_model: type[ArgsT]
    # Overrides the registry default when a tool is known to be faster or slower.
    timeout_seconds: float | None = None
    # False for tools whose result must always be fresh or has side effects.
    cacheable: ClassVar[bool] = True
    # Raised by tools whose output is the deliverable itself (e.g. a report), which
    # truncation would corrupt. Such tools must bound their own output size.
    max_result_chars: ClassVar[int] = MAX_RESULT_CHARS

    @abstractmethod
    async def run(self, args: ArgsT) -> ToolOutput:
        """Do the work. Raise ToolError for failures the LLM should hear about."""

    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=self.args_model.model_json_schema(),
        )


# Any: the registry holds tools with different argument models; each one validates its own
# arguments with `args_model` before `run` is called, so no type safety is lost in practice.
AnyTool = Tool[Any]


class ToolResult(BaseModel):
    """Outcome of one tool call: what goes back to the LLM, plus data for tracing."""

    model_config = ConfigDict(frozen=True)

    tool_call_id: str
    name: str
    ok: bool
    content: str
    duration_ms: float
    # True when the content came from the tool cache instead of running the tool.
    cached: bool = False

    def to_message(self) -> ToolMessage:
        return ToolMessage(tool_call_id=self.tool_call_id, name=self.name, content=self.content)


def _error_content(message: str) -> str:
    return json.dumps({"error": message}, ensure_ascii=False)


def _serialize(output: ToolOutput) -> str:
    if isinstance(output, BaseModel):
        return output.model_dump_json()
    if isinstance(output, str):
        return output
    return json.dumps(output, ensure_ascii=False)


def _truncate(content: str, max_chars: int) -> str:
    if len(content) <= max_chars:
        return content
    return content[:max_chars] + f"... [truncated, {len(content)} chars in total]"


def format_validation_error(exc: ValidationError) -> str:
    """One readable line per invalid field, e.g. `date: Input should be a valid date`."""
    lines = []
    for error in exc.errors(include_url=False):
        location = ".".join(str(part) for part in error["loc"]) or "(arguments)"
        lines.append(f"{location}: {error['msg']}")
    return "; ".join(lines)


def describe_http_error(exc: httpx.HTTPError) -> str:
    """Short, LLM-readable description of a network or HTTP failure."""
    if isinstance(exc, httpx.TimeoutException):
        return "the external service did not respond in time"
    if isinstance(exc, httpx.HTTPStatusError):
        return f"the external service returned HTTP {exc.response.status_code}"
    return f"could not reach the external service ({type(exc).__name__})"


class ToolRegistry:
    """The set of tools offered to the LLM, looked up by name."""

    def __init__(
        self,
        tools: Iterable[AnyTool] = (),
        *,
        default_timeout_seconds: float = DEFAULT_TOOL_TIMEOUT_SECONDS,
        cache: ToolCache | None = None,
    ) -> None:
        self.default_timeout_seconds = default_timeout_seconds
        self._cache = cache
        self._tools: dict[str, AnyTool] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: AnyTool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"A tool named {tool.name!r} is already registered")
        self._tools[tool.name] = tool

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    @property
    def cache(self) -> ToolCache | None:
        return self._cache

    def definitions(self) -> list[ToolDefinition]:
        """JSON Schemas of all tools, in the provider-independent format sent to the LLM."""
        return [tool.definition() for tool in self._tools.values()]

    async def execute(self, call: ToolCall) -> ToolResult:
        """Validate the arguments, run the tool under a timeout, and never raise."""
        started = time.perf_counter()
        ok, content, cached = await self._execute(call)
        tool = self._tools.get(call.name)
        max_chars = tool.max_result_chars if tool is not None else MAX_RESULT_CHARS
        return ToolResult(
            tool_call_id=call.id,
            name=call.name,
            ok=ok,
            content=_truncate(content, max_chars),
            duration_ms=(time.perf_counter() - started) * 1000,
            cached=cached,
        )

    async def _execute(self, call: ToolCall) -> tuple[bool, str, bool]:
        """Return (ok, content, cached)."""
        tool = self._tools.get(call.name)
        if tool is None:
            available = ", ".join(self._tools) or "none"
            return (
                False,
                _error_content(f"Unknown tool {call.name!r}. Available tools: {available}."),
                False,
            )

        try:
            args = tool.args_model.model_validate(call.arguments)
        except ValidationError as exc:
            return (
                False,
                _error_content(
                    f"Invalid arguments for {call.name}: {format_validation_error(exc)}. "
                    "Fix the arguments and call the tool again."
                ),
                False,
            )

        cache = self._cache if tool.cacheable else None
        if cache is not None:
            hit = await cache.get(tool.name, args)
            if hit is not None:
                return True, hit, True

        ok, content = await self._run(tool, args, call)
        # Errors are not cached: a timeout or a quota error may be gone on the next call.
        if ok and cache is not None:
            await cache.set(tool.name, args, content)
        return ok, content, False

    async def _run(self, tool: AnyTool, args: BaseModel, call: ToolCall) -> tuple[bool, str]:
        timeout = tool.timeout_seconds or self.default_timeout_seconds
        try:
            async with asyncio.timeout(timeout):
                output = await tool.run(args)
        except ToolError as exc:
            return False, _error_content(str(exc))
        except TimeoutError:
            return False, _error_content(f"{call.name} timed out after {timeout:g} s.")
        except httpx.HTTPError as exc:
            return False, _error_content(f"{call.name} failed: {describe_http_error(exc)}.")
        except Exception:
            # A bug in a tool must not break the agent loop; the details go to the logs only.
            logger.exception("Tool %s crashed on arguments %s", call.name, call.arguments)
            return False, _error_content(f"{call.name} failed with an internal error.")

        return True, _serialize(output)

"""The agent loop, written by hand on top of the LLM's native tool calling.

One run, step by step:
1. Build the messages: system prompt + previous history + the user's request.
2. Call the LLM with those messages and the JSON Schemas of the tools.
3. Text reply -> it is the final answer, the run ends.
4. Tool calls -> check the guardrails, run the calls in parallel, append the assistant
   message and one tool message per result, then go back to 2.

Guardrails stop the run with an `ErrorEvent` instead of raising:
- `max_steps`: at most N LLM calls per run;
- `token_budget`: total tokens (input + output, all calls) reported by the provider;
- `loop_detected`: the same tool with the same arguments requested N times in a row.

Tool failures never stop the run: the registry turns them into error results that the
LLM reads and reacts to. Every step yields an event (see `events.py`), so the caller can
stream the run to the UI and persist it.
"""

import asyncio
import datetime as dt
import json
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field

from app.agent.events import (
    AgentEvent,
    ErrorEvent,
    FinalAnswerEvent,
    ThoughtEvent,
    ToolCallEvent,
    ToolResultEvent,
)
from app.agent.prompts import build_system_prompt
from app.config import Settings
from app.llm.base import LLMError, LLMProvider
from app.llm.types import (
    Message,
    SystemMessage,
    TextResponse,
    ToolCall,
    ToolCallsResponse,
    Usage,
    UserMessage,
)
from app.tools.base import ToolRegistry


@dataclass(frozen=True)
class AgentLimits:
    max_steps: int = 10
    max_tokens: int = 100_000
    # Identical calls in a row that count as a loop (the last one is not executed).
    max_repeated_calls: int = 3

    @classmethod
    def from_settings(cls, settings: Settings) -> "AgentLimits":
        return cls(max_steps=settings.agent_max_steps, max_tokens=settings.agent_max_tokens)


class _RepeatDetector:
    """Counts identical consecutive tool calls; state is kept across steps of one run."""

    def __init__(self, threshold: int) -> None:
        self._threshold = threshold
        self._last: tuple[str, str] | None = None
        self._count = 0

    def find_repeat(self, calls: Sequence[ToolCall]) -> ToolCall | None:
        """Feed this step's calls in order; return the first one that completes a loop."""
        for call in calls:
            signature = (call.name, json.dumps(call.arguments, sort_keys=True))
            self._count = self._count + 1 if signature == self._last else 1
            self._last = signature
            if self._count >= self._threshold:
                return call
        return None


@dataclass
class AgentRunResult:
    """Every event of a finished run, with shortcuts to the outcome."""

    events: list[AgentEvent] = field(default_factory=list)

    @property
    def final_answer(self) -> str | None:
        last = self.events[-1] if self.events else None
        return last.text if isinstance(last, FinalAnswerEvent) else None

    @property
    def error(self) -> ErrorEvent | None:
        last = self.events[-1] if self.events else None
        return last if isinstance(last, ErrorEvent) else None

    @property
    def usage(self) -> Usage:
        total = Usage()
        for event in self.events:
            if isinstance(event, ThoughtEvent | FinalAnswerEvent):
                total += event.usage
        return total


class Agent:
    def __init__(
        self,
        llm: LLMProvider,
        tools: ToolRegistry,
        *,
        limits: AgentLimits | None = None,
        today: Callable[[], dt.date] = dt.date.today,
        system_prompt: Callable[[dt.date], str] = build_system_prompt,
    ) -> None:
        self._llm = llm
        self._tools = tools
        self._limits = limits or AgentLimits()
        self._today = today
        # Swappable so that prompt variants can be evaluated side by side (backend/eval/).
        self._system_prompt = system_prompt

    @property
    def llm(self) -> LLMProvider:
        return self._llm

    @property
    def limits(self) -> AgentLimits:
        return self._limits

    async def run(self, request: str, history: Sequence[Message] = ()) -> AsyncIterator[AgentEvent]:
        """Run the loop for one user request, yielding events as they happen.

        `history` holds the previous turns of the conversation (without system prompt).
        The last event is always a `FinalAnswerEvent` or an `ErrorEvent`.
        """
        # 1. Messages: system prompt + history + request. Tool definitions never change.
        messages: list[Message] = [
            SystemMessage(content=self._system_prompt(self._today())),
            *history,
            UserMessage(content=request),
        ]
        tool_definitions = self._tools.definitions()
        usage = Usage()
        repeats = _RepeatDetector(self._limits.max_repeated_calls)

        for step in range(1, self._limits.max_steps + 1):
            # 2. Ask the LLM what to do next.
            try:
                response = await self._llm.chat(messages, tool_definitions)
            except LLMError as exc:
                yield ErrorEvent(
                    step=step,
                    code="llm_error",
                    message=f"Le modèle de langage n'a pas pu répondre : {exc}",
                )
                return
            usage += response.usage

            # 3. A text reply is the final answer.
            if isinstance(response, TextResponse):
                yield FinalAnswerEvent(
                    step=step,
                    text=response.text,
                    usage=response.usage,
                    latency_ms=response.latency_ms,
                )
                return

            # 4. Tool calls: trace the decision, check the guardrails, then run the tools.
            yield ThoughtEvent(
                step=step,
                text=response.text,
                usage=response.usage,
                latency_ms=response.latency_ms,
            )
            stop = self._check_guardrails(step, usage, response, repeats)
            if stop is not None:
                yield stop
                return

            for call in response.tool_calls:
                yield ToolCallEvent(
                    step=step, tool_call_id=call.id, name=call.name, arguments=call.arguments
                )

            # All calls of one response are independent (the LLM wrote them without seeing
            # any result), so they run concurrently. `execute` never raises.
            results = await asyncio.gather(
                *(self._tools.execute(call) for call in response.tool_calls)
            )
            messages.append(response.to_message())
            for result in results:
                yield ToolResultEvent(
                    step=step,
                    tool_call_id=result.tool_call_id,
                    name=result.name,
                    ok=result.ok,
                    content=result.content,
                    duration_ms=result.duration_ms,
                    cached=result.cached,
                )
                messages.append(result.to_message())

        # Unreachable: the last step either answers or is stopped by the max_steps guard.
        raise AssertionError("agent loop exited without a final event")

    async def run_to_completion(
        self, request: str, history: Sequence[Message] = ()
    ) -> AgentRunResult:
        """Same as `run`, collecting all events instead of streaming them."""
        result = AgentRunResult()
        async for event in self.run(request, history):
            result.events.append(event)
        return result

    def _check_guardrails(
        self,
        step: int,
        usage: Usage,
        response: ToolCallsResponse,
        repeats: _RepeatDetector,
    ) -> ErrorEvent | None:
        """Decide whether the requested tool calls may run; an event means "stop here"."""
        limits = self._limits
        if step >= limits.max_steps:
            # The results could never be read by the LLM: do not even run the tools.
            return ErrorEvent(
                step=step,
                code="max_steps",
                message=(
                    f"Nombre maximal d'étapes atteint ({limits.max_steps}) "
                    "avant d'obtenir une réponse finale."
                ),
            )
        if usage.total_tokens > limits.max_tokens:
            return ErrorEvent(
                step=step,
                code="token_budget",
                message=(
                    f"Budget de tokens dépassé ({usage.total_tokens} / {limits.max_tokens}) "
                    "avant d'obtenir une réponse finale."
                ),
            )
        repeated = repeats.find_repeat(response.tool_calls)
        if repeated is not None:
            return ErrorEvent(
                step=step,
                code="loop_detected",
                message=(
                    f"Boucle détectée : l'outil {repeated.name} a été appelé "
                    f"{limits.max_repeated_calls} fois de suite avec les mêmes arguments."
                ),
            )
        return None

"""Persist agent runs: one `tasks` row per request, one `steps` row per event.

`TaskRecorder.run` wraps `Agent.run`: it yields the same events, unchanged, and writes
them to the database as they happen, so a run can be followed live and replayed later.
When the run ends, the task gets its status, final answer, token usage, estimated cost
and duration.

Like the tool cache, recording is best-effort: if the database is down, the run goes on
without being recorded and a warning is logged. The user still gets an answer.
"""

import datetime as dt
import logging
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from contextlib import aclosing
from dataclasses import dataclass

from sqlalchemy import update

from app.agent.events import (
    AgentEvent,
    ErrorEvent,
    FinalAnswerEvent,
    ThoughtEvent,
    ToolCallEvent,
    ToolResultEvent,
)
from app.agent.loop import Agent
from app.config import Settings
from app.db.models import Step, Task
from app.db.session import SessionFactory
from app.llm.types import Message, Usage
from app.tools.save_item import current_task_id

logger = logging.getLogger(__name__)


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


@dataclass(frozen=True)
class Pricing:
    """Price of the LLM per million tokens (USD), to estimate what a task cost."""

    input_per_mtok: float = 0.0
    output_per_mtok: float = 0.0

    @classmethod
    def from_settings(cls, settings: Settings) -> "Pricing":
        return cls(settings.llm_input_price_per_mtok, settings.llm_output_price_per_mtok)

    def estimate(self, usage: Usage) -> float:
        return (
            usage.input_tokens * self.input_per_mtok + usage.output_tokens * self.output_per_mtok
        ) / 1_000_000


def step_from_event(task_id: uuid.UUID, position: int, event: AgentEvent) -> Step:
    """The `steps` row of one event: the full event as JSON plus a few flat columns."""
    tool_name = event.name if isinstance(event, ToolCallEvent | ToolResultEvent) else None
    duration_ms: float | None = None
    if isinstance(event, ToolResultEvent):
        duration_ms = event.duration_ms
    elif isinstance(event, ThoughtEvent | FinalAnswerEvent):
        duration_ms = event.latency_ms
    return Step(
        task_id=task_id,
        position=position,
        step=event.step,
        type=event.type,
        tool_name=tool_name,
        duration_ms=duration_ms,
        payload=event.model_dump(mode="json"),
        created_at=event.at,
    )


class TaskRecorder:
    def __init__(
        self,
        sessions: SessionFactory,
        *,
        pricing: Pricing | None = None,
        now: Callable[[], dt.datetime] = _utcnow,
    ) -> None:
        self._sessions = sessions
        self._pricing = pricing or Pricing()
        self._now = now

    @property
    def pricing(self) -> Pricing:
        return self._pricing

    async def run(
        self, agent: Agent, request: str, history: Sequence[Message] = ()
    ) -> AsyncIterator[AgentEvent]:
        """Run the agent for `request`, recording the task and every event it yields."""
        task_id = await self.create_task(agent, request)
        # aclosing: if our consumer stops early, the inner generator is closed right away.
        async with aclosing(self.record(task_id, agent, request, history)) as events:
            async for event in events:
                yield event

    async def create_task(self, agent: Agent, request: str) -> uuid.UUID | None:
        """Insert the `running` task; None when the database is unavailable.

        Separate from `record` so a caller can announce the task id before the first event.
        """
        task = Task(
            id=uuid.uuid4(),
            request=request,
            status="running",
            llm_provider=agent.llm.name,
            llm_model=agent.llm.model,
            input_tokens=0,
            output_tokens=0,
            estimated_cost_usd=0.0,
            created_at=self._now(),
        )
        try:
            async with self._sessions() as session:
                session.add(task)
                await session.commit()
        except Exception:
            logger.warning("Could not record the task; the run is not persisted.", exc_info=True)
            return None
        return task.id

    async def record(
        self,
        task_id: uuid.UUID | None,
        agent: Agent,
        request: str,
        history: Sequence[Message] = (),
    ) -> AsyncGenerator[AgentEvent, None]:
        """Run the agent and record its events under `task_id` (from `create_task`).

        With `task_id=None` (task not recorded), events are only passed through.
        """
        started = time.perf_counter()
        # save_item links what it saves to this task. Restored with set() rather than
        # reset(): a generator may be closed from another context, where reset() fails.
        previous_task_id = current_task_id.get()
        current_task_id.set(task_id)
        usage = Usage()
        last: AgentEvent | None = None
        try:
            position = 0
            async for event in agent.run(request, history):
                if task_id is not None:
                    await self._add_step(task_id, position, event)
                position += 1
                if isinstance(event, ThoughtEvent | FinalAnswerEvent):
                    usage += event.usage
                last = event
                yield event
        finally:
            current_task_id.set(previous_task_id)

        if task_id is not None:
            await self._finish_task(task_id, last, usage, time.perf_counter() - started)

    async def _add_step(self, task_id: uuid.UUID, position: int, event: AgentEvent) -> None:
        try:
            async with self._sessions() as session:
                session.add(step_from_event(task_id, position, event))
                await session.commit()
        except Exception:
            logger.warning("Could not record step %d of task %s", position, task_id, exc_info=True)

    async def _finish_task(
        self, task_id: uuid.UUID, last: AgentEvent | None, usage: Usage, seconds: float
    ) -> None:
        answer = last.text if isinstance(last, FinalAnswerEvent) else None
        error = last if isinstance(last, ErrorEvent) else None
        values = {
            "status": "completed" if answer is not None else "failed",
            "final_answer": answer,
            "error_code": error.code if error else None,
            "error_message": error.message if error else None,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "estimated_cost_usd": self._pricing.estimate(usage),
            "duration_ms": seconds * 1000,
            "finished_at": self._now(),
        }
        try:
            async with self._sessions() as session:
                await session.execute(update(Task).where(Task.id == task_id).values(values))
                await session.commit()
        except Exception:
            logger.warning("Could not record the outcome of task %s", task_id, exc_info=True)

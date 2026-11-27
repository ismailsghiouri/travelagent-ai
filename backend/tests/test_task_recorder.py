"""TaskRecorder: a run of the agent, with a scripted LLM, persisted to SQLite."""

import datetime as dt
import logging

import pytest
from pydantic import BaseModel
from sqlalchemy import select

from app.agent import Agent, AgentEvent, AgentLimits, Pricing, TaskRecorder
from app.db.models import SavedItem, Step, Task
from app.db.session import SessionFactory
from app.llm import ToolCall
from app.llm.fake import FakeProvider
from app.llm.types import Usage
from app.tools import SaveItemTool, Tool, ToolRegistry
from app.tools.save_item import current_task_id

T0 = dt.datetime(2026, 10, 11, 12, 0, tzinfo=dt.UTC)


class EchoArgs(BaseModel):
    text: str


class EchoTool(Tool[EchoArgs]):
    name = "echo"
    description = "Echo the text."
    args_model = EchoArgs

    async def run(self, args: EchoArgs) -> str:
        return args.text


def _agent(sessions: SessionFactory, script: list[str | list[ToolCall]], **limits: int) -> Agent:
    registry = ToolRegistry([EchoTool(), SaveItemTool(sessions)])
    return Agent(
        FakeProvider(script), registry, limits=AgentLimits(**limits), today=lambda: T0.date()
    )


async def _collect(recorder: TaskRecorder, agent: Agent, request: str) -> list[AgentEvent]:
    return [event async for event in recorder.run(agent, request)]


async def _tasks(sessions: SessionFactory) -> list[Task]:
    async with sessions() as session:
        return list((await session.execute(select(Task))).scalars())


async def _steps(sessions: SessionFactory) -> list[Step]:
    async with sessions() as session:
        return list((await session.execute(select(Step).order_by(Step.position))).scalars())


def test_pricing_estimate() -> None:
    pricing = Pricing(input_per_mtok=0.30, output_per_mtok=2.50)

    cost = pricing.estimate(Usage(input_tokens=1_000_000, output_tokens=200_000))

    assert cost == pytest.approx(0.30 + 0.50)


async def test_records_a_completed_task_and_all_its_steps(sessions: SessionFactory) -> None:
    agent = _agent(
        sessions,
        [
            [
                ToolCall(name="echo", arguments={"text": "bonjour"}),
                ToolCall(name="save_item", arguments={"kind": "hotel", "name": "Hôtel A"}),
            ],
            "Voici le résumé.",
        ],
    )
    recorder = TaskRecorder(sessions, pricing=Pricing(1.0, 2.0), now=lambda: T0)

    events = await _collect(recorder, agent, "Trouve un hôtel")

    [task] = await _tasks(sessions)
    assert task.request == "Trouve un hôtel"
    assert (task.status, task.final_answer, task.error_code) == (
        "completed",
        "Voici le résumé.",
        None,
    )
    assert (task.llm_provider, task.llm_model) == ("fake", "fake-model")
    assert task.input_tokens > 0
    assert task.output_tokens > 0
    expected_cost = (task.input_tokens * 1.0 + task.output_tokens * 2.0) / 1_000_000
    assert task.estimated_cost_usd == pytest.approx(expected_cost)
    assert task.duration_ms is not None
    assert task.finished_at is not None

    steps = await _steps(sessions)
    assert [s.type for s in steps] == [e.type for e in events]
    assert [s.type for s in steps] == [
        "thought",
        "tool_call",
        "tool_call",
        "tool_result",
        "tool_result",
        "final_answer",
    ]
    assert [s.position for s in steps] == list(range(6))
    assert [s.step for s in steps] == [1, 1, 1, 1, 1, 2]
    assert [s.tool_name for s in steps[1:5]] == ["echo", "save_item", "echo", "save_item"]
    assert all(s.task_id == task.id for s in steps)
    assert steps[3].payload["content"] == "bonjour"

    # The item saved during the run is linked to its task.
    async with sessions() as session:
        [item] = (await session.execute(select(SavedItem))).scalars()
    assert item.task_id == task.id
    assert current_task_id.get() is None


async def test_records_a_failed_task(sessions: SessionFactory) -> None:
    agent = _agent(sessions, [[ToolCall(name="echo", arguments={"text": "x"})]], max_steps=1)

    events = await _collect(TaskRecorder(sessions), agent, "Boucle")

    [task] = await _tasks(sessions)
    assert events[-1].type == "error"
    assert (task.status, task.final_answer, task.error_code) == ("failed", None, "max_steps")
    assert task.error_message is not None
    assert [s.type for s in await _steps(sessions)] == ["thought", "error"]


async def test_the_run_goes_on_when_the_database_is_down(
    empty_sessions: SessionFactory, caplog: pytest.LogCaptureFixture
) -> None:
    agent = Agent(FakeProvider(["Réponse."]), ToolRegistry([EchoTool()]))

    with caplog.at_level(logging.WARNING):
        events = await _collect(TaskRecorder(empty_sessions), agent, "Salut")

    assert [e.type for e in events] == ["final_answer"]
    assert "Could not record the task" in caplog.text

"""The /tasks routes, with a scripted LLM and SQLite, called in-process through ASGI."""

import datetime as dt
import json
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
import pytest
from fastapi import FastAPI

from app.agent import Agent, TaskRecorder
from app.db.models import Task
from app.db.session import SessionFactory
from app.llm import ToolCall
from app.llm.fake import FakeProvider, ScriptedReply
from app.main import Services, create_app, get_services, sse_message
from app.tools import GenerateReportTool, ToolRegistry

T0 = dt.datetime(2026, 10, 11, 12, 0, tzinfo=dt.UTC)

REPORT_ARGS: dict[str, Any] = {
    "title": "Hôtels à Paris",
    "summary": "Deux hôtels trouvés.",
    "recommendation": "Le premier.",
    "sources": [{"label": "OpenStreetMap"}],
}


@dataclass(frozen=True)
class SseEvent:
    event: str
    data: Any
    id: str | None


def parse_sse(body: str) -> list[SseEvent]:
    events = []
    for message in body.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in message.splitlines())
        events.append(SseEvent(fields["event"], json.loads(fields["data"]), fields.get("id")))
    return events


def make_app(sessions: SessionFactory, script: list[ScriptedReply] | None) -> FastAPI:
    registry = ToolRegistry([GenerateReportTool(today=T0.date)])
    agent = Agent(FakeProvider(script), registry, today=T0.date) if script is not None else None
    services = Services(sessions=sessions, recorder=TaskRecorder(sessions), agent=agent)
    app = create_app()
    app.dependency_overrides[get_services] = lambda: services
    return app


class ClientFactory(Protocol):
    def __call__(
        self, sessions: SessionFactory, script: list[ScriptedReply] | None = None
    ) -> httpx.AsyncClient: ...


@pytest.fixture
async def client_for() -> AsyncIterator[ClientFactory]:
    """Build a client on an app with the given sessions and LLM script (None = no LLM)."""
    clients: list[httpx.AsyncClient] = []

    def build(
        sessions: SessionFactory, script: list[ScriptedReply] | None = None
    ) -> httpx.AsyncClient:
        transport = httpx.ASGITransport(app=make_app(sessions, script))
        client = httpx.AsyncClient(transport=transport, base_url="http://test")
        clients.append(client)
        return client

    yield build
    for client in clients:
        await client.aclose()


async def add_task(sessions: SessionFactory, request: str, status: str, minute: int) -> uuid.UUID:
    task = Task(
        id=uuid.uuid4(),
        request=request,
        status=status,
        llm_provider="fake",
        llm_model="fake-model",
        input_tokens=0,
        output_tokens=0,
        estimated_cost_usd=0.0,
        created_at=T0 + dt.timedelta(minutes=minute),
    )
    async with sessions() as session:
        session.add(task)
        await session.commit()
    return task.id


def test_sse_message_format() -> None:
    assert sse_message("tool_call", '{"a": 1}', event_id="3") == (
        'id: 3\nevent: tool_call\ndata: {"a": 1}\n\n'
    )


async def test_post_streams_the_run_then_get_replays_it(
    sessions: SessionFactory, client_for: ClientFactory
) -> None:
    client = client_for(
        sessions,
        [[ToolCall(name="generate_report", arguments=REPORT_ARGS)], "# Hôtels à Paris\n..."],
    )

    response = await client.post("/tasks", json={"request": "  Trouve un hôtel à Paris  "})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    assert [e.event for e in events] == [
        "task",
        "thought",
        "tool_call",
        "tool_result",
        "final_answer",
    ]
    assert [e.id for e in events] == [None, "0", "1", "2", "3"]
    assert events[3].data["ok"] is True
    assert "## Recommandation" in events[3].data["content"]
    task_id = events[0].data["task_id"]

    detail = (await client.get(f"/tasks/{task_id}")).json()
    assert detail["request"] == "Trouve un hôtel à Paris"
    assert detail["status"] == "completed"
    assert detail["final_answer"] == "# Hôtels à Paris\n..."
    assert detail["steps"] == [e.data for e in events[1:]]

    listing = (await client.get("/tasks")).json()
    assert listing["total"] == 1
    assert [item["id"] for item in listing["items"]] == [task_id]
    assert "steps" not in listing["items"][0]


async def test_post_streams_a_failed_run(
    sessions: SessionFactory, client_for: ClientFactory
) -> None:
    client = client_for(sessions, [])  # The LLM fails on its first call.

    events = parse_sse((await client.post("/tasks", json={"request": "Salut"})).text)

    assert [e.event for e in events] == ["task", "error"]
    assert events[1].data["code"] == "llm_error"
    detail = (await client.get(f"/tasks/{events[0].data['task_id']}")).json()
    assert (detail["status"], detail["error_code"]) == ("failed", "llm_error")


async def test_post_still_answers_when_the_database_is_down(
    empty_sessions: SessionFactory, client_for: ClientFactory
) -> None:
    client = client_for(empty_sessions, ["Bonjour !"])

    events = parse_sse((await client.post("/tasks", json={"request": "Salut"})).text)

    assert [e.event for e in events] == ["task", "final_answer"]
    assert events[0].data == {
        "task_id": None,
        "max_steps": 10,
        "max_tokens": 100_000,
        "input_price_per_mtok": 0.0,
        "output_price_per_mtok": 0.0,
    }


@pytest.mark.parametrize("body", [{}, {"request": ""}, {"request": "   "}, {"request": "x" * 2001}])
async def test_post_rejects_invalid_requests(
    sessions: SessionFactory, client_for: ClientFactory, body: dict[str, str]
) -> None:
    response = await client_for(sessions, ["unused"]).post("/tasks", json=body)

    assert response.status_code == 422


async def test_post_without_llm_is_unavailable(
    sessions: SessionFactory, client_for: ClientFactory
) -> None:
    response = await client_for(sessions, None).post("/tasks", json={"request": "Salut"})

    assert response.status_code == 503
    assert "modèle de langage" in response.json()["detail"]


async def test_list_is_newest_first_paginated_and_filtered(
    sessions: SessionFactory, client_for: ClientFactory
) -> None:
    old = await add_task(sessions, "ancienne", "completed", minute=0)
    failed = await add_task(sessions, "échouée", "failed", minute=1)
    new = await add_task(sessions, "récente", "running", minute=2)
    client = client_for(sessions)

    page = (await client.get("/tasks", params={"limit": 2})).json()
    rest = (await client.get("/tasks", params={"limit": 2, "offset": 2})).json()
    only_failed = (await client.get("/tasks", params={"status": "failed"})).json()

    assert [i["id"] for i in page["items"]] == [str(new), str(failed)]
    assert (page["total"], page["limit"], page["offset"]) == (3, 2, 0)
    assert [i["id"] for i in rest["items"]] == [str(old)]
    assert [i["id"] for i in only_failed["items"]] == [str(failed)]
    assert only_failed["total"] == 1


@pytest.mark.parametrize("params", [{"limit": 0}, {"limit": 101}, {"offset": -1}, {"status": "x"}])
async def test_list_rejects_invalid_parameters(
    sessions: SessionFactory, client_for: ClientFactory, params: dict[str, Any]
) -> None:
    response = await client_for(sessions).get("/tasks", params=params)

    assert response.status_code == 422


async def test_get_unknown_task(sessions: SessionFactory, client_for: ClientFactory) -> None:
    client = client_for(sessions)

    missing = await client.get(f"/tasks/{uuid.uuid4()}")
    malformed = await client.get("/tasks/not-a-uuid")

    assert missing.status_code == 404
    assert missing.json() == {"detail": "Tâche introuvable."}
    assert malformed.status_code == 422


async def test_reads_fail_cleanly_when_the_database_is_down(
    empty_sessions: SessionFactory, client_for: ClientFactory
) -> None:
    client = client_for(empty_sessions)

    for path in ("/tasks", f"/tasks/{uuid.uuid4()}"):
        response = await client.get(path)
        assert response.status_code == 503
        assert response.json() == {"detail": "Base de données indisponible."}

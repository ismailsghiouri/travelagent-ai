"""FastAPI app: the agent runs behind POST /tasks, streamed with Server-Sent Events.

Routes:
- POST /tasks: run the agent on a request; the response is an SSE stream with one `task`
  event (the task id), then one event per agent event (`thought`, `tool_call`, ...).
- GET /tasks: history of past tasks, newest first.
- GET /tasks/{id}: one task with every step of its run, to replay it.
"""

import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Literal

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError

from app.agent import Agent, AgentEventAdapter, AgentLimits, Pricing, TaskRecorder
from app.config import get_settings
from app.db.models import Step, Task, TaskStatus
from app.db.session import SessionFactory, create_engine, create_session_factory
from app.llm import LLMProvider, create_provider
from app.schemas import TaskCreate, TaskDetail, TaskList, TaskStarted, TaskSummary
from app.tools import create_tool_registry

logger = logging.getLogger(__name__)

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    # Tells nginx-like proxies not to buffer the stream.
    "X-Accel-Buffering": "no",
}


class HealthResponse(BaseModel):
    status: Literal["ok"]


@dataclass(frozen=True)
class Services:
    """Everything the routes need, built once at startup (see `lifespan`)."""

    sessions: SessionFactory
    recorder: TaskRecorder
    # None when the LLM provider is not configured (e.g. no API key): POST /tasks is off.
    agent: Agent | None


def get_services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


ServicesDep = Annotated[Services, Depends(get_services)]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    engine = create_engine(settings.database_url)
    sessions = create_session_factory(engine)
    readonly_engine = (
        create_engine(settings.database_readonly_url) if settings.database_readonly_url else None
    )
    readonly_sessions = create_session_factory(readonly_engine) if readonly_engine else None

    llm: LLMProvider | None
    try:
        llm = create_provider(settings)
    except ValueError:
        # The history stays readable; only running new tasks is unavailable.
        logger.exception("LLM provider is not configured: POST /tasks is disabled.")
        llm = None

    # One HTTP client shared by all tools; the registry also bounds each tool call.
    async with httpx.AsyncClient(timeout=settings.tool_timeout_seconds) as http:
        tools = create_tool_registry(settings, http, sessions, readonly_sessions)
        app.state.services = Services(
            sessions=sessions,
            recorder=TaskRecorder(sessions, pricing=Pricing.from_settings(settings)),
            agent=(
                Agent(llm, tools, limits=AgentLimits.from_settings(settings))
                if llm is not None
                else None
            ),
        )
        try:
            yield
        finally:
            if llm is not None:
                await llm.aclose()
            await engine.dispose()
            if readonly_engine is not None:
                await readonly_engine.dispose()


def sse_message(event: str, data: str, *, event_id: str | None = None) -> str:
    """One Server-Sent Events message. `data` is JSON, so it fits on one line."""
    lines = [f"id: {event_id}"] if event_id is not None else []
    lines += [f"event: {event}", f"data: {data}"]
    return "\n".join(lines) + "\n\n"


async def stream_run(
    recorder: TaskRecorder, task_id: uuid.UUID | None, agent: Agent, request: str
) -> AsyncIterator[str]:
    """The SSE stream of one run: the task id first, then every agent event as it happens.

    If the client disconnects, the run is cancelled and its task stays `running`
    (= interrupted).
    """
    started = TaskStarted(
        task_id=task_id,
        max_steps=agent.limits.max_steps,
        max_tokens=agent.limits.max_tokens,
        input_price_per_mtok=recorder.pricing.input_per_mtok,
        output_price_per_mtok=recorder.pricing.output_per_mtok,
    )
    yield sse_message("task", started.model_dump_json())
    async with aclosing(recorder.record(task_id, agent, request)) as events:
        position = 0
        async for event in events:
            yield sse_message(event.type, event.model_dump_json(), event_id=str(position))
            position += 1


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="TravelAgent AI", version="0.1.0", lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(SQLAlchemyError)
    @app.exception_handler(OSError)  # e.g. PostgreSQL refusing the connection
    async def database_unavailable(request: Request, exc: Exception) -> JSONResponse:
        logger.error("Database error on %s %s", request.method, request.url.path, exc_info=exc)
        return JSONResponse(status_code=503, content={"detail": "Base de données indisponible."})

    @app.get("/health")
    async def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.post(
        "/tasks",
        response_class=StreamingResponse,
        responses={200: {"content": {"text/event-stream": {}}}},
    )
    async def create_task(body: TaskCreate, services: ServicesDep) -> StreamingResponse:
        """Run the agent on the request and stream its events (Server-Sent Events)."""
        agent = services.agent
        if agent is None:
            raise HTTPException(
                status_code=503,
                detail="Le modèle de langage n'est pas configuré (voir LLM_PROVIDER et la clé "
                "d'API).",
            )
        # Created before streaming, so the id is the first thing the client receives.
        task_id = await services.recorder.create_task(agent, body.request)
        return StreamingResponse(
            stream_run(services.recorder, task_id, agent, body.request),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )

    @app.get("/tasks")
    async def list_tasks(
        services: ServicesDep,
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        offset: Annotated[int, Query(ge=0)] = 0,
        status: TaskStatus | None = None,
    ) -> TaskList:
        """Past tasks, newest first."""
        query = select(Task)
        if status is not None:
            query = query.where(Task.status == status)
        async with services.sessions() as session:
            total = await session.scalar(select(func.count()).select_from(query.subquery()))
            tasks = await session.scalars(
                query.order_by(Task.created_at.desc(), Task.id).limit(limit).offset(offset)
            )
            items = [TaskSummary.model_validate(task) for task in tasks]
        return TaskList(items=items, total=total or 0, limit=limit, offset=offset)

    @app.get("/tasks/{task_id}")
    async def get_task(task_id: uuid.UUID, services: ServicesDep) -> TaskDetail:
        """One task with every event of its run, in order."""
        async with services.sessions() as session:
            task = await session.get(Task, task_id)
            if task is None:
                raise HTTPException(status_code=404, detail="Tâche introuvable.")
            payloads = await session.scalars(
                select(Step.payload).where(Step.task_id == task_id).order_by(Step.position)
            )
            steps = AgentEventAdapter.validate_python(list(payloads))
        return TaskDetail.model_validate(task).model_copy(update={"steps": steps})

    return app


app = create_app()

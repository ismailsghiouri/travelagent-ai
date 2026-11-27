"""Request and response bodies of the HTTP API (mirrored by the frontend's types)."""

import datetime as dt
import uuid

from pydantic import BaseModel, ConfigDict, Field

from app.agent.events import AgentEvent
from app.db.models import TaskStatus


class TaskCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    request: str = Field(min_length=1, max_length=2000, description="The user's request.")


class TaskStarted(BaseModel):
    """First event of the stream of POST /tasks.

    Besides the task id, it carries the limits and prices of the run so the UI can show
    the step count and the estimated cost live, before the task is finished.
    """

    # None when the database is unavailable: the run goes on but is not recorded.
    task_id: uuid.UUID | None
    max_steps: int
    max_tokens: int
    input_price_per_mtok: float
    output_price_per_mtok: float


class TaskSummary(BaseModel):
    """One task in the history, without its steps."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    request: str
    status: TaskStatus
    error_code: str | None
    llm_provider: str
    llm_model: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    duration_ms: float | None
    created_at: dt.datetime
    finished_at: dt.datetime | None


class TaskList(BaseModel):
    items: list[TaskSummary]
    total: int
    limit: int
    offset: int


class TaskDetail(TaskSummary):
    final_answer: str | None
    error_message: str | None
    # Every event of the run, in order, exactly as they were streamed.
    steps: list[AgentEvent] = Field(default_factory=list)

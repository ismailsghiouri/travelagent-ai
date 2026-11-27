"""SQLAlchemy models. The schema itself is created by the Alembic migrations."""

import datetime as dt
import uuid
from typing import Literal, get_args

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from app.llm.types import JsonObject

TaskStatus = Literal["running", "completed", "failed"]
TASK_STATUSES: tuple[str, ...] = get_args(TaskStatus)

SavedItemKind = Literal["hotel", "restaurant", "place", "activity", "transport", "other"]
SAVED_ITEM_KINDS: tuple[str, ...] = get_args(SavedItemKind)


def _in(column: str, values: tuple[str, ...]) -> str:
    """SQL check `column IN ('a', 'b')` for a fixed list of known values."""
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


class Base(DeclarativeBase):
    pass


class ToolCacheEntry(Base):
    """One cached tool result: same tool + same arguments -> same content until expiry."""

    __tablename__ = "tool_cache"

    # sha256 of the tool name and its canonical JSON arguments (see app.tools.cache).
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    tool_name: Mapped[str] = mapped_column(String(64), index=True)
    # Kept for debugging only: lookups always go through `key`.
    arguments: Mapped[JsonObject] = mapped_column(JSON)
    # Serialized tool output, exactly as it was sent to the LLM (before truncation).
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), index=True)


class Task(Base):
    """One user request and the outcome of the agent run that handled it."""

    __tablename__ = "tasks"
    __table_args__ = (CheckConstraint(_in("status", TASK_STATUSES), name="ck_tasks_status"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    request: Mapped[str] = mapped_column(Text)
    # "running" until the last event; a task still "running" later was interrupted.
    status: Mapped[str] = mapped_column(String(16), index=True)
    final_answer: Mapped[str | None] = mapped_column(Text)
    # Set when the run stopped without an answer (see app.agent.events.ErrorCode).
    error_code: Mapped[str | None] = mapped_column(String(32))
    error_message: Mapped[str | None] = mapped_column(Text)
    llm_provider: Mapped[str] = mapped_column(String(32))
    llm_model: Mapped[str] = mapped_column(String(100))
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    # Estimate from the configured price per token, not an invoice.
    estimated_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    duration_ms: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), index=True)
    finished_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))


class Step(Base):
    """One event of an agent run (thought, tool call, tool result, answer or error)."""

    __tablename__ = "steps"
    __table_args__ = (UniqueConstraint("task_id", "position", name="uq_steps_task_position"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    task_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("tasks.id", ondelete="CASCADE"), index=True
    )
    # Order of the event within the task (0-based); several events share one `step`.
    position: Mapped[int] = mapped_column(Integer)
    # Loop iteration (1-based): one LLM call and the tools it requested.
    step: Mapped[int] = mapped_column(Integer)
    # Event type: thought, tool_call, tool_result, final_answer, error.
    type: Mapped[str] = mapped_column(String(32))
    # Copied out of the payload so the history is easy to query with plain SQL.
    tool_name: Mapped[str | None] = mapped_column(String(64), index=True)
    duration_ms: Mapped[float | None] = mapped_column(Float)
    # The whole event as JSON (see AgentEventAdapter), so the run can be replayed in the UI.
    payload: Mapped[JsonObject] = mapped_column(JSON)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True))


class SavedItem(Base):
    """A hotel, place, etc. the agent chose to keep for the user (via the save_item tool)."""

    __tablename__ = "saved_items"
    __table_args__ = (CheckConstraint(_in("kind", SAVED_ITEM_KINDS), name="ck_saved_items_kind"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    # The task during which it was saved; kept (as NULL) if the task is deleted.
    task_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("tasks.id", ondelete="SET NULL"), index=True
    )
    kind: Mapped[str] = mapped_column(String(16), index=True)
    name: Mapped[str] = mapped_column(String(200))
    city: Mapped[str | None] = mapped_column(String(100), index=True)
    address: Mapped[str | None] = mapped_column(Text)
    url: Mapped[str | None] = mapped_column(Text)
    price: Mapped[float | None] = mapped_column(Float)
    currency: Mapped[str | None] = mapped_column(String(3))
    latitude: Mapped[float | None] = mapped_column(Float)
    longitude: Mapped[float | None] = mapped_column(Float)
    notes: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), index=True)

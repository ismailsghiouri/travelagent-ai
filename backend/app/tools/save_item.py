"""save_item: let the agent keep a hotel, place, restaurant... it found for the user.

Items go to the saved_items table, linked to the task being run. The registry is shared by
all runs, so the id of the current task cannot be given to the tool's constructor: the
task recorder sets it in `current_task_id`, a ContextVar, which asyncio copies into the
tasks that run the tools of that run (and only that run).
"""

import datetime as dt
import uuid
from collections.abc import Callable
from contextvars import ContextVar
from typing import Annotated

from pydantic import BaseModel, BeforeValidator, Field, HttpUrl
from sqlalchemy.exc import SQLAlchemyError

from app.db.models import SavedItem, SavedItemKind
from app.db.session import SessionFactory
from app.tools.base import Tool, ToolError

current_task_id: ContextVar[uuid.UUID | None] = ContextVar("current_task_id", default=None)


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def _upper(value: object) -> object:
    return value.strip().upper() if isinstance(value, str) else value


class SaveItemArgs(BaseModel):
    kind: SavedItemKind = Field(description="What the item is.")
    name: str = Field(min_length=1, max_length=200, description="Name of the item.")
    city: str | None = Field(default=None, max_length=100, description="City, e.g. Paris.")
    address: str | None = Field(default=None, max_length=500)
    url: HttpUrl | None = Field(default=None, description="Source or booking page.")
    price: float | None = Field(
        default=None, ge=0, description="Price found by a tool (e.g. per night for a hotel)."
    )
    currency: Annotated[str | None, BeforeValidator(_upper)] = Field(
        default=None, pattern=r"^[A-Z]{3}$", description="ISO 4217 code of the price, e.g. EUR."
    )
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    notes: str | None = Field(
        default=None,
        max_length=1000,
        description="Why it is worth keeping: dates, conditions, pros and cons.",
    )


class SavedItemRef(BaseModel):
    saved: bool
    id: int
    name: str


class SaveItemTool(Tool[SaveItemArgs]):
    name = "save_item"
    description = (
        "Save an item (hotel, restaurant, place, activity, transport) that is relevant for "
        "the user, so it can be found again in later conversations with query_database. "
        "Only save items the user would want to keep (e.g. the best options of a "
        "comparison), with facts that come from tool results: never invent a price or an "
        "address."
    )
    args_model = SaveItemArgs
    # It writes: running it again must save again, never answer from the cache.
    cacheable = False

    def __init__(
        self, sessions: SessionFactory, *, now: Callable[[], dt.datetime] = _utcnow
    ) -> None:
        self._sessions = sessions
        self._now = now

    async def run(self, args: SaveItemArgs) -> SavedItemRef:
        item = SavedItem(
            task_id=current_task_id.get(),
            kind=args.kind,
            name=args.name,
            city=args.city,
            address=args.address,
            url=str(args.url) if args.url is not None else None,
            price=args.price,
            currency=args.currency,
            latitude=args.latitude,
            longitude=args.longitude,
            notes=args.notes,
            created_at=self._now(),
        )
        try:
            async with self._sessions() as session:
                session.add(item)
                await session.commit()
        except SQLAlchemyError as exc:
            raise ToolError("The item could not be saved: the database is unavailable.") from exc
        return SavedItemRef(saved=True, id=item.id, name=item.name)

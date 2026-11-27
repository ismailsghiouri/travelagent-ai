import datetime as dt
import json
import uuid

import pytest
from pydantic import ValidationError
from sqlalchemy import select

from app.db.models import SavedItem, Task
from app.db.session import SessionFactory
from app.llm import ToolCall
from app.tools import SaveItemTool, ToolError, ToolRegistry
from app.tools.save_item import SaveItemArgs, current_task_id

T0 = dt.datetime(2026, 10, 11, 12, 0, tzinfo=dt.UTC)


async def _saved(sessions: SessionFactory) -> list[SavedItem]:
    async with sessions() as session:
        return list((await session.execute(select(SavedItem))).scalars())


async def test_saves_the_item(sessions: SessionFactory) -> None:
    tool = SaveItemTool(sessions, now=lambda: T0)

    ref = await tool.run(
        SaveItemArgs.model_validate(
            {
                "kind": "hotel",
                "name": "Hôtel du Louvre",
                "city": "Paris",
                "url": "https://example.com/louvre",
                "price": 210,
                "currency": "eur",
                "notes": "Le moins cher du comparatif.",
            }
        )
    )

    [item] = await _saved(sessions)
    assert (ref.saved, ref.id, ref.name) == (True, item.id, "Hôtel du Louvre")
    assert (item.kind, item.city, item.price, item.currency) == ("hotel", "Paris", 210.0, "EUR")
    assert item.url == "https://example.com/louvre"
    assert item.task_id is None
    assert item.created_at.replace(tzinfo=dt.UTC) == T0


async def test_links_the_item_to_the_current_task(sessions: SessionFactory) -> None:
    task_id = uuid.uuid4()
    async with sessions() as session:
        session.add(
            Task(
                id=task_id,
                request="r",
                status="running",
                llm_provider="fake",
                llm_model="m",
                input_tokens=0,
                output_tokens=0,
                estimated_cost_usd=0.0,
                created_at=T0,
            )
        )
        await session.commit()
    registry = ToolRegistry([SaveItemTool(sessions)])
    call = ToolCall(name="save_item", arguments={"kind": "place", "name": "Musée d'Orsay"})

    token = current_task_id.set(task_id)
    try:
        result = await registry.execute(call)
    finally:
        current_task_id.reset(token)

    assert result.ok, result.content
    [item] = await _saved(sessions)
    assert item.task_id == task_id


@pytest.mark.parametrize(
    "arguments",
    [
        {"kind": "castle", "name": "X"},
        {"kind": "hotel", "name": ""},
        {"kind": "hotel", "name": "X", "currency": "euros"},
        {"kind": "hotel", "name": "X", "price": -1},
        {"kind": "hotel", "name": "X", "url": "not a url"},
    ],
)
def test_rejects_invalid_arguments(arguments: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        SaveItemArgs.model_validate(arguments)


async def test_database_errors_become_tool_errors(empty_sessions: SessionFactory) -> None:
    tool = SaveItemTool(empty_sessions)

    with pytest.raises(ToolError, match="could not be saved"):
        await tool.run(SaveItemArgs(kind="hotel", name="X"))


async def test_is_never_cached(sessions: SessionFactory) -> None:
    registry = ToolRegistry([SaveItemTool(sessions)])
    call = ToolCall(name="save_item", arguments={"kind": "hotel", "name": "X"})

    first = await registry.execute(call)
    second = await registry.execute(call)

    assert json.loads(first.content)["id"] != json.loads(second.content)["id"]
    assert len(await _saved(sessions)) == 2

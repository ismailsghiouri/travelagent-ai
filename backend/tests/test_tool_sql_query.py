"""query_database: the SELECT-only check, and execution on SQLite standing in for PostgreSQL.

The read-only role and the READ ONLY transaction are PostgreSQL features; here we test the
query check (the layer that does not depend on the database) and the tool's behavior.
"""

import datetime as dt
import json
import uuid

import pytest

from app.db.models import SavedItem, Task
from app.db.session import SessionFactory
from app.llm import ToolCall
from app.tools import QueryDatabaseTool, ToolError, ToolRegistry
from app.tools.sql_query import MAX_ROWS, QueryArgs, check_select

T0 = dt.datetime(2026, 10, 11, 12, 0, tzinfo=dt.UTC)

# --- check_select -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM saved_items",
        "  select name from saved_items where kind = 'hotel';  ",
        "WITH h AS (SELECT * FROM saved_items) SELECT name FROM h",
        # Forbidden words inside literals, quoted identifiers or comments are not SQL.
        "SELECT * FROM saved_items WHERE notes LIKE '%delete%' OR name = 'Drop; Inn'",
        'SELECT name AS "update" FROM saved_items',
        "SELECT name FROM saved_items -- insert a comment\n",
        "SELECT /* drop */ name FROM saved_items",
        "SELECT $$; delete$$ AS text",
        # Words that only contain a forbidden keyword.
        "SELECT created_at, updated_at, settings FROM tasks",
    ],
)
def test_accepts_select_queries(sql: str) -> None:
    query = check_select(sql)

    assert not query.endswith(";")
    assert query == query.strip()


@pytest.mark.parametrize(
    ("sql", "message"),
    [
        ("", "empty"),
        ("  ;  ", "empty"),
        ("-- only a comment", "empty"),
        ("DELETE FROM saved_items", "Only SELECT"),
        ("UPDATE tasks SET status = 'failed'", "Only SELECT"),
        ("DROP TABLE tasks", "Only SELECT"),
        ("EXPLAIN ANALYZE SELECT 1", "Only SELECT"),
        ("SELECT 1; DROP TABLE tasks", "one statement"),
        ("SELECT 1; SELECT 2", "one statement"),
        ("SELECT * INTO copy FROM tasks", "INTO"),
        ("SELECT * FROM tasks FOR UPDATE", "UPDATE"),
        ("WITH d AS (DELETE FROM tasks RETURNING *) SELECT * FROM d", "DELETE"),
        ("SELECT set_config('x', 'y', false); SET ROLE postgres", "one statement"),
        ("select 1 /* ok */ ; insert into tasks default values", "one statement"),
    ],
)
def test_refuses_anything_but_one_select(sql: str, message: str) -> None:
    with pytest.raises(ToolError, match=message):
        check_select(sql)


# --- Execution --------------------------------------------------------------------------


async def _add_items(sessions: SessionFactory, count: int) -> None:
    task = Task(
        id=uuid.uuid4(),
        request="Hôtels à Paris",
        status="completed",
        llm_provider="fake",
        llm_model="fake-model",
        input_tokens=10,
        output_tokens=5,
        estimated_cost_usd=0.0,
        created_at=T0,
    )
    async with sessions() as session:
        session.add(task)
        session.add_all(
            SavedItem(
                task_id=task.id,
                kind="hotel",
                name=f"Hôtel {i}",
                city="Paris",
                price=100.0 + i,
                currency="EUR",
                created_at=T0,
            )
            for i in range(count)
        )
        await session.commit()


async def test_returns_columns_and_rows(sessions: SessionFactory) -> None:
    await _add_items(sessions, 2)
    tool = QueryDatabaseTool(sessions)

    result = await tool.run(
        QueryArgs(
            sql="SELECT name, price, currency FROM saved_items "
            "WHERE city = 'Paris' AND notes IS NULL ORDER BY price DESC;"
        )
    )

    assert result.columns == ["name", "price", "currency"]
    assert result.rows == [["Hôtel 1", 101.0, "EUR"], ["Hôtel 0", 100.0, "EUR"]]
    assert (result.row_count, result.truncated) == (2, False)


async def test_colons_in_literals_are_not_bind_parameters(sessions: SessionFactory) -> None:
    result = await QueryDatabaseTool(sessions).run(QueryArgs(sql="SELECT '10:30' AS t"))

    assert result.rows == [["10:30"]]


async def test_rows_are_capped(sessions: SessionFactory) -> None:
    await _add_items(sessions, MAX_ROWS + 5)

    result = await QueryDatabaseTool(sessions).run(QueryArgs(sql="SELECT id FROM saved_items"))

    assert result.row_count == MAX_ROWS
    assert len(result.rows) == MAX_ROWS
    assert result.truncated


async def test_sql_errors_are_reported_to_the_llm(sessions: SessionFactory) -> None:
    with pytest.raises(ToolError, match=r"The query failed: .*no_such_column"):
        await QueryDatabaseTool(sessions).run(
            QueryArgs(sql="SELECT no_such_column FROM saved_items")
        )


async def test_refused_queries_never_reach_the_database(sessions: SessionFactory) -> None:
    await _add_items(sessions, 1)
    registry = ToolRegistry([QueryDatabaseTool(sessions)])

    result = await registry.execute(
        ToolCall(name="query_database", arguments={"sql": "DELETE FROM saved_items"})
    )

    assert not result.ok
    assert "Only SELECT" in json.loads(result.content)["error"]
    still_there = await QueryDatabaseTool(sessions).run(
        QueryArgs(sql="SELECT COUNT(*) FROM saved_items")
    )
    assert still_there.rows == [[1]]


def test_is_never_cached() -> None:
    assert QueryDatabaseTool.cacheable is False

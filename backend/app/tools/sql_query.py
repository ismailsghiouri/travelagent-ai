"""query_database: read-only SQL over the agent's own history and saved items.

Three independent layers keep it read-only:
1. The connection uses a PostgreSQL role that can only SELECT from tasks, steps and
   saved_items (see app.db.readonly_role).
2. The query is checked before it is sent: one statement, starting with SELECT or WITH,
   without any keyword that writes or changes the session.
3. It runs inside a READ ONLY transaction, with a statement timeout, wrapped as a subquery
   with a LIMIT (PostgreSQL also refuses a data-modifying WITH inside a subquery). The
   transaction is always rolled back.
"""

import datetime as dt
import json
import re
import uuid
from decimal import Decimal

from pydantic import BaseModel, Field, JsonValue
from sqlalchemy.exc import DBAPIError, SQLAlchemyError

from app.db.session import SessionFactory
from app.tools.base import Tool, ToolError

MAX_ROWS = 50
STATEMENT_TIMEOUT_MS = 5000
MAX_CELL_CHARS = 500

# String literals, quoted identifiers, dollar-quoted strings and comments: their content
# is not SQL, so it is blanked out before looking for keywords (no false positive on
# WHERE notes LIKE '%delete%').
_NON_CODE = re.compile(
    r"""'(?:[^']|'')*'|"(?:[^"]|"")*"|\$(\w*)\$.*?\$\1\$|--[^\n]*|/\*.*?\*/""",
    re.DOTALL,
)
_FORBIDDEN_KEYWORDS = (
    "insert|update|delete|merge|upsert|truncate|drop|alter|create|grant|revoke|comment|"
    "copy|call|do|execute|prepare|deallocate|lock|vacuum|analyze|cluster|reindex|refresh|"
    "set|reset|discard|listen|notify|unlisten|into|checkpoint|load|import"
)
_FORBIDDEN = re.compile(rf"\b({_FORBIDDEN_KEYWORDS})\b", re.IGNORECASE)
_FIRST_WORD = re.compile(r"^\s*(\w+)")


def check_select(sql: str) -> str:
    """Return the query without its trailing semicolons, or raise ToolError if refused."""
    query = sql.strip().rstrip(";").strip()
    code = _NON_CODE.sub(" ", query)
    if not code.strip():
        raise ToolError("The query is empty.")
    if ";" in code:
        raise ToolError("Only one statement is allowed (no ';' inside the query).")
    first = _FIRST_WORD.match(code)
    if first is None or first.group(1).lower() not in ("select", "with"):
        raise ToolError("Only SELECT queries are allowed (the query must start with SELECT).")
    forbidden = _FORBIDDEN.search(code)
    if forbidden is not None:
        raise ToolError(
            f"Keyword {forbidden.group(1).upper()} is not allowed: this database is read-only."
        )
    return query


def _limited(query: str) -> str:
    # Newline before ")": a trailing "-- comment" in the query must not swallow it.
    # One extra row tells whether the result was truncated.
    return f"SELECT * FROM (\n{query}\n) AS agent_query LIMIT {MAX_ROWS + 1}"


def _cell(value: object) -> JsonValue:
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, dt.datetime | dt.date | dt.time):
        return value.isoformat()
    if isinstance(value, uuid.UUID):
        return str(value)
    # JSON columns (steps.payload) may come back already decoded, depending on the driver.
    text = json.dumps(value, default=str) if isinstance(value, dict | list) else str(value)
    return text[:MAX_CELL_CHARS]


class QueryArgs(BaseModel):
    sql: str = Field(
        min_length=1,
        max_length=4000,
        description="One PostgreSQL SELECT statement (WITH ... SELECT is also accepted).",
    )


class QueryResult(BaseModel):
    columns: list[str]
    rows: list[list[JsonValue]]
    row_count: int
    # True when more than MAX_ROWS rows matched: refine the query (WHERE, ORDER BY, LIMIT).
    truncated: bool


class QueryDatabaseTool(Tool[QueryArgs]):
    name = "query_database"
    description = (
        "Run a read-only SQL query (PostgreSQL, SELECT only) on the history of past "
        "requests and on the items saved with save_item. Use it when the user refers to a "
        "previous search or asks what was saved. At most "
        f"{MAX_ROWS} rows are returned. Tables:\n"
        "- tasks(id uuid, request text, status 'running'|'completed'|'failed', "
        "final_answer text, error_code, error_message, llm_provider, llm_model, "
        "input_tokens int, output_tokens int, estimated_cost_usd float, duration_ms float, "
        "created_at timestamptz, finished_at timestamptz)\n"
        "- steps(id int, task_id uuid -> tasks.id, position int, step int, type "
        "'thought'|'tool_call'|'tool_result'|'final_answer'|'error', tool_name text, "
        "duration_ms float, payload json, created_at timestamptz)\n"
        "- saved_items(id int, task_id uuid -> tasks.id, kind "
        "'hotel'|'restaurant'|'place'|'activity'|'transport'|'other', name text, city "
        "text, address text, url text, price float, currency char(3), latitude float, "
        "longitude float, notes text, created_at timestamptz)\n"
        "Example: SELECT name, city, price, currency FROM saved_items WHERE kind = 'hotel' "
        "AND city ILIKE 'paris' ORDER BY created_at DESC"
    )
    args_model = QueryArgs
    # The history changes with every run: a cached answer would be stale.
    cacheable = False

    def __init__(self, sessions: SessionFactory) -> None:
        # Must be bound to the read-only role (DATABASE_READONLY_URL).
        self._sessions = sessions

    async def run(self, args: QueryArgs) -> QueryResult:
        query = check_select(args.sql)
        try:
            async with self._sessions() as session:
                connection = await session.connection()
                if connection.dialect.name == "postgresql":
                    await connection.exec_driver_sql("SET TRANSACTION READ ONLY")
                    await connection.exec_driver_sql(
                        f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}"
                    )
                # Sent as-is to the driver: no bind-parameter parsing of ':' in the query.
                result = await connection.exec_driver_sql(_limited(query))
                columns = list(result.keys())
                rows = result.fetchall()
                await session.rollback()
        except DBAPIError as exc:
            # The database's own message (syntax error, unknown column, permission
            # denied...) is what the LLM needs to fix its query.
            raise ToolError(f"The query failed: {str(exc.orig).strip()[:500]}") from exc
        except SQLAlchemyError as exc:
            raise ToolError("The database is unavailable.") from exc

        return QueryResult(
            columns=columns,
            rows=[[_cell(value) for value in row] for row in rows[:MAX_ROWS]],
            row_count=min(len(rows), MAX_ROWS),
            truncated=len(rows) > MAX_ROWS,
        )

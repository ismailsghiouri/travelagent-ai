"""Create or update the read-only PostgreSQL role used by the query_database tool.

Run after the migrations (`python -m app.db.readonly_role`); the Docker image does it at
startup. It is idempotent: the role, its password and its grants are brought in line with
DATABASE_READONLY_URL on every run. It is not an Alembic migration because a migration runs
once, so a password changed in .env would never be applied.

The role can only log in and SELECT from the tables the agent may read. As defense in
depth, its transactions are read-only by default and its statements time out.
"""

import asyncio
import logging

from sqlalchemy import text
from sqlalchemy.engine import Dialect, make_url

from app.config import Settings, get_settings
from app.db.session import create_engine

logger = logging.getLogger(__name__)

# Tables the agent may read. tool_cache is left out: it is an implementation detail.
READABLE_TABLES = ("tasks", "steps", "saved_items")
STATEMENT_TIMEOUT = "5s"


def readonly_role_statements(
    dialect: Dialect, *, role: str, password: str, database: str, exists: bool
) -> list[str]:
    """SQL that creates (or updates) `role` with read access to READABLE_TABLES only."""
    quote = dialect.identifier_preparer.quote
    name = quote(role)
    # DDL takes no bind parameters: the password is inlined as an escaped SQL literal.
    literal = "'" + password.replace("'", "''") + "'"
    verb = "ALTER" if exists else "CREATE"
    tables = ", ".join(quote(table) for table in READABLE_TABLES)
    return [
        f"{verb} ROLE {name} WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT "
        f"PASSWORD {literal}",
        f"ALTER ROLE {name} SET default_transaction_read_only = on",
        f"ALTER ROLE {name} SET statement_timeout = '{STATEMENT_TIMEOUT}'",
        f"GRANT CONNECT ON DATABASE {quote(database)} TO {name}",
        f"GRANT USAGE ON SCHEMA public TO {name}",
        f"GRANT SELECT ON {tables} TO {name}",
    ]


async def sync_readonly_role(settings: Settings) -> None:
    if not settings.database_readonly_url:
        logger.warning("DATABASE_READONLY_URL is not set: query_database will be disabled.")
        return
    readonly = make_url(settings.database_readonly_url)
    owner = make_url(settings.database_url)
    if not readonly.username or not readonly.password:
        raise ValueError("DATABASE_READONLY_URL must contain a user name and a password.")
    if readonly.username == owner.username:
        raise ValueError("DATABASE_READONLY_URL must use another role than DATABASE_URL.")

    # Connects as the owner of the tables, which must be allowed to create roles.
    engine = create_engine(settings.database_url)
    try:
        async with engine.begin() as connection:
            exists = (
                await connection.execute(
                    text("SELECT 1 FROM pg_roles WHERE rolname = :name"),
                    {"name": readonly.username},
                )
            ).scalar() is not None
            database = (await connection.execute(text("SELECT current_database()"))).scalar_one()
            for statement in readonly_role_statements(
                connection.dialect,
                role=readonly.username,
                password=readonly.password,
                database=database,
                exists=exists,
            ):
                await connection.exec_driver_sql(statement)
    finally:
        await engine.dispose()
    logger.info("Read-only role %s is up to date.", readonly.username)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    asyncio.run(sync_readonly_role(get_settings()))

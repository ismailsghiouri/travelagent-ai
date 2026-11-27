"""SQL of the read-only role. Running it needs PostgreSQL, so only the statements are tested."""

import pytest
from sqlalchemy.dialects import postgresql

from app.config import Settings
from app.db.readonly_role import readonly_role_statements, sync_readonly_role


def _statements(*, password: str = "secret", exists: bool = False) -> list[str]:
    return readonly_role_statements(
        postgresql.dialect(),
        role="travelagent_ro",
        password=password,
        database="travelagent",
        exists=exists,
    )


def test_creates_a_login_role_with_select_on_the_agent_tables_only() -> None:
    statements = _statements()

    assert statements[0].startswith("CREATE ROLE travelagent_ro WITH LOGIN NOSUPERUSER")
    assert "ALTER ROLE travelagent_ro SET default_transaction_read_only = on" in statements
    assert statements[-1] == "GRANT SELECT ON tasks, steps, saved_items TO travelagent_ro"
    # Only SELECT is granted on tables, and never on the tool cache.
    grants = [s for s in statements if s.startswith("GRANT")]
    assert all("INSERT" not in s and "UPDATE" not in s and "tool_cache" not in s for s in grants)


def test_updates_an_existing_role() -> None:
    assert _statements(exists=True)[0].startswith("ALTER ROLE travelagent_ro WITH LOGIN")


def test_password_is_escaped() -> None:
    assert "PASSWORD 'it''s; DROP ROLE x'" in _statements(password="it's; DROP ROLE x")[0]


async def test_refuses_the_owner_role_as_read_only_role() -> None:
    settings = Settings(
        _env_file=None,
        database_url="postgresql+asyncpg://travelagent:pw@localhost/travelagent",
        database_readonly_url="postgresql+asyncpg://travelagent:pw@localhost/travelagent",
    )

    with pytest.raises(ValueError, match="another role"):
        await sync_readonly_role(settings)

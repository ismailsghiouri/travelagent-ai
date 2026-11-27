"""Shared fixtures. A temporary SQLite database stands in for PostgreSQL."""

from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from app.db.models import Base
from app.db.session import SessionFactory, create_engine, create_session_factory


@pytest.fixture
async def sessions(tmp_path: Path) -> AsyncIterator[SessionFactory]:
    """Sessions on a fresh database with every table created."""
    engine = create_engine(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    yield create_session_factory(engine)
    await engine.dispose()


@pytest.fixture
async def empty_sessions(tmp_path: Path) -> AsyncIterator[SessionFactory]:
    """Sessions on a database without tables: every query fails, as when it is down."""
    engine = create_engine(f"sqlite+aiosqlite:///{tmp_path / 'empty.db'}")
    yield create_session_factory(engine)
    await engine.dispose()

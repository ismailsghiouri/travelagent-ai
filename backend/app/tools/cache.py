"""Database cache of tool results: same tool + same arguments = cached answer until expiry.

The key is a hash of the tool name and of the *validated* arguments serialized as canonical
JSON (sorted keys, defaults filled in), so `{"city": "Paris"}` and `{"city": "Paris",
"limit": 10}` share an entry when 10 is the default. Only successful results are stored.

The cache is best-effort: if the database is down or slow, a lookup is a miss and a write
is skipped, with a warning in the logs. It never makes a tool call fail.
"""

import asyncio
import datetime as dt
import hashlib
import json
import logging
from collections.abc import Callable

from pydantic import BaseModel
from sqlalchemy import select

from app.db.models import ToolCacheEntry
from app.db.session import SessionFactory

logger = logging.getLogger(__name__)

# A cache lookup must stay much faster than the tool it saves.
DEFAULT_OPERATION_TIMEOUT_SECONDS = 2.0


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def _canonical_arguments(args: BaseModel) -> str:
    return json.dumps(args.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)


def cache_key(tool_name: str, args: BaseModel) -> str:
    payload = f"{tool_name}\n{_canonical_arguments(args)}"
    return hashlib.sha256(payload.encode()).hexdigest()


class ToolCache:
    def __init__(
        self,
        sessions: SessionFactory,
        *,
        ttl_seconds: float,
        now: Callable[[], dt.datetime] = _utcnow,
        operation_timeout_seconds: float = DEFAULT_OPERATION_TIMEOUT_SECONDS,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive (disable the cache by not creating it)")
        self._sessions = sessions
        self._ttl = dt.timedelta(seconds=ttl_seconds)
        self._now = now
        self._timeout = operation_timeout_seconds

    async def get(self, tool_name: str, args: BaseModel) -> str | None:
        """Content of a fresh entry, or None (miss, expired, or database unavailable)."""
        key = cache_key(tool_name, args)
        query = select(ToolCacheEntry.content).where(
            ToolCacheEntry.key == key, ToolCacheEntry.expires_at > self._now()
        )
        try:
            async with asyncio.timeout(self._timeout), self._sessions() as session:
                return (await session.execute(query)).scalar_one_or_none()
        # Any failure of a best-effort cache is a miss; the tool will simply run.
        except Exception:
            logger.warning("Tool cache lookup failed for %s", tool_name, exc_info=True)
            return None

    async def set(self, tool_name: str, args: BaseModel, content: str) -> None:
        """Store (or refresh) the result of a successful call."""
        now = self._now()
        entry = ToolCacheEntry(
            key=cache_key(tool_name, args),
            tool_name=tool_name,
            arguments=args.model_dump(mode="json"),
            content=content,
            created_at=now,
            expires_at=now + self._ttl,
        )
        try:
            async with asyncio.timeout(self._timeout), self._sessions() as session:
                # merge = insert, or update the expired entry that has the same key.
                await session.merge(entry)
                await session.commit()
        except Exception:
            logger.warning("Tool cache write failed for %s", tool_name, exc_info=True)

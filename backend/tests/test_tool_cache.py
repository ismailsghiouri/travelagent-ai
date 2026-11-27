"""Tool result cache, on a temporary SQLite database standing in for PostgreSQL."""

import datetime as dt
import json
import logging

import httpx
import pytest
from pydantic import BaseModel, Field, JsonValue

from app.agent import Agent, ToolResultEvent
from app.config import Settings
from app.db.session import SessionFactory
from app.llm import ToolCall
from app.llm.fake import FakeProvider
from app.tools import Tool, ToolCache, ToolError, ToolRegistry, create_tool_registry
from app.tools.cache import cache_key

T0 = dt.datetime(2026, 10, 11, 12, 0, tzinfo=dt.UTC)


class FakeNow:
    def __init__(self) -> None:
        self.value = T0

    def __call__(self) -> dt.datetime:
        return self.value


class CityArgs(BaseModel):
    city: str
    limit: int = Field(default=10)


class CountingTool(Tool[CityArgs]):
    """Counts its runs; fails for 'Atlantis' so error results can be tested."""

    name = "lookup"
    description = "Look up a city."
    args_model = CityArgs

    def __init__(self) -> None:
        self.runs = 0

    async def run(self, args: CityArgs) -> dict[str, JsonValue]:
        self.runs += 1
        if args.city == "Atlantis":
            raise ToolError("City not found.")
        return {"city": args.city, "run": self.runs}


class UncachedTool(CountingTool):
    name = "uncached"
    cacheable = False


@pytest.fixture
def now() -> FakeNow:
    return FakeNow()


@pytest.fixture
def cache(sessions: SessionFactory, now: FakeNow) -> ToolCache:
    return ToolCache(sessions, ttl_seconds=600, now=now)


# --- Keys -------------------------------------------------------------------------------


def test_key_uses_validated_arguments() -> None:
    explicit = CityArgs.model_validate({"limit": 10, "city": "Paris"})
    with_default = CityArgs.model_validate({"city": "Paris"})

    assert cache_key("lookup", explicit) == cache_key("lookup", with_default)
    assert cache_key("lookup", with_default) != cache_key("other", with_default)
    assert cache_key("lookup", with_default) != cache_key("lookup", CityArgs(city="Lyon"))


# --- ToolCache --------------------------------------------------------------------------


async def test_miss_then_hit(cache: ToolCache) -> None:
    args = CityArgs(city="Paris")

    assert await cache.get("lookup", args) is None
    await cache.set("lookup", args, '{"city": "Paris"}')

    assert await cache.get("lookup", args) == '{"city": "Paris"}'


async def test_entries_expire_after_the_ttl(cache: ToolCache, now: FakeNow) -> None:
    args = CityArgs(city="Paris")
    await cache.set("lookup", args, "old")

    now.value = T0 + dt.timedelta(seconds=599)
    assert await cache.get("lookup", args) == "old"
    now.value = T0 + dt.timedelta(seconds=600)
    assert await cache.get("lookup", args) is None

    # Storing again replaces the expired entry with the same key.
    await cache.set("lookup", args, "new")
    assert await cache.get("lookup", args) == "new"


def test_ttl_must_be_positive(sessions: SessionFactory) -> None:
    with pytest.raises(ValueError, match="positive"):
        ToolCache(sessions, ttl_seconds=0)


async def test_database_errors_are_a_miss_not_a_failure(
    empty_sessions: SessionFactory, caplog: pytest.LogCaptureFixture
) -> None:
    # No tables: every query fails, as with a database that is down or not migrated.
    cache = ToolCache(empty_sessions, ttl_seconds=600)
    args = CityArgs(city="Paris")

    with caplog.at_level(logging.WARNING):
        await cache.set("lookup", args, "content")
        assert await cache.get("lookup", args) is None

    assert "Tool cache write failed for lookup" in caplog.text
    assert "Tool cache lookup failed for lookup" in caplog.text


# --- Through the registry ---------------------------------------------------------------


async def test_registry_serves_the_second_identical_call_from_cache(cache: ToolCache) -> None:
    tool = CountingTool()
    registry = ToolRegistry([tool], cache=cache)

    first = await registry.execute(ToolCall(name="lookup", arguments={"city": "Paris"}))
    second = await registry.execute(
        ToolCall(name="lookup", arguments={"city": "Paris", "limit": 10})
    )
    other = await registry.execute(ToolCall(name="lookup", arguments={"city": "Lyon"}))

    assert tool.runs == 2
    assert (first.ok, first.cached) == (True, False)
    assert (second.ok, second.cached) == (True, True)
    assert second.content == first.content
    # The call id always matches the new request, even for a cached result.
    assert second.tool_call_id != first.tool_call_id
    assert not other.cached


async def test_registry_reruns_the_tool_after_expiry(cache: ToolCache, now: FakeNow) -> None:
    tool = CountingTool()
    registry = ToolRegistry([tool], cache=cache)
    call = ToolCall(name="lookup", arguments={"city": "Paris"})

    await registry.execute(call)
    now.value = T0 + dt.timedelta(hours=1)
    result = await registry.execute(call)

    assert tool.runs == 2
    assert not result.cached
    assert json.loads(result.content)["run"] == 2


async def test_errors_are_not_cached(cache: ToolCache) -> None:
    tool = CountingTool()
    registry = ToolRegistry([tool], cache=cache)
    call = ToolCall(name="lookup", arguments={"city": "Atlantis"})

    await registry.execute(call)
    result = await registry.execute(call)

    assert tool.runs == 2
    assert not result.ok
    assert not result.cached


async def test_invalid_arguments_never_reach_the_cache(cache: ToolCache) -> None:
    registry = ToolRegistry([CountingTool()], cache=cache)

    result = await registry.execute(ToolCall(name="lookup", arguments={"limit": "x"}))

    assert not result.ok
    assert not result.cached


async def test_non_cacheable_tools_always_run(cache: ToolCache) -> None:
    tool = UncachedTool()
    registry = ToolRegistry([tool], cache=cache)
    call = ToolCall(name="uncached", arguments={"city": "Paris"})

    await registry.execute(call)
    result = await registry.execute(call)

    assert tool.runs == 2
    assert not result.cached


async def test_agent_events_report_cached_results(cache: ToolCache) -> None:
    registry = ToolRegistry([CountingTool()], cache=cache)
    call = {"name": "lookup", "arguments": {"city": "Paris"}}
    llm = FakeProvider(
        [
            [ToolCall.model_validate(call)],
            [ToolCall.model_validate(call | {"arguments": {"city": "Paris", "limit": 10}})],
            "Voici le résultat.",
        ]
    )

    run = await Agent(llm, registry, today=lambda: T0.date()).run_to_completion("Paris ?")

    results = [e for e in run.events if isinstance(e, ToolResultEvent)]
    assert [r.cached for r in results] == [False, True]
    assert run.final_answer == "Voici le résultat."


# --- Factory ----------------------------------------------------------------------------


async def test_factory_builds_all_tools(sessions: SessionFactory) -> None:
    async with httpx.AsyncClient() as client:
        registry = create_tool_registry(
            Settings(_env_file=None), client, sessions, readonly_sessions=sessions
        )

    assert registry.names == [
        "web_search",
        "fetch_page",
        "get_weather",
        "convert_currency",
        "find_places",
        "generate_report",
        "query_database",
        "save_item",
    ]
    assert registry.cache is not None


async def test_factory_without_database_offers_no_database_tools() -> None:
    async with httpx.AsyncClient() as client:
        registry = create_tool_registry(Settings(_env_file=None), client)

    assert "query_database" not in registry.names
    assert "save_item" not in registry.names


@pytest.mark.parametrize("with_sessions", [False, True])
async def test_factory_without_cache(sessions: SessionFactory, with_sessions: bool) -> None:
    # No database, or TOOL_CACHE_TTL_SECONDS=0: tools run without cache.
    settings = Settings(_env_file=None, tool_cache_ttl_seconds=0 if with_sessions else 3600)
    async with httpx.AsyncClient() as client:
        registry = create_tool_registry(settings, client, sessions if with_sessions else None)

    assert registry.cache is None

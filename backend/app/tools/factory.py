"""Build the tool registry offered to the agent, from settings."""

import httpx

from app.config import Settings
from app.db.session import SessionFactory
from app.tools.base import AnyTool, ToolRegistry
from app.tools.cache import ToolCache
from app.tools.currency import CurrencyTool
from app.tools.fetch_page import FetchPageTool
from app.tools.places import FindPlacesTool
from app.tools.report import GenerateReportTool
from app.tools.save_item import SaveItemTool
from app.tools.sql_query import QueryDatabaseTool
from app.tools.weather import WeatherTool
from app.tools.web_search import WebSearchTool


def create_tool_registry(
    settings: Settings,
    client: httpx.AsyncClient,
    sessions: SessionFactory | None = None,
    readonly_sessions: SessionFactory | None = None,
) -> ToolRegistry:
    """All tools, sharing one HTTP client.

    Without `sessions` (main database), results are not cached and save_item is not
    offered. Without `readonly_sessions` (read-only role), query_database is not offered:
    it never falls back to the main connection, which can write.
    """
    api_key = settings.tavily_api_key.get_secret_value() if settings.tavily_api_key else None
    cache = (
        ToolCache(sessions, ttl_seconds=settings.tool_cache_ttl_seconds)
        if sessions is not None and settings.tool_cache_ttl_seconds > 0
        else None
    )
    tools: list[AnyTool] = [
        WebSearchTool(client, api_key=api_key),
        FetchPageTool(
            client,
            user_agent=settings.nominatim_user_agent,
            max_chars=settings.fetch_page_max_chars,
        ),
        WeatherTool(client),
        CurrencyTool(client),
        # One instance per process, so the Nominatim rate limit is shared by all runs.
        FindPlacesTool(client, user_agent=settings.nominatim_user_agent),
        GenerateReportTool(),
    ]
    if readonly_sessions is not None:
        tools.append(QueryDatabaseTool(readonly_sessions))
    if sessions is not None:
        tools.append(SaveItemTool(sessions))
    return ToolRegistry(tools, default_timeout_seconds=settings.tool_timeout_seconds, cache=cache)

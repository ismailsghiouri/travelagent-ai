"""Tools the agent can call, and the registry that exposes them to the LLM."""

from app.tools.base import AnyTool, Tool, ToolError, ToolRegistry, ToolResult
from app.tools.cache import ToolCache
from app.tools.currency import CurrencyTool
from app.tools.factory import create_tool_registry
from app.tools.fetch_page import FetchPageTool
from app.tools.places import FindPlacesTool
from app.tools.report import GenerateReportTool
from app.tools.save_item import SaveItemTool
from app.tools.sql_query import QueryDatabaseTool
from app.tools.weather import WeatherTool
from app.tools.web_search import WebSearchTool

__all__ = [
    "AnyTool",
    "CurrencyTool",
    "FetchPageTool",
    "FindPlacesTool",
    "GenerateReportTool",
    "QueryDatabaseTool",
    "SaveItemTool",
    "Tool",
    "ToolCache",
    "ToolError",
    "ToolRegistry",
    "ToolResult",
    "WeatherTool",
    "WebSearchTool",
    "create_tool_registry",
]

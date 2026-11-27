"""web_search against a mocked Tavily API (respx): no real network call."""

import json
from collections.abc import AsyncIterator

import httpx
import pytest
import respx

from app.llm import ToolCall
from app.tools import ToolError, ToolRegistry
from app.tools.web_search import SEARCH_URL, WebSearchArgs, WebSearchTool

TAVILY_RESPONSE = {
    "query": "hôtel Paris Marais",
    "response_time": 0.8,
    "results": [
        {
            "title": "Hôtel du Marais - Site officiel",
            "url": "https://hotel-marais.example/fr",
            "content": "Chambres   doubles à partir de 140 €\n la nuit, au cœur du Marais.",
            "score": 0.91,
        },
        {
            "title": "",
            "url": "https://guide.example/paris/marais",
            "content": "Guide des hôtels du Marais.",
            "score": 0.75,
        },
    ],
}


@pytest.fixture
async def tool() -> AsyncIterator[WebSearchTool]:
    async with httpx.AsyncClient() as client:
        yield WebSearchTool(client, api_key="tvly-test-key")


@respx.mock
async def test_returns_title_url_and_snippet(tool: WebSearchTool) -> None:
    route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=TAVILY_RESPONSE))

    result = await tool.run(WebSearchArgs(query="hôtel Paris Marais", max_results=3))

    request = route.calls.last.request
    assert request.headers["Authorization"] == "Bearer tvly-test-key"
    body = json.loads(request.content)
    assert body["query"] == "hôtel Paris Marais"
    assert body["max_results"] == 3
    assert body["search_depth"] == "basic"

    assert result.query == "hôtel Paris Marais"
    first, second = result.results
    assert first.title == "Hôtel du Marais - Site officiel"
    assert first.url == "https://hotel-marais.example/fr"
    # Whitespace is collapsed so snippets stay compact in the LLM context.
    assert first.snippet == "Chambres doubles à partir de 140 € la nuit, au cœur du Marais."
    # A result without title falls back to its URL.
    assert second.title == "https://guide.example/paris/marais"


@respx.mock
async def test_long_snippets_are_cut_on_a_word(tool: WebSearchTool) -> None:
    long_text = "mot " * 300
    respx.post(SEARCH_URL).mock(
        return_value=httpx.Response(
            200,
            json={"results": [{"title": "T", "url": "https://a.example", "content": long_text}]},
        )
    )

    [result] = (await tool.run(WebSearchArgs(query="x"))).results

    assert len(result.snippet) <= 501
    assert result.snippet.endswith("mot…")


@respx.mock
async def test_no_results(tool: WebSearchTool) -> None:
    respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json={"results": []}))

    result = await tool.run(WebSearchArgs(query="zzzz introuvable"))

    assert result.results == []


async def test_missing_api_key_is_reported_without_calling_tavily() -> None:
    async with httpx.AsyncClient() as client, respx.mock(assert_all_called=False) as mock:
        route = mock.post(SEARCH_URL)
        tool = WebSearchTool(client, api_key=None)

        with pytest.raises(ToolError, match="TAVILY_API_KEY is missing"):
            await tool.run(WebSearchArgs(query="Paris"))
        assert not route.called


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (401, "API key was rejected"),
        (429, "rate limited"),
        (432, "quota is used up"),
        (433, "spending limit"),
    ],
)
@respx.mock
async def test_tavily_quota_and_auth_errors(
    tool: WebSearchTool, status: int, expected: str
) -> None:
    respx.post(SEARCH_URL).mock(
        return_value=httpx.Response(status, json={"detail": {"error": "nope"}})
    )

    with pytest.raises(ToolError, match=expected):
        await tool.run(WebSearchArgs(query="Paris"))


@respx.mock
async def test_unexpected_response_shape(tool: WebSearchTool) -> None:
    respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json={"results": [{"x": 1}]}))

    with pytest.raises(ToolError, match="unexpected response"):
        await tool.run(WebSearchArgs(query="Paris"))


@respx.mock
async def test_via_registry_server_error(tool: WebSearchTool) -> None:
    respx.post(SEARCH_URL).mock(return_value=httpx.Response(500))

    result = await ToolRegistry([tool]).execute(
        ToolCall(name="web_search", arguments={"query": "Paris"})
    )

    assert not result.ok
    assert json.loads(result.content)["error"] == (
        "web_search failed: the external service returned HTTP 500."
    )


async def test_via_registry_rejects_an_empty_query(tool: WebSearchTool) -> None:
    result = await ToolRegistry([tool]).execute(
        ToolCall(name="web_search", arguments={"query": ""})
    )

    assert not result.ok
    assert "query: String should have at least 1 character" in result.content

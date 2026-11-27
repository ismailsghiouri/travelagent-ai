"""web_search: web search via the Tavily API, returning title, URL and snippet per result.

Tavily's free plan has a monthly credit quota: when it is used up the API answers with a
dedicated status code, which is turned into a clear message for the LLM. Results are
cached by the registry, so the same query in the same hour costs nothing.
"""

import httpx
from pydantic import BaseModel, Field, ValidationError

from app.tools.base import Tool, ToolError

SEARCH_URL = "https://api.tavily.com/search"
# Snippets are cut so that ~5 results fit in the tool result budget sent to the LLM.
MAX_SNIPPET_CHARS = 500

# Tavily status codes that deserve a specific message (documented in its API reference).
_STATUS_MESSAGES = {
    401: "web_search is misconfigured: the Tavily API key was rejected.",
    429: "web_search is rate limited by Tavily; wait before searching again.",
    432: "web_search is unavailable: the Tavily plan quota is used up.",
    433: "web_search is unavailable: the Tavily spending limit is reached.",
}


class WebSearchArgs(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=400,
        description=(
            "Search query, as specific as possible, e.g. 'hôtel 3 étoiles Paris Marais prix'."
        ),
    )
    max_results: int = Field(default=5, ge=1, le=10, description="Number of results.")


class SearchResult(BaseModel):
    title: str
    url: str
    snippet: str


class WebSearchResults(BaseModel):
    query: str
    results: list[SearchResult]


# --- Tavily response shape (only the fields we use) --------------------------------------


class _TavilyResult(BaseModel):
    title: str = ""
    url: str
    content: str = ""


class _TavilyResponse(BaseModel):
    results: list[_TavilyResult] = []


def _snippet(text: str) -> str:
    text = " ".join(text.split())
    if len(text) <= MAX_SNIPPET_CHARS:
        return text
    return text[:MAX_SNIPPET_CHARS].rsplit(" ", 1)[0] + "…"


class WebSearchTool(Tool[WebSearchArgs]):
    name = "web_search"
    description = (
        "Search the web (Tavily) for up-to-date information: hotels and their prices, "
        "events, opening hours, travel news. Returns a list of results with title, URL and "
        "a short extract. Use fetch_page on a result URL to read the full page."
    )
    args_model = WebSearchArgs

    def __init__(self, client: httpx.AsyncClient, *, api_key: str | None) -> None:
        self._client = client
        self._api_key = api_key

    async def run(self, args: WebSearchArgs) -> WebSearchResults:
        if not self._api_key:
            raise ToolError("web_search is not configured (TAVILY_API_KEY is missing).")

        response = await self._client.post(
            SEARCH_URL,
            headers={"Authorization": f"Bearer {self._api_key}"},
            json={
                "query": args.query,
                "max_results": args.max_results,
                "search_depth": "basic",
                "include_answer": False,
                "include_raw_content": False,
            },
        )
        if response.status_code in _STATUS_MESSAGES:
            raise ToolError(_STATUS_MESSAGES[response.status_code])
        response.raise_for_status()
        try:
            data = _TavilyResponse.model_validate_json(response.content)
        except ValidationError as exc:
            raise ToolError("Tavily returned an unexpected response.") from exc

        return WebSearchResults(
            query=args.query,
            results=[
                SearchResult(title=r.title or r.url, url=r.url, snippet=_snippet(r.content))
                for r in data.results
            ],
        )

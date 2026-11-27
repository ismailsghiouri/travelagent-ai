"""fetch_page against mocked web servers (respx) and a fake DNS resolver: no network at all."""

import json
from collections.abc import AsyncIterator

import httpx
import pytest
import respx

from app.llm import ToolCall
from app.tools import ToolError, ToolRegistry
from app.tools import fetch_page as fetch_page_module
from app.tools.fetch_page import FetchPageArgs, FetchPageTool, html_to_text

USER_AGENT = "TravelAgentAI/test (test@example.com)"

# Fake DNS. Public sites need really global addresses: the documentation ranges such as
# 192.0.2.0/24 are (rightly) not considered public by the guard.
DNS = {
    "hotel.example": ["93.184.215.14"],
    "other.example": ["2606:4700::6810:84e5"],
    "postgres": ["172.18.0.2"],
    "sneaky.example": ["93.184.215.14", "10.0.0.5"],
}

HOTEL_PAGE = """<!doctype html>
<html><head>
  <title>  Hôtel du Marais &amp; Spa </title>
  <style>body { color: red }</style>
  <script>var tracking = "noise";</script>
</head><body>
  <nav><a href="/">Accueil</a> <a href="/rooms">Chambres</a></nav>
  <header><h1>Hôtel du Marais</h1></header>
  <main>
    <p>Chambre double   à partir de <b>140&nbsp;€</b> la nuit.</p>
    <ul><li>Petit-déjeuner inclus</li><li>Wi-Fi gratuit</li></ul>
    <svg><title>icon</title><path d="M0"/></svg>
    <form><button>Réserver</button></form>
  </main>
  <footer>© 2026 Mentions légales</footer>
</body></html>"""


async def fake_resolver(host: str) -> list[str]:
    if host not in DNS:
        raise OSError("Name or service not known")
    return DNS[host]


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient() as client:
        yield client


@pytest.fixture
def tool(client: httpx.AsyncClient) -> FetchPageTool:
    return FetchPageTool(client, user_agent=USER_AGENT, max_chars=3000, resolver=fake_resolver)


def _html(body: str, status: int = 200, charset: str = "utf-8") -> httpx.Response:
    return httpx.Response(
        status,
        content=body.encode(charset),
        headers={"Content-Type": f"text/html; charset={charset}"},
    )


def test_html_to_text_drops_boilerplate() -> None:
    title, text = html_to_text(HOTEL_PAGE)

    assert title == "Hôtel du Marais & Spa"
    assert text == (
        "Hôtel du Marais\n"
        "Chambre double à partir de 140 € la nuit.\n"
        "Petit-déjeuner inclus\n"
        "Wi-Fi gratuit"
    )


@respx.mock
async def test_fetches_and_cleans_a_page(tool: FetchPageTool) -> None:
    route = respx.get("https://hotel.example/chambres").mock(return_value=_html(HOTEL_PAGE))

    page = await tool.run(FetchPageArgs.model_validate({"url": "https://hotel.example/chambres"}))

    assert route.calls.last.request.headers["User-Agent"] == USER_AGENT
    assert page.url == "https://hotel.example/chambres"
    assert page.title == "Hôtel du Marais & Spa"
    assert "140 €" in page.text
    assert "tracking" not in page.text
    assert "Mentions légales" not in page.text
    assert not page.truncated
    assert page.total_chars == len(page.text)


@respx.mock
async def test_text_is_cut_to_max_chars(client: httpx.AsyncClient) -> None:
    html = "<body>" + "".join(f"<p>Paragraphe {i} avec du texte.</p>" for i in range(200))
    _, full_text = html_to_text(html)
    respx.get("https://hotel.example/").mock(return_value=_html(html))
    tool = FetchPageTool(client, user_agent=USER_AGENT, max_chars=100, resolver=fake_resolver)

    page = await tool.run(FetchPageArgs.model_validate({"url": "https://hotel.example/"}))

    assert len(page.text) <= 100
    assert page.truncated
    assert page.total_chars == len(full_text)
    # Cut on a word boundary: the next character of the full text is a separator.
    assert full_text.startswith(page.text)
    assert full_text[len(page.text)].isspace()


@respx.mock
async def test_plain_text_and_declared_charset(tool: FetchPageTool) -> None:
    respx.get("https://hotel.example/tarifs.txt").mock(
        return_value=httpx.Response(
            200,
            content="Tarif été :\n\n   120 EUR   par nuit".encode("latin-1"),
            headers={"Content-Type": "text/plain; charset=iso-8859-1"},
        )
    )

    page = await tool.run(FetchPageArgs.model_validate({"url": "https://hotel.example/tarifs.txt"}))

    assert page.title is None
    assert page.text == "Tarif été :\n120 EUR par nuit"


@respx.mock
async def test_unknown_charset_falls_back_to_utf8(tool: FetchPageTool) -> None:
    respx.get("https://hotel.example/").mock(
        return_value=httpx.Response(
            200,
            content="<p>Café</p>".encode(),
            headers={"Content-Type": "text/html; charset=klingon"},
        )
    )

    page = await tool.run(FetchPageArgs.model_validate({"url": "https://hotel.example/"}))

    assert page.text == "Café"


@respx.mock
async def test_download_is_capped(tool: FetchPageTool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fetch_page_module, "MAX_DOWNLOAD_BYTES", 50)
    respx.get("https://hotel.example/").mock(return_value=_html("<p>" + "a" * 10_000 + "</p>"))

    page = await tool.run(FetchPageArgs.model_validate({"url": "https://hotel.example/"}))

    assert page.total_chars < 50


@respx.mock
async def test_follows_redirects_to_public_hosts(tool: FetchPageTool) -> None:
    respx.get("https://hotel.example/old").mock(
        return_value=httpx.Response(301, headers={"Location": "https://other.example/new"})
    )
    respx.get("https://other.example/new").mock(return_value=_html("<p>Nouvelle page</p>"))

    page = await tool.run(FetchPageArgs.model_validate({"url": "https://hotel.example/old"}))

    assert page.url == "https://other.example/new"
    assert page.text == "Nouvelle page"


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8000/health",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/",
        "http://postgres:5432/",
        "http://localhost:11434/api/tags",
        "https://sneaky.example/",
    ],
)
@pytest.mark.respx(assert_all_called=False)
async def test_private_addresses_are_refused(
    tool: FetchPageTool, url: str, respx_mock: respx.MockRouter
) -> None:
    # Any request reaching respx would mean the guard was bypassed.
    catch_all = respx_mock.route().mock(return_value=_html("<p>secret</p>"))

    with pytest.raises(ToolError, match=r"not a public internet address|could not be resolved"):
        await tool.run(FetchPageArgs.model_validate({"url": url}))
    assert not catch_all.called


@pytest.mark.respx(assert_all_called=False)
async def test_redirect_to_a_private_address_is_refused(
    tool: FetchPageTool, respx_mock: respx.MockRouter
) -> None:
    respx_mock.get("https://hotel.example/go").mock(
        return_value=httpx.Response(302, headers={"Location": "http://169.254.169.254/"})
    )
    metadata = respx_mock.get("http://169.254.169.254/")

    with pytest.raises(ToolError, match="not a public internet address"):
        await tool.run(FetchPageArgs.model_validate({"url": "https://hotel.example/go"}))
    assert not metadata.called


@respx.mock
async def test_too_many_redirects(tool: FetchPageTool) -> None:
    respx.get("https://hotel.example/loop").mock(
        return_value=httpx.Response(302, headers={"Location": "/loop"})
    )

    with pytest.raises(ToolError, match="Too many redirects"):
        await tool.run(FetchPageArgs.model_validate({"url": "https://hotel.example/loop"}))


@respx.mock
async def test_unsupported_content_type(tool: FetchPageTool) -> None:
    respx.get("https://hotel.example/brochure.pdf").mock(
        return_value=httpx.Response(
            200, content=b"%PDF-1.7", headers={"Content-Type": "application/pdf"}
        )
    )

    with pytest.raises(ToolError, match="Unsupported content type 'application/pdf'"):
        await tool.run(FetchPageArgs.model_validate({"url": "https://hotel.example/brochure.pdf"}))


@respx.mock
async def test_page_without_text(tool: FetchPageTool) -> None:
    respx.get("https://hotel.example/app").mock(
        return_value=_html("<html><body><div id=root></div><script>render()</script></body>")
    )

    with pytest.raises(ToolError, match="no readable text"):
        await tool.run(FetchPageArgs.model_validate({"url": "https://hotel.example/app"}))


async def test_unresolvable_host(tool: FetchPageTool) -> None:
    with pytest.raises(ToolError, match="could not be resolved"):
        await tool.run(FetchPageArgs.model_validate({"url": "https://nowhere.example/"}))


async def test_via_registry_rejects_non_http_urls(tool: FetchPageTool) -> None:
    result = await ToolRegistry([tool]).execute(
        ToolCall(name="fetch_page", arguments={"url": "file:///etc/passwd"})
    )

    assert not result.ok
    assert "Invalid arguments for fetch_page: url: URL scheme should be" in result.content


@respx.mock
async def test_via_registry_http_error(tool: FetchPageTool) -> None:
    respx.get("https://hotel.example/missing").mock(return_value=_html("Not found", 404))

    result = await ToolRegistry([tool]).execute(
        ToolCall(name="fetch_page", arguments={"url": "https://hotel.example/missing"})
    )

    assert not result.ok
    assert json.loads(result.content)["error"] == (
        "fetch_page failed: the external service returned HTTP 404."
    )

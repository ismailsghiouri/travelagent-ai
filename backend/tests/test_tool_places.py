"""find_places against mocked Nominatim and Overpass APIs (respx): no real network call."""

import asyncio
import json
from collections.abc import AsyncIterator
from urllib.parse import parse_qs

import httpx
import pytest
import respx

from app.llm import ToolCall
from app.tools import ToolError, ToolRegistry
from app.tools.places import (
    NOMINATIM_URL,
    OVERPASS_URL,
    Category,
    FindPlacesArgs,
    FindPlacesTool,
    RateLimiter,
    overpass_query,
)

USER_AGENT = "TravelAgentAI/test (test@example.com)"

PARIS = [
    {
        "place_id": 1,
        "lat": "48.8534951",
        "lon": "2.3483915",
        "display_name": "Paris, Île-de-France, France métropolitaine, France",
        "name": "Paris",
    }
]
LYON = [{"lat": "45.7578137", "lon": "4.8320114", "display_name": "Lyon, Rhône, France"}]

OVERPASS_HOTELS = {
    "version": 0.6,
    "elements": [
        {
            "type": "way",
            "id": 222,
            "center": {"lat": 48.8600, "lon": 2.3500},
            "tags": {"tourism": "hotel", "name": "Hôtel Lointain", "stars": "4"},
        },
        {
            "type": "node",
            "id": 111,
            "lat": 48.8540,
            "lon": 2.3490,
            "tags": {
                "tourism": "hotel",
                "name": "Hôtel Proche",
                "stars": "3",
                "addr:housenumber": "12",
                "addr:street": "Rue du Cloître",
                "addr:postcode": "75004",
                "addr:city": "Paris",
                "contact:website": "https://hotel-proche.example",
                "phone": "+33 1 23 45 67 89",
            },
        },
        # A relation without center is ignored rather than crashing the tool.
        {"type": "relation", "id": 333, "tags": {"tourism": "hotel", "name": "Sans coords"}},
    ],
}


class FakeClock:
    """Monotonic clock that only moves when the code under test sleeps."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
async def tool(clock: FakeClock) -> AsyncIterator[FindPlacesTool]:
    limiter = RateLimiter(1.0, clock=clock, sleep=clock.sleep)
    async with httpx.AsyncClient() as client:
        yield FindPlacesTool(client, user_agent=USER_AGENT, nominatim_limiter=limiter)


def _overpass_query_of(request: httpx.Request) -> str:
    return parse_qs(request.content.decode())["data"][0]


@respx.mock
async def test_geocodes_then_queries_overpass(tool: FindPlacesTool) -> None:
    nominatim = respx.get(NOMINATIM_URL).mock(return_value=httpx.Response(200, json=PARIS))
    overpass = respx.post(OVERPASS_URL).mock(return_value=httpx.Response(200, json=OVERPASS_HOTELS))

    result = await tool.run(FindPlacesArgs(city="Paris", category="hotel", radius_m=1500))

    geocode_request = nominatim.calls.last.request
    assert geocode_request.headers["User-Agent"] == USER_AGENT
    params = geocode_request.url.params
    assert (params["q"], params["format"], params["limit"]) == ("Paris", "jsonv2", "1")

    overpass_request = overpass.calls.last.request
    assert overpass_request.headers["User-Agent"] == USER_AGENT
    query = _overpass_query_of(overpass_request)
    assert '["tourism"="hotel"]["name"](around:1500,48.8534951,2.3483915)' in query
    assert "[timeout:20]" in query

    assert result.city == "Paris, Île-de-France, France métropolitaine, France"
    assert result.category == "hotel"
    assert result.total_found == 2
    near, far = result.places
    # Sorted by distance to the centre, whatever the Overpass order.
    assert (near.name, far.name) == ("Hôtel Proche", "Hôtel Lointain")
    assert near.distance_m < far.distance_m
    assert 50 < near.distance_m < 100
    assert near.address == "12 Rue du Cloître, 75004 Paris"
    assert near.website == "https://hotel-proche.example"
    assert near.phone == "+33 1 23 45 67 89"
    assert near.stars == "3"
    assert near.osm_url == "https://www.openstreetmap.org/node/111"
    # A way is located by its center.
    assert (far.latitude, far.longitude) == (48.86, 2.35)
    assert far.address is None
    assert "OpenStreetMap" in result.source


@respx.mock
async def test_limit_keeps_the_closest_places(tool: FindPlacesTool) -> None:
    respx.get(NOMINATIM_URL).mock(return_value=httpx.Response(200, json=PARIS))
    respx.post(OVERPASS_URL).mock(return_value=httpx.Response(200, json=OVERPASS_HOTELS))

    result = await tool.run(FindPlacesArgs(city="Paris", category="hotel", limit=1))

    assert result.total_found == 2
    assert [p.name for p in result.places] == ["Hôtel Proche"]


@pytest.mark.parametrize(
    ("category", "tag"),
    [("restaurant", '["amenity"="restaurant"]'), ("museum", '["tourism"="museum"]')],
)
def test_overpass_query_per_category(category: Category, tag: str) -> None:
    query = overpass_query(category, 45.75, 4.83, 2000)

    assert query == (
        f'[out:json][timeout:20];nwr{tag}["name"](around:2000,45.75,4.83);out center 100;'
    )


@respx.mock
async def test_unknown_city(tool: FindPlacesTool) -> None:
    respx.get(NOMINATIM_URL).mock(return_value=httpx.Response(200, json=[]))
    overpass = respx.post(OVERPASS_URL)

    with pytest.raises(ToolError, match="City 'Atlantide' not found"):
        await tool.run(FindPlacesArgs(city="Atlantide", category="museum"))
    assert not overpass.called


@respx.mock
async def test_no_places_found(tool: FindPlacesTool) -> None:
    respx.get(NOMINATIM_URL).mock(return_value=httpx.Response(200, json=PARIS))
    respx.post(OVERPASS_URL).mock(return_value=httpx.Response(200, json={"elements": []}))

    result = await tool.run(FindPlacesArgs(city="Paris", category="museum"))

    assert result.total_found == 0
    assert result.places == []


# --- Usage rules: User-Agent, 1 request/s, geocoding done once per city ------------------


def test_a_user_agent_is_mandatory() -> None:
    with pytest.raises(ValueError, match="User-Agent"):
        FindPlacesTool(httpx.AsyncClient(), user_agent="  ")


@respx.mock
async def test_each_city_is_geocoded_once(tool: FindPlacesTool, clock: FakeClock) -> None:
    nominatim = respx.get(NOMINATIM_URL).mock(return_value=httpx.Response(200, json=PARIS))
    overpass = respx.post(OVERPASS_URL).mock(
        return_value=httpx.Response(200, json={"elements": []})
    )

    await tool.run(FindPlacesArgs(city="Paris", category="hotel"))
    await tool.run(FindPlacesArgs(city="  paris ", category="restaurant"))

    assert nominatim.call_count == 1
    assert overpass.call_count == 2
    assert clock.sleeps == []


@respx.mock
async def test_nominatim_requests_are_one_second_apart(
    tool: FindPlacesTool, clock: FakeClock
) -> None:
    respx.get(NOMINATIM_URL, params={"q": "Paris"}).mock(
        return_value=httpx.Response(200, json=PARIS)
    )
    respx.get(NOMINATIM_URL, params={"q": "Lyon"}).mock(return_value=httpx.Response(200, json=LYON))
    respx.post(OVERPASS_URL).mock(return_value=httpx.Response(200, json={"elements": []}))

    await tool.run(FindPlacesArgs(city="Paris", category="hotel"))
    clock.now += 0.3  # the Overpass query and the next LLM step took 0.3 s
    await tool.run(FindPlacesArgs(city="Lyon", category="hotel"))

    assert clock.sleeps == [pytest.approx(0.7)]


async def test_rate_limiter_queues_concurrent_callers(clock: FakeClock) -> None:
    limiter = RateLimiter(1.0, clock=clock, sleep=clock.sleep)

    # Parallel tool calls from one LLM response must not burst.
    await asyncio.gather(limiter.wait(), limiter.wait(), limiter.wait())

    assert clock.sleeps == [1.0, 1.0]


# --- Service errors ---------------------------------------------------------------------


@pytest.mark.parametrize("status", [403, 429])
@respx.mock
async def test_nominatim_refusal(tool: FindPlacesTool, status: int) -> None:
    respx.get(NOMINATIM_URL).mock(return_value=httpx.Response(status))

    with pytest.raises(ToolError, match="Nominatim refused the request"):
        await tool.run(FindPlacesArgs(city="Paris", category="hotel"))


@pytest.mark.parametrize("status", [429, 504])
@respx.mock
async def test_overpass_busy(tool: FindPlacesTool, status: int) -> None:
    respx.get(NOMINATIM_URL).mock(return_value=httpx.Response(200, json=PARIS))
    respx.post(OVERPASS_URL).mock(return_value=httpx.Response(status))

    with pytest.raises(ToolError, match="Overpass server is busy"):
        await tool.run(FindPlacesArgs(city="Paris", category="hotel"))


@respx.mock
async def test_overpass_runtime_error(tool: FindPlacesTool) -> None:
    respx.get(NOMINATIM_URL).mock(return_value=httpx.Response(200, json=PARIS))
    respx.post(OVERPASS_URL).mock(
        return_value=httpx.Response(
            200, json={"elements": [], "remark": 'runtime error: Query timed out in "query"'}
        )
    )

    with pytest.raises(ToolError, match="Overpass query failed"):
        await tool.run(FindPlacesArgs(city="Paris", category="hotel"))


@respx.mock
async def test_nominatim_unexpected_response(tool: FindPlacesTool) -> None:
    respx.get(NOMINATIM_URL).mock(return_value=httpx.Response(200, text="<html>oops</html>"))

    with pytest.raises(ToolError, match="Nominatim returned an unexpected response"):
        await tool.run(FindPlacesArgs(city="Paris", category="hotel"))


# --- Through the registry, as the agent loop will call it -------------------------------


@respx.mock
async def test_via_registry_success(tool: FindPlacesTool) -> None:
    respx.get(NOMINATIM_URL).mock(return_value=httpx.Response(200, json=PARIS))
    respx.post(OVERPASS_URL).mock(return_value=httpx.Response(200, json=OVERPASS_HOTELS))

    result = await ToolRegistry([tool]).execute(
        ToolCall(name="find_places", arguments={"city": "Paris", "category": "hotel"})
    )

    assert result.ok
    assert json.loads(result.content)["places"][0]["name"] == "Hôtel Proche"


async def test_via_registry_unknown_category(tool: FindPlacesTool) -> None:
    result = await ToolRegistry([tool]).execute(
        ToolCall(name="find_places", arguments={"city": "Paris", "category": "spa"})
    )

    assert not result.ok
    assert "category: Input should be 'hotel', 'restaurant' or 'museum'" in result.content

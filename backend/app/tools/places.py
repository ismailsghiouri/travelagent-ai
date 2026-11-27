"""find_places: hotels, restaurants or museums around a city centre, from OpenStreetMap.

Two services, two sets of usage rules:
- Nominatim (geocoding, city name -> coordinates): an identifying User-Agent is mandatory
  and at most 1 request per second is allowed. A `RateLimiter` spaces out the requests,
  even when the LLM asks for several searches in parallel, and each city is geocoded only
  once per process (on top of the database cache of whole tool results).
- Overpass (the places themselves): queries must stay small. The search is limited to a
  radius around the centre, with a server-side timeout and a cap on returned elements.
"""

import asyncio
import math
import time
from collections.abc import Awaitable, Callable
from typing import Literal

import httpx
from pydantic import BaseModel, Field, ValidationError

from app.tools.base import Tool, ToolError

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
SOURCE = "OpenStreetMap (Nominatim, Overpass)"

NOMINATIM_MIN_INTERVAL_SECONDS = 1.0
OVERPASS_QUERY_TIMEOUT_SECONDS = 20
# Elements fetched from Overpass before sorting by distance; only `limit` are returned.
OVERPASS_MAX_ELEMENTS = 100
MAX_GEOCODE_MEMO = 256

Category = Literal["hotel", "restaurant", "museum"]

# OpenStreetMap tag of each category.
CATEGORY_TAGS: dict[Category, tuple[str, str]] = {
    "hotel": ("tourism", "hotel"),
    "restaurant": ("amenity", "restaurant"),
    "museum": ("tourism", "museum"),
}


class RateLimiter:
    """Spaces out calls by at least `min_interval` seconds, across concurrent tasks."""

    def __init__(
        self,
        min_interval: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._min_interval = min_interval
        self._clock = clock
        self._sleep = sleep
        self._lock = asyncio.Lock()
        self._next_allowed = -math.inf

    async def wait(self) -> None:
        # The lock makes concurrent callers queue up, each one waiting for its own slot.
        async with self._lock:
            delay = self._next_allowed - self._clock()
            if delay > 0:
                await self._sleep(delay)
            self._next_allowed = self._clock() + self._min_interval


class FindPlacesArgs(BaseModel):
    city: str = Field(
        min_length=1,
        max_length=100,
        description="City (or district) name, optionally with the country, e.g. 'Lyon, France'.",
    )
    category: Category = Field(description="Kind of place to look for.")
    radius_m: int = Field(
        default=2000, ge=200, le=10_000, description="Search radius around the city centre."
    )
    limit: int = Field(default=10, ge=1, le=25, description="Max number of places returned.")


class Place(BaseModel):
    name: str
    distance_m: int
    address: str | None
    latitude: float
    longitude: float
    website: str | None
    phone: str | None
    opening_hours: str | None
    # Hotels only (OSM `stars`) / restaurants only (OSM `cuisine`).
    stars: str | None
    cuisine: str | None
    osm_url: str


class FoundPlaces(BaseModel):
    city: str
    category: Category
    radius_m: int
    total_found: int
    places: list[Place]
    source: str = SOURCE


# --- Response shapes (only the fields we use) -------------------------------------------


class _Center(BaseModel):
    lat: float
    lon: float


class _NominatimResult(BaseModel):
    lat: float
    lon: float
    display_name: str


class _OverpassElement(BaseModel):
    type: str
    id: int
    # Nodes have their own coordinates; ways and relations get a `center` (`out center`).
    lat: float | None = None
    lon: float | None = None
    center: _Center | None = None
    tags: dict[str, str] = {}


class _OverpassResponse(BaseModel):
    elements: list[_OverpassElement] = []
    # Set when the query failed on the server, e.g. "runtime error: Query timed out".
    remark: str | None = None


# --- Helpers ----------------------------------------------------------------------------


def overpass_query(category: Category, latitude: float, longitude: float, radius_m: int) -> str:
    key, value = CATEGORY_TAGS[category]
    return (
        f"[out:json][timeout:{OVERPASS_QUERY_TIMEOUT_SECONDS}];"
        f'nwr["{key}"="{value}"]["name"](around:{radius_m},{latitude},{longitude});'
        f"out center {OVERPASS_MAX_ELEMENTS};"
    )


def _distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance (haversine formula)."""
    earth_radius_m = 6_371_000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi, d_lambda = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return 2 * earth_radius_m * math.asin(math.sqrt(a))


def _address(tags: dict[str, str]) -> str | None:
    street = " ".join(filter(None, (tags.get("addr:housenumber"), tags.get("addr:street"))))
    town = " ".join(filter(None, (tags.get("addr:postcode"), tags.get("addr:city"))))
    return ", ".join(filter(None, (street, town))) or None


def _to_place(element: _OverpassElement, center: _Center) -> Place | None:
    if element.lat is not None and element.lon is not None:
        lat, lon = element.lat, element.lon
    elif element.center is not None:
        lat, lon = element.center.lat, element.center.lon
    else:
        return None
    tags = element.tags
    return Place(
        name=tags["name"],
        distance_m=round(_distance_m(center.lat, center.lon, lat, lon)),
        address=_address(tags),
        latitude=lat,
        longitude=lon,
        website=tags.get("website") or tags.get("contact:website"),
        phone=tags.get("phone") or tags.get("contact:phone"),
        opening_hours=tags.get("opening_hours"),
        stars=tags.get("stars"),
        cuisine=tags.get("cuisine"),
        osm_url=f"https://www.openstreetmap.org/{element.type}/{element.id}",
    )


# --- Tool -------------------------------------------------------------------------------


class FindPlacesTool(Tool[FindPlacesArgs]):
    name = "find_places"
    description = (
        "Find hotels, restaurants or museums around a city centre, from OpenStreetMap. "
        "Returns names, addresses, distance to the centre, website, phone, opening hours, "
        "hotel stars and restaurant cuisine when known. No prices or availability: use "
        "web_search for those."
    )
    args_model = FindPlacesArgs
    # Geocoding (possibly waiting for the rate limit) + an Overpass query of up to 20 s.
    timeout_seconds = 30.0

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        user_agent: str,
        nominatim_limiter: RateLimiter | None = None,
    ) -> None:
        if not user_agent.strip():
            raise ValueError("Nominatim requires an identifying User-Agent")
        self._client = client
        self._headers = {"User-Agent": user_agent}
        self._limiter = nominatim_limiter or RateLimiter(NOMINATIM_MIN_INTERVAL_SECONDS)
        self._geocoded: dict[str, tuple[str, _Center]] = {}

    async def run(self, args: FindPlacesArgs) -> FoundPlaces:
        city_name, center = await self._geocode(args.city)
        elements = await self._overpass(args.category, center, args.radius_m)

        places = [p for p in (_to_place(e, center) for e in elements) if p is not None]
        places.sort(key=lambda p: p.distance_m)
        return FoundPlaces(
            city=city_name,
            category=args.category,
            radius_m=args.radius_m,
            total_found=len(places),
            places=places[: args.limit],
        )

    async def _geocode(self, city: str) -> tuple[str, _Center]:
        memo_key = " ".join(city.casefold().split())
        if memo_key in self._geocoded:
            return self._geocoded[memo_key]

        await self._limiter.wait()
        response = await self._client.get(
            NOMINATIM_URL,
            params={"q": city, "format": "jsonv2", "limit": 1, "accept-language": "fr"},
            headers=self._headers,
        )
        if response.status_code in (403, 429):
            raise ToolError("Nominatim refused the request (usage limit); try again later.")
        response.raise_for_status()
        try:
            results = [_NominatimResult.model_validate(r) for r in response.json()]
        except (ValueError, TypeError, ValidationError) as exc:
            raise ToolError("Nominatim returned an unexpected response.") from exc
        if not results:
            raise ToolError(f"City {city!r} not found. Check the spelling or add the country.")

        best = results[0]
        found = (best.display_name, _Center(lat=best.lat, lon=best.lon))
        if len(self._geocoded) >= MAX_GEOCODE_MEMO:
            self._geocoded.clear()
        self._geocoded[memo_key] = found
        return found

    async def _overpass(
        self, category: Category, center: _Center, radius_m: int
    ) -> list[_OverpassElement]:
        response = await self._client.post(
            OVERPASS_URL,
            data={"data": overpass_query(category, center.lat, center.lon, radius_m)},
            headers=self._headers,
            timeout=OVERPASS_QUERY_TIMEOUT_SECONDS + 5,
        )
        if response.status_code in (429, 504):
            raise ToolError(
                "The Overpass server is busy; try again later or with a smaller radius_m."
            )
        response.raise_for_status()
        try:
            data = _OverpassResponse.model_validate_json(response.content)
        except ValidationError as exc:
            raise ToolError("Overpass returned an unexpected response.") from exc
        if data.remark and "error" in data.remark.lower() and not data.elements:
            raise ToolError("The Overpass query failed on the server; try a smaller radius_m.")
        return data.elements

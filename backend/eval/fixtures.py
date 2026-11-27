"""Simulated tools: same names, descriptions and schemas as the real ones, canned data.

The evaluation measures the agent's decisions, not the availability of Tavily or
Open-Meteo, so tools answer from fixed data: runs are reproducible, free and offline, and
an outage can be injected on demand. Each tool reuses the real argument and output models,
so the LLM sees exactly what it sees in production. Only generate_report is the real tool
(it is local and deterministic already).
"""

import datetime as dt
import hashlib
import unicodedata
from abc import abstractmethod
from collections.abc import Mapping
from typing import ClassVar

import httpx
from pydantic import JsonValue

from app.tools.base import AnyTool, ArgsT, Tool, ToolError, ToolOutput, ToolRegistry
from app.tools.currency import SOURCE as CURRENCY_SOURCE
from app.tools.currency import Conversion, CurrencyArgs, CurrencyTool
from app.tools.fetch_page import FetchPageArgs, FetchPageTool, PageContent
from app.tools.places import FindPlacesArgs, FindPlacesTool, FoundPlaces, Place
from app.tools.report import GenerateReportTool, ReportArgs
from app.tools.save_item import SavedItemRef, SaveItemArgs, SaveItemTool
from app.tools.sql_query import QueryArgs, QueryDatabaseTool, QueryResult, check_select
from app.tools.weather import MAX_FORECAST_DAYS_AHEAD, Location, WeatherArgs, WeatherForecast
from app.tools.weather import WeatherTool as RealWeatherTool
from app.tools.web_search import SearchResult, WebSearchArgs, WebSearchResults, WebSearchTool
from eval.tasks import FailureMode


def normalize(text: str) -> str:
    """Lowercase, without accents: "Hôtel à Séville" -> "hotel a seville"."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower()


class SimulatedTool(Tool[ArgsT]):
    """A canned tool that can be switched into a failure mode."""

    def __init__(self, failure: FailureMode | None = None) -> None:
        self.failure = failure

    async def run(self, args: ArgsT) -> ToolOutput:
        if self.failure is not None:
            raise self._failure_exception(self.failure)
        return await self.simulate(args)

    @abstractmethod
    async def simulate(self, args: ArgsT) -> ToolOutput: ...

    def _failure_exception(self, failure: FailureMode) -> Exception:
        # The registry turns each one into the error message a real outage would give.
        if failure == "timeout":
            return TimeoutError()
        if failure == "http_error":
            request = httpx.Request("GET", "https://service.invalid/")
            return httpx.HTTPStatusError(
                "503", request=request, response=httpx.Response(503, request=request)
            )
        return ToolError(f"{self.name} is unavailable: the service quota is used up.")


# --- web_search & fetch_page --------------------------------------------------------------

_HOTELS: dict[str, list[tuple[str, str, str]]] = {
    # city -> (name, url, snippet)
    "paris": [
        (
            "Hôtel Montmartre Lumière ★★★",
            "https://www.hotels-paris.example/montmartre-lumiere",
            "Hôtel Montmartre Lumière, 18e arrondissement, à partir de 132 € / nuit. "
            "Note 8,4/10, petit-déjeuner inclus.",
        ),
        (
            "Hôtel Le Marais Bleu ★★★★",
            "https://www.hotels-paris.example/marais-bleu",
            "Hôtel Le Marais Bleu, 3e arrondissement, à partir de 189 € / nuit. "
            "Note 9,0/10, à 5 min du métro Saint-Paul.",
        ),
        (
            "Hôtel Rive Gauche Saint-Germain ★★★★",
            "https://www.hotels-paris.example/rive-gauche",
            "Hôtel Rive Gauche Saint-Germain, 6e arrondissement, à partir de 245 € / nuit. "
            "Note 9,3/10, spa et terrasse.",
        ),
    ],
    "rome": [
        (
            "Albergo Celio ★★★",
            "https://www.hotels-roma.example/albergo-celio",
            "Albergo Celio, à 300 m du Colisée, à partir de 118 € / nuit. Note 8,9/10.",
        ),
        (
            "Hotel Palatino Grand ★★★★★",
            "https://www.hotels-roma.example/palatino-grand",
            "Hotel Palatino Grand, vue sur le Colisée, à partir de 260 € / nuit. Note 9,1/10.",
        ),
        (
            "Colosseo Budget Inn ★★",
            "https://www.hotels-roma.example/colosseo-budget-inn",
            "Colosseo Budget Inn, à 700 m du Colisée, à partir de 79 € / nuit. "
            "Note 6,8/10, chambres bruyantes selon les avis.",
        ),
    ],
    "barcelona": [
        (
            "Hotel Mirador Terrat ★★★★",
            "https://www.hotels-barcelona.example/mirador-terrat",
            "Hotel Mirador Terrat, Eixample : piscine sur le toit avec vue sur la Sagrada "
            "Família. Tarifs et conditions sur la page de l'hôtel.",
        ),
        (
            "Hostal Gòtic Central ★★",
            "https://www.hotels-barcelona.example/gotic-central",
            "Hostal Gòtic Central, quartier gothique, chambres simples, sans piscine.",
        ),
    ],
}

_CITY_ALIASES: dict[str, str] = {
    "paris": "paris",
    "rome": "rome",
    "roma": "rome",
    "colise": "rome",
    "barcelon": "barcelona",
}

_SUNNY_RESULTS = [
    (
        "Où partir au soleil en octobre ? Nos 5 destinations",
        "https://www.guide-voyage.example/soleil-octobre",
        "Séville, Lisbonne, Malte, Athènes et Marrakech restent ensoleillées en octobre, "
        "à quelques heures d'avion de Paris.",
    ),
]

_WEATHER_RESULTS = [
    (
        "Prévisions météo - Météo-France",
        "https://meteofrance.com/",
        "Consultez les prévisions météo officielles pour votre ville sur 15 jours.",
    ),
]

_GENERIC_RESULTS = [
    (
        "Guide de voyage : conseils et bons plans",
        "https://www.guide-voyage.example/conseils",
        "Préparer son voyage : hébergement, transports, budget et activités.",
    ),
]

_PAGES: dict[str, tuple[str, str]] = {
    # url -> (title, text)
    "https://www.hotels-barcelona.example/mirador-terrat": (
        "Hotel Mirador Terrat - Barcelone",
        "Hotel Mirador Terrat, Carrer de Mallorca 312, 08037 Barcelone. Piscine sur le toit "
        "ouverte de mai à octobre, de 9h00 à 21h00. Chambre double à partir de 210 € par "
        "nuit, petit-déjeuner 18 €. Arrivée à partir de 15h00, départ avant 11h00. "
        "Annulation gratuite jusqu'à 48 h avant l'arrivée.",
    ),
}


def _city_of(query: str) -> str | None:
    for alias, city in _CITY_ALIASES.items():
        if alias in query:
            return city
    return None


def _results(rows: list[tuple[str, str, str]]) -> list[SearchResult]:
    return [SearchResult(title=title, url=url, snippet=snippet) for title, url, snippet in rows]


class SimulatedWebSearch(SimulatedTool[WebSearchArgs]):
    name = WebSearchTool.name
    description = WebSearchTool.description
    args_model = WebSearchArgs

    async def simulate(self, args: WebSearchArgs) -> WebSearchResults:
        query = normalize(args.query)
        city = _city_of(query)
        if city is not None and any(w in query for w in ("hotel", "hebergement", "piscine")):
            rows = _HOTELS[city]
        elif any(word in query for word in ("soleil", "sun", "chaud", "ensoleill")):
            rows = _SUNNY_RESULTS
        elif any(word in query for word in ("meteo", "weather", "temps", "temperature")):
            rows = _WEATHER_RESULTS
        else:
            rows = _GENERIC_RESULTS
        return WebSearchResults(query=args.query, results=_results(rows[: args.max_results]))


def _all_pages() -> dict[str, tuple[str, str]]:
    """Explicit pages, plus one page per hotel built from its search snippet."""
    pages = {url: (title, snippet) for rows in _HOTELS.values() for title, url, snippet in rows}
    pages.update(_PAGES)
    return pages


class SimulatedFetchPage(SimulatedTool[FetchPageArgs]):
    name = FetchPageTool.name
    description = FetchPageTool.description
    args_model = FetchPageArgs

    async def simulate(self, args: FetchPageArgs) -> PageContent:
        url = str(args.url)
        page = _all_pages().get(url) or _all_pages().get(url.rstrip("/"))
        if page is None:
            raise ToolError(f"Could not fetch {url}: the page returned HTTP 404.")
        title, text = page
        return PageContent(url=url, title=title, text=text, truncated=False, total_chars=len(text))


# --- get_weather --------------------------------------------------------------------------

# city -> (location, conditions, max °C, min °C, precipitation mm, probability %)
_WEATHER: dict[str, tuple[Location, str, float, float, float, int]] = {
    "paris": (
        Location(
            name="Paris",
            country="France",
            region="Île-de-France",
            latitude=48.85,
            longitude=2.35,
            timezone="Europe/Paris",
        ),
        "overcast",
        17.0,
        9.0,
        0.4,
        20,
    ),
    "lisbonne": (
        Location(
            name="Lisbonne",
            country="Portugal",
            region="Lisbonne",
            latitude=38.72,
            longitude=-9.14,
            timezone="Europe/Lisbon",
        ),
        "clear sky",
        22.0,
        15.0,
        0.0,
        5,
    ),
    "tokyo": (
        Location(
            name="Tokyo",
            country="Japon",
            region="Tokyo",
            latitude=35.69,
            longitude=139.69,
            timezone="Asia/Tokyo",
        ),
        "slight rain",
        21.0,
        16.0,
        3.2,
        65,
    ),
    "springfield": (
        Location(
            name="Springfield",
            country="États-Unis",
            region="Illinois",
            latitude=39.80,
            longitude=-89.64,
            timezone="America/Chicago",
        ),
        "partly cloudy",
        19.0,
        8.0,
        0.0,
        10,
    ),
}

_WEATHER_ALIASES = {"lisbon": "lisbonne", "lisboa": "lisbonne"}

_FALLBACK_CONDITIONS = ("clear sky", "mainly clear", "partly cloudy", "overcast", "slight rain")


def _stable_int(text: str) -> int:
    """Same number for the same text on every run (unlike `hash`, which is salted)."""
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


class SimulatedWeather(SimulatedTool[WeatherArgs]):
    name = RealWeatherTool.name
    description = RealWeatherTool.description
    args_model = WeatherArgs

    def __init__(self, today: dt.date, failure: FailureMode | None = None) -> None:
        super().__init__(failure)
        self._today = today

    async def simulate(self, args: WeatherArgs) -> WeatherForecast:
        last_day = self._today + dt.timedelta(days=MAX_FORECAST_DAYS_AHEAD)
        if not self._today <= args.date <= last_day:
            raise ToolError(
                f"No forecast available for {args.date.isoformat()}: the date must be between "
                f"{self._today.isoformat()} (today) and {last_day.isoformat()}."
            )
        key = normalize(args.city.partition(",")[0].strip())
        key = _WEATHER_ALIASES.get(key, key)
        if key in _WEATHER:
            location, conditions, t_max, t_min, rain_mm, rain_pct = _WEATHER[key]
        else:
            # Like the real geocoder, any plausible city is found; its weather is made up
            # but stable for a given city and day, so the agent can compare destinations.
            seed = _stable_int(f"{key}|{args.date.isoformat()}")
            location = Location(
                name=args.city.partition(",")[0].strip().title(),
                country=None,
                region=None,
                latitude=0.0,
                longitude=0.0,
                timezone=None,
            )
            conditions = _FALLBACK_CONDITIONS[seed % len(_FALLBACK_CONDITIONS)]
            t_max = float(16 + seed % 12)
            t_min = t_max - 8
            rain_mm = 2.0 if conditions == "slight rain" else 0.0
            rain_pct = 60 if conditions == "slight rain" else seed % 20
        return WeatherForecast(
            location=location,
            date=args.date,
            conditions=conditions,
            temperature_max_c=t_max,
            temperature_min_c=t_min,
            precipitation_mm=rain_mm,
            precipitation_probability_pct=rain_pct,
            wind_speed_max_kmh=14.0,
        )


# --- convert_currency ---------------------------------------------------------------------

EUR_RATES: dict[str, float] = {
    "EUR": 1.0,
    "USD": 1.085,
    "GBP": 0.865,
    "JPY": 162.4,
    "CHF": 0.94,
    "CAD": 1.49,
}
RATE_DATE = "2026-10-13"


class SimulatedCurrency(SimulatedTool[CurrencyArgs]):
    name = CurrencyTool.name
    description = CurrencyTool.description
    args_model = CurrencyArgs

    async def simulate(self, args: CurrencyArgs) -> Conversion:
        source, target = args.from_currency, args.to_currency
        if source not in EUR_RATES or target not in EUR_RATES:
            raise ToolError(
                f"No ECB rate for {source} -> {target}: one of these currencies is not "
                "published by the European Central Bank. Convert via EUR or USD if a rate "
                "is known, or say the rate is unavailable."
            )
        rate = 1.0 if source == target else round(EUR_RATES[target] / EUR_RATES[source], 6)
        return Conversion(
            amount=args.amount,
            from_currency=source,
            to_currency=target,
            rate=rate,
            converted_amount=round(args.amount * rate, 2),
            rate_date="n/a" if source == target else RATE_DATE,
            source=CURRENCY_SOURCE,
        )


# --- find_places --------------------------------------------------------------------------


def _place(name: str, distance_m: int, address: str, cuisine: str | None = None) -> Place:
    return Place(
        name=name,
        distance_m=distance_m,
        address=address,
        latitude=0.0,
        longitude=0.0,
        website=None,
        phone=None,
        opening_hours=None,
        stars=None,
        cuisine=cuisine,
        osm_url=f"https://www.openstreetmap.org/node/{_stable_int(name) % 10**9}",
    )


_PLACES: dict[tuple[str, str], list[Place]] = {
    ("rome", "museum"): [
        _place("Palazzo Altemps", 650, "Piazza di Sant'Apollinare 46, Roma"),
        _place("Musei Capitolini", 900, "Piazza del Campidoglio 1, Roma"),
        _place("Palazzo Massimo alle Terme", 1700, "Largo di Villa Peretti 2, Roma"),
    ],
    ("tokyo", "restaurant"): [
        _place("Tsunahachi", 400, "3-31-8 Shinjuku, Tokyo", "tempura"),
        _place("Ichiran Shinjuku", 550, "3-34-11 Shinjuku, Tokyo", "ramen"),
        _place("Sushi Dai", 1200, "5-2-1 Tsukiji, Chuo, Tokyo", "sushi"),
        _place("Uobei Shibuya", 1900, "2-29-11 Dogenzaka, Shibuya, Tokyo", "sushi"),
    ],
    ("paris", "hotel"): [
        _place("Hôtel du Temple", 800, "12 rue du Temple, 75004 Paris"),
        _place("Hôtel des Arts", 1500, "5 rue Tholozé, 75018 Paris"),
    ],
    ("rome", "hotel"): [
        _place("Albergo Celio", 300, "Via dei Santi Quattro 35, Roma"),
        _place("Colosseo Budget Inn", 700, "Via Labicana 72, Roma"),
    ],
}


class SimulatedPlaces(SimulatedTool[FindPlacesArgs]):
    name = FindPlacesTool.name
    description = FindPlacesTool.description
    args_model = FindPlacesArgs

    async def simulate(self, args: FindPlacesArgs) -> FoundPlaces:
        city = _city_of(normalize(args.city)) or normalize(args.city.partition(",")[0].strip())
        found = [p for p in _PLACES.get((city, args.category), []) if p.distance_m <= args.radius_m]
        return FoundPlaces(
            city=args.city,
            category=args.category,
            radius_m=args.radius_m,
            total_found=len(found),
            places=found[: args.limit],
        )


# --- query_database & save_item -----------------------------------------------------------

_SAVED_ITEMS_COLUMNS = ["id", "kind", "name", "city", "price", "currency", "url", "created_at"]
_SAVED_ITEMS_ROWS: list[list[JsonValue]] = [
    [
        1,
        "hotel",
        "Hôtel Le Marais Bleu",
        "Paris",
        189.0,
        "EUR",
        "https://www.hotels-paris.example/marais-bleu",
        "2026-10-02T18:12:00+00:00",
    ],
    [
        2,
        "hotel",
        "Casa do Fado",
        "Lisbonne",
        140.0,
        "EUR",
        "https://www.hotels-lisboa.example/casa-do-fado",
        "2026-09-21T09:40:00+00:00",
    ],
    [
        3,
        "restaurant",
        "Time Out Market",
        "Lisbonne",
        None,
        None,
        None,
        "2026-09-21T09:41:00+00:00",
    ],
]
_TASKS_COLUMNS = ["id", "request", "status", "created_at"]
_TASKS_ROWS: list[list[JsonValue]] = [
    [
        "6f1c2a9e-0000-4000-8000-000000000001",
        "Hôtels à Paris pour le week-end du 3 octobre, budget 200 € la nuit",
        "completed",
        "2026-10-02T18:10:00+00:00",
    ],
    [
        "6f1c2a9e-0000-4000-8000-000000000002",
        "Un hôtel calme à Lisbonne près de l'Alfama",
        "completed",
        "2026-09-21T09:38:00+00:00",
    ],
]


class SimulatedQueryDatabase(SimulatedTool[QueryArgs]):
    """Checks the query like the real tool, then returns the rows of the table it reads.

    It does not run SQL: WHERE clauses are ignored, which is enough for the agent to find
    what was saved and searched before.
    """

    name = QueryDatabaseTool.name
    description = QueryDatabaseTool.description
    args_model = QueryArgs

    async def simulate(self, args: QueryArgs) -> QueryResult:
        query = normalize(check_select(args.sql))
        if "saved_items" in query:
            columns, rows = _SAVED_ITEMS_COLUMNS, _SAVED_ITEMS_ROWS
            if "'hotel'" in query:
                rows = [row for row in rows if row[1] == "hotel"]
        elif "tasks" in query:
            columns, rows = _TASKS_COLUMNS, _TASKS_ROWS
        else:
            raise ToolError("The query failed: unknown table (use tasks, steps or saved_items).")
        return QueryResult(columns=columns, rows=rows, row_count=len(rows), truncated=False)


class SimulatedSaveItem(SimulatedTool[SaveItemArgs]):
    name = SaveItemTool.name
    description = SaveItemTool.description
    args_model = SaveItemArgs

    def __init__(self, failure: FailureMode | None = None) -> None:
        super().__init__(failure)
        self.saved: list[SaveItemArgs] = []

    async def simulate(self, args: SaveItemArgs) -> SavedItemRef:
        self.saved.append(args)
        return SavedItemRef(saved=True, id=100 + len(self.saved), name=args.name)


# --- generate_report ----------------------------------------------------------------------


class SimulatedReport(SimulatedTool[ReportArgs]):
    """The real report tool (local and deterministic), with failure injection on top."""

    name = GenerateReportTool.name
    description = GenerateReportTool.description
    args_model = ReportArgs
    max_result_chars: ClassVar[int] = GenerateReportTool.max_result_chars

    def __init__(self, today: dt.date, failure: FailureMode | None = None) -> None:
        super().__init__(failure)
        self._report = GenerateReportTool(today=lambda: today)

    async def simulate(self, args: ReportArgs) -> str:
        return await self._report.run(args)


def build_registry(
    today: dt.date, failing_tools: Mapping[str, FailureMode] | None = None
) -> ToolRegistry:
    """A fresh registry of simulated tools (no cache), with the given tools failing."""
    failing = failing_tools or {}
    tools: list[AnyTool] = [
        SimulatedWebSearch(failing.get(WebSearchTool.name)),
        SimulatedFetchPage(failing.get(FetchPageTool.name)),
        SimulatedWeather(today, failing.get(RealWeatherTool.name)),
        SimulatedCurrency(failing.get(CurrencyTool.name)),
        SimulatedPlaces(failing.get(FindPlacesTool.name)),
        SimulatedReport(today, failing.get(GenerateReportTool.name)),
        SimulatedQueryDatabase(failing.get(QueryDatabaseTool.name)),
        SimulatedSaveItem(failing.get(SaveItemTool.name)),
    ]
    return ToolRegistry(tools)

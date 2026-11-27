"""get_weather: daily forecast for a city on a given date, via Open-Meteo (no API key).

Two calls: the geocoding API turns the city name into coordinates, then the forecast API
returns the daily values for that date, in the city's local time zone.
"""

import datetime as dt
from collections.abc import Callable
from typing import TypeVar

import httpx
from pydantic import BaseModel, Field, ValidationError

from app.tools.base import Tool, ToolError

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
# Open-Meteo forecasts cover today plus the next 15 days.
MAX_FORECAST_DAYS_AHEAD = 15

DAILY_VARIABLES = (
    "weather_code",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "precipitation_probability_max",
    "wind_speed_10m_max",
)

# WMO weather interpretation codes, as documented by Open-Meteo.
WEATHER_CODES: dict[int, str] = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    56: "light freezing drizzle",
    57: "dense freezing drizzle",
    61: "slight rain",
    63: "moderate rain",
    65: "heavy rain",
    66: "light freezing rain",
    67: "heavy freezing rain",
    71: "slight snowfall",
    73: "moderate snowfall",
    75: "heavy snowfall",
    77: "snow grains",
    80: "slight rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",
    85: "slight snow showers",
    86: "heavy snow showers",
    95: "thunderstorm",
    96: "thunderstorm with slight hail",
    99: "thunderstorm with heavy hail",
}


class WeatherArgs(BaseModel):
    city: str = Field(
        min_length=1,
        max_length=100,
        description="City name, optionally with the country, e.g. 'Paris' or 'Paris, France'.",
    )
    date: dt.date = Field(
        description=(
            f"Day of the forecast, ISO format YYYY-MM-DD. "
            f"Must be between today and {MAX_FORECAST_DAYS_AHEAD} days from now."
        )
    )


class Location(BaseModel):
    name: str
    country: str | None
    region: str | None
    latitude: float
    longitude: float
    timezone: str | None


class WeatherForecast(BaseModel):
    location: Location
    date: dt.date
    conditions: str
    temperature_max_c: float | None
    temperature_min_c: float | None
    precipitation_mm: float | None
    precipitation_probability_pct: int | None
    wind_speed_max_kmh: float | None


# --- Open-Meteo response shapes (only the fields we use) ---------------------------------


class _GeocodingResult(BaseModel):
    name: str
    latitude: float
    longitude: float
    country: str | None = None
    admin1: str | None = None
    timezone: str | None = None


class _GeocodingResponse(BaseModel):
    # The key is missing altogether when nothing matches.
    results: list[_GeocodingResult] = []


class _Daily(BaseModel):
    time: list[dt.date]
    weather_code: list[int | None]
    temperature_2m_max: list[float | None]
    temperature_2m_min: list[float | None]
    precipitation_sum: list[float | None]
    precipitation_probability_max: list[int | None]
    wind_speed_10m_max: list[float | None]


class _ForecastResponse(BaseModel):
    daily: _Daily


_ResponseT = TypeVar("_ResponseT", bound=BaseModel)


def _parse(response: httpx.Response, model: type[_ResponseT]) -> _ResponseT:
    """Check the status and decode the body; an unexpected shape is reported to the LLM."""
    response.raise_for_status()
    try:
        return model.model_validate_json(response.content)
    except ValidationError as exc:
        raise ToolError("Open-Meteo returned an unexpected response.") from exc


class WeatherTool(Tool[WeatherArgs]):
    name = "get_weather"
    description = (
        "Get the daily weather forecast for a city on a given date: conditions, min/max "
        "temperature (°C), precipitation (mm and probability) and max wind speed (km/h). "
        f"Only works from today up to {MAX_FORECAST_DAYS_AHEAD} days ahead."
    )
    args_model = WeatherArgs

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        today: Callable[[], dt.date] = dt.date.today,
    ) -> None:
        self._client = client
        self._today = today

    async def run(self, args: WeatherArgs) -> WeatherForecast:
        self._check_date(args.date)
        location = await self._geocode(args.city)
        return await self._forecast(location, args.date)

    def _check_date(self, date: dt.date) -> None:
        today = self._today()
        last_day = today + dt.timedelta(days=MAX_FORECAST_DAYS_AHEAD)
        if not today <= date <= last_day:
            raise ToolError(
                f"No forecast available for {date.isoformat()}: the date must be between "
                f"{today.isoformat()} (today) and {last_day.isoformat()}."
            )

    async def _geocode(self, city: str) -> Location:
        # The geocoding API matches a bare name only: "Paris, France" must be split.
        name, _, country_hint = (part.strip() for part in city.partition(","))
        response = await self._client.get(
            GEOCODING_URL,
            params={"name": name, "count": 10, "language": "fr", "format": "json"},
        )
        results = _parse(response, _GeocodingResponse).results
        if country_hint:
            hint = country_hint.casefold()
            results = [r for r in results if r.country and hint in r.country.casefold()]
        if not results:
            raise ToolError(f"City {city!r} not found. Check the spelling or try a nearby city.")

        # Results are sorted by relevance (population), so the first is the likeliest match.
        best = results[0]
        return Location(
            name=best.name,
            country=best.country,
            region=best.admin1,
            latitude=best.latitude,
            longitude=best.longitude,
            timezone=best.timezone,
        )

    async def _forecast(self, location: Location, date: dt.date) -> WeatherForecast:
        response = await self._client.get(
            FORECAST_URL,
            params={
                "latitude": location.latitude,
                "longitude": location.longitude,
                "daily": ",".join(DAILY_VARIABLES),
                "timezone": "auto",
                "start_date": date.isoformat(),
                "end_date": date.isoformat(),
            },
        )
        daily = _parse(response, _ForecastResponse).daily
        if date not in daily.time:
            raise ToolError(f"Open-Meteo returned no forecast for {date.isoformat()}.")

        i = daily.time.index(date)
        code = daily.weather_code[i]
        return WeatherForecast(
            location=location,
            date=date,
            conditions=WEATHER_CODES.get(code, "unknown") if code is not None else "unknown",
            temperature_max_c=daily.temperature_2m_max[i],
            temperature_min_c=daily.temperature_2m_min[i],
            precipitation_mm=daily.precipitation_sum[i],
            precipitation_probability_pct=daily.precipitation_probability_max[i],
            wind_speed_max_kmh=daily.wind_speed_10m_max[i],
        )

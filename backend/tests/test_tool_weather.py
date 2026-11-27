"""get_weather against mocked Open-Meteo APIs (respx): no real network call."""

import datetime as dt
import json
from collections.abc import AsyncIterator

import httpx
import pytest
import respx

from app.llm import ToolCall
from app.tools import ToolError, ToolRegistry
from app.tools.weather import FORECAST_URL, GEOCODING_URL, WeatherArgs, WeatherTool

TODAY = dt.date(2026, 10, 11)
FRIDAY = dt.date(2026, 10, 16)

PARIS_FR = {
    "name": "Paris",
    "latitude": 48.85341,
    "longitude": 2.3488,
    "country": "France",
    "admin1": "Île-de-France",
    "timezone": "Europe/Paris",
}
PARIS_US = {
    "name": "Paris",
    "latitude": 33.66094,
    "longitude": -95.55551,
    "country": "États-Unis",
    "admin1": "Texas",
    "timezone": "America/Chicago",
}


def _forecast(day: dt.date, weather_code: int | None = 61) -> dict[str, object]:
    return {
        "latitude": 48.86,
        "longitude": 2.34,
        "timezone": "Europe/Paris",
        "daily": {
            "time": [day.isoformat()],
            "weather_code": [weather_code],
            "temperature_2m_max": [17.4],
            "temperature_2m_min": [9.1],
            "precipitation_sum": [3.2],
            "precipitation_probability_max": [70],
            "wind_speed_10m_max": [21.5],
        },
    }


@pytest.fixture
async def tool() -> AsyncIterator[WeatherTool]:
    async with httpx.AsyncClient() as client:
        yield WeatherTool(client, today=lambda: TODAY)


@respx.mock
async def test_geocodes_then_returns_the_daily_forecast(tool: WeatherTool) -> None:
    geocoding = respx.get(GEOCODING_URL).mock(
        return_value=httpx.Response(200, json={"results": [PARIS_FR, PARIS_US]})
    )
    forecast = respx.get(FORECAST_URL).mock(
        return_value=httpx.Response(200, json=_forecast(FRIDAY))
    )

    result = await tool.run(WeatherArgs(city="Paris", date=FRIDAY))

    assert geocoding.calls.last.request.url.params["name"] == "Paris"
    params = forecast.calls.last.request.url.params
    assert (params["latitude"], params["longitude"]) == ("48.85341", "2.3488")
    assert params["start_date"] == params["end_date"] == "2026-10-16"
    assert params["timezone"] == "auto"
    assert "temperature_2m_max" in params["daily"]

    assert result.location.name == "Paris"
    assert result.location.country == "France"
    assert result.location.timezone == "Europe/Paris"
    assert result.date == FRIDAY
    assert result.conditions == "slight rain"
    assert result.temperature_max_c == 17.4
    assert result.temperature_min_c == 9.1
    assert result.precipitation_mm == 3.2
    assert result.precipitation_probability_pct == 70
    assert result.wind_speed_max_kmh == 21.5


@respx.mock
async def test_country_hint_picks_the_right_homonym(tool: WeatherTool) -> None:
    geocoding = respx.get(GEOCODING_URL).mock(
        return_value=httpx.Response(200, json={"results": [PARIS_FR, PARIS_US]})
    )
    respx.get(FORECAST_URL).mock(return_value=httpx.Response(200, json=_forecast(FRIDAY)))

    result = await tool.run(WeatherArgs(city="Paris, États-Unis", date=FRIDAY))

    assert geocoding.calls.last.request.url.params["name"] == "Paris"
    assert result.location.region == "Texas"


@respx.mock
async def test_unknown_city(tool: WeatherTool) -> None:
    # Open-Meteo omits "results" entirely when nothing matches.
    respx.get(GEOCODING_URL).mock(return_value=httpx.Response(200, json={"generationtime_ms": 1}))
    forecast = respx.get(FORECAST_URL)

    with pytest.raises(ToolError, match="City 'Atlantide' not found"):
        await tool.run(WeatherArgs(city="Atlantide", date=FRIDAY))
    assert not forecast.called


@pytest.mark.parametrize("day", [TODAY - dt.timedelta(days=1), TODAY + dt.timedelta(days=16)])
@respx.mock
async def test_dates_outside_the_forecast_window_are_refused(
    tool: WeatherTool, day: dt.date
) -> None:
    geocoding = respx.get(GEOCODING_URL)

    with pytest.raises(ToolError, match="between 2026-10-11 \\(today\\) and 2026-10-26"):
        await tool.run(WeatherArgs(city="Paris", date=day))
    assert not geocoding.called


@respx.mock
async def test_unknown_weather_code(tool: WeatherTool) -> None:
    respx.get(GEOCODING_URL).mock(return_value=httpx.Response(200, json={"results": [PARIS_FR]}))
    respx.get(FORECAST_URL).mock(
        return_value=httpx.Response(200, json=_forecast(FRIDAY, weather_code=None))
    )

    result = await tool.run(WeatherArgs(city="Paris", date=FRIDAY))

    assert result.conditions == "unknown"


@respx.mock
async def test_unexpected_response_shape(tool: WeatherTool) -> None:
    respx.get(GEOCODING_URL).mock(return_value=httpx.Response(200, json={"results": [PARIS_FR]}))
    respx.get(FORECAST_URL).mock(return_value=httpx.Response(200, json={"oops": True}))

    with pytest.raises(ToolError, match="unexpected response"):
        await tool.run(WeatherArgs(city="Paris", date=FRIDAY))


# --- Through the registry, as the agent loop will call it -------------------------------


@respx.mock
async def test_via_registry_success(tool: WeatherTool) -> None:
    respx.get(GEOCODING_URL).mock(return_value=httpx.Response(200, json={"results": [PARIS_FR]}))
    respx.get(FORECAST_URL).mock(return_value=httpx.Response(200, json=_forecast(FRIDAY)))
    registry = ToolRegistry([tool])

    result = await registry.execute(
        ToolCall(name="get_weather", arguments={"city": "Paris", "date": "2026-10-16"})
    )

    assert result.ok
    payload = json.loads(result.content)
    assert payload["location"]["name"] == "Paris"
    assert payload["temperature_max_c"] == 17.4


async def test_via_registry_bad_date_format(tool: WeatherTool) -> None:
    registry = ToolRegistry([tool])

    result = await registry.execute(
        ToolCall(name="get_weather", arguments={"city": "Paris", "date": "vendredi"})
    )

    assert not result.ok
    assert "date: Input should be a valid date" in json.loads(result.content)["error"]


@respx.mock
async def test_via_registry_server_error(tool: WeatherTool) -> None:
    respx.get(GEOCODING_URL).mock(return_value=httpx.Response(502, text="Bad Gateway"))
    registry = ToolRegistry([tool])

    result = await registry.execute(
        ToolCall(name="get_weather", arguments={"city": "Paris", "date": "2026-10-16"})
    )

    assert not result.ok
    assert json.loads(result.content)["error"] == (
        "get_weather failed: the external service returned HTTP 502."
    )


@respx.mock
async def test_via_registry_network_error(tool: WeatherTool) -> None:
    respx.get(GEOCODING_URL).mock(side_effect=httpx.ConnectTimeout("timeout"))
    registry = ToolRegistry([tool])

    result = await registry.execute(
        ToolCall(name="get_weather", arguments={"city": "Paris", "date": "2026-10-16"})
    )

    assert not result.ok
    assert "did not respond in time" in json.loads(result.content)["error"]


def test_schema_sent_to_the_llm(tool: WeatherTool) -> None:
    [definition] = ToolRegistry([tool]).definitions()

    assert definition.name == "get_weather"
    assert definition.parameters["required"] == ["city", "date"]
    properties = definition.parameters["properties"]
    assert isinstance(properties, dict)
    assert properties["date"] == {
        "type": "string",
        "format": "date",
        "title": "Date",
        "description": (
            "Day of the forecast, ISO format YYYY-MM-DD. "
            "Must be between today and 15 days from now."
        ),
    }

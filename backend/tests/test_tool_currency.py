"""convert_currency against a mocked Frankfurter API (respx): no real network call."""

import json
from collections.abc import AsyncIterator

import httpx
import pytest
import respx

from app.llm import ToolCall
from app.llm.types import JsonObject
from app.tools import ToolError, ToolRegistry
from app.tools.currency import LATEST_URL, CurrencyArgs, CurrencyTool


def _args(amount: float, source: str, target: str) -> CurrencyArgs:
    # Validated through the aliases, exactly like the arguments sent by the LLM.
    return CurrencyArgs.model_validate({"amount": amount, "from": source, "to": target})


@pytest.fixture
async def tool() -> AsyncIterator[CurrencyTool]:
    async with httpx.AsyncClient() as client:
        yield CurrencyTool(client)


@respx.mock
async def test_converts_with_the_latest_ecb_rate(tool: CurrencyTool) -> None:
    route = respx.get(LATEST_URL).mock(
        return_value=httpx.Response(
            200,
            json={"amount": 1.0, "base": "EUR", "date": "2026-10-09", "rates": {"USD": 1.0842}},
        )
    )

    result = await tool.run(_args(150, "EUR", "USD"))

    params = route.calls.last.request.url.params
    assert (params["base"], params["symbols"]) == ("EUR", "USD")
    assert result.amount == 150
    assert (result.from_currency, result.to_currency) == ("EUR", "USD")
    assert result.rate == 1.0842
    assert result.converted_amount == 162.63
    # Friday's rate on a Sunday: the date tells the LLM how fresh the rate is.
    assert result.rate_date == "2026-10-09"
    assert "BCE" in result.source


@respx.mock
async def test_codes_are_normalized(tool: CurrencyTool) -> None:
    route = respx.get(LATEST_URL).mock(
        return_value=httpx.Response(200, json={"date": "2026-10-09", "rates": {"JPY": 162.3}})
    )

    result = await tool.run(_args(10, " eur", "jpy"))

    assert route.calls.last.request.url.params["symbols"] == "JPY"
    assert result.converted_amount == 1623.0


async def test_same_currency_needs_no_call(tool: CurrencyTool) -> None:
    # No respx route: any HTTP request would fail the test.
    with respx.mock:
        result = await tool.run(_args(42.5, "EUR", "EUR"))

    assert result.rate == 1.0
    assert result.converted_amount == 42.5


@pytest.mark.parametrize("status", [404, 422])
@respx.mock
async def test_unsupported_currency(tool: CurrencyTool, status: int) -> None:
    respx.get(LATEST_URL).mock(return_value=httpx.Response(status, json={"message": "not found"}))

    with pytest.raises(ToolError, match="No ECB rate for EUR -> XOF"):
        await tool.run(_args(100, "EUR", "XOF"))


@respx.mock
async def test_rate_missing_from_the_response(tool: CurrencyTool) -> None:
    respx.get(LATEST_URL).mock(
        return_value=httpx.Response(200, json={"date": "2026-10-09", "rates": {}})
    )

    with pytest.raises(ToolError, match="No ECB rate"):
        await tool.run(_args(100, "EUR", "MAD"))


@respx.mock
async def test_unexpected_response_shape(tool: CurrencyTool) -> None:
    respx.get(LATEST_URL).mock(return_value=httpx.Response(200, json={"oops": True}))

    with pytest.raises(ToolError, match="unexpected response"):
        await tool.run(_args(100, "EUR", "USD"))


# --- Through the registry, as the agent loop will call it -------------------------------


@respx.mock
async def test_via_registry_with_from_and_to(tool: CurrencyTool) -> None:
    respx.get(LATEST_URL).mock(
        return_value=httpx.Response(200, json={"date": "2026-10-09", "rates": {"GBP": 0.85}})
    )

    result = await ToolRegistry([tool]).execute(
        ToolCall(name="convert_currency", arguments={"amount": 200, "from": "EUR", "to": "GBP"})
    )

    assert result.ok
    assert json.loads(result.content)["converted_amount"] == 170.0


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ({"amount": -5, "from": "EUR", "to": "USD"}, "amount: Input should be greater than 0"),
        ({"amount": 5, "from": "euro", "to": "USD"}, "from: String should match pattern"),
        ({"amount": 5, "from": "EUR"}, "to: Field required"),
    ],
)
async def test_via_registry_invalid_arguments(
    tool: CurrencyTool, arguments: JsonObject, expected: str
) -> None:
    result = await ToolRegistry([tool]).execute(
        ToolCall(name="convert_currency", arguments=arguments)
    )

    assert not result.ok
    assert expected in json.loads(result.content)["error"]


def test_schema_uses_from_and_to() -> None:
    schema = CurrencyArgs.model_json_schema()

    assert schema["required"] == ["amount", "from", "to"]
    assert schema["properties"]["from"]["pattern"] == "^[A-Z]{3}$"

"""convert_currency: convert an amount between currencies via Frankfurter (no API key).

Frankfurter serves the European Central Bank reference rates: about 30 currencies, one
rate per business day (published around 16:00 CET). On weekends and holidays the latest
rate is the previous business day's, so the rate date is always returned with the result.
"""

from typing import Annotated

import httpx
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError

from app.tools.base import Tool, ToolError

LATEST_URL = "https://api.frankfurter.dev/v1/latest"
SOURCE = "Frankfurter (taux de référence BCE)"
CURRENCY_PATTERN = r"^[A-Z]{3}$"


def _normalize_code(value: object) -> object:
    # Runs before the pattern check, so "eur" or " Eur " are accepted. Non-strings are left
    # to Pydantic, which reports them as a normal validation error.
    return value.strip().upper() if isinstance(value, str) else value


CurrencyCode = Annotated[str, BeforeValidator(_normalize_code)]


class CurrencyArgs(BaseModel):
    # `from` is a Python keyword: the field is exposed to the LLM under its alias.
    model_config = ConfigDict(populate_by_name=True)

    amount: float = Field(gt=0, description="Amount to convert, e.g. 150.")
    from_currency: CurrencyCode = Field(
        alias="from",
        pattern=CURRENCY_PATTERN,
        description="Source currency, ISO 4217 code, e.g. EUR.",
    )
    to_currency: CurrencyCode = Field(
        alias="to",
        pattern=CURRENCY_PATTERN,
        description="Target currency, ISO 4217 code, e.g. USD, GBP, JPY.",
    )


class Conversion(BaseModel):
    amount: float
    from_currency: str
    to_currency: str
    rate: float
    converted_amount: float
    rate_date: str
    source: str


class _FrankfurterResponse(BaseModel):
    date: str
    rates: dict[str, float]


class CurrencyTool(Tool[CurrencyArgs]):
    name = "convert_currency"
    description = (
        "Convert an amount from one currency to another with the latest European Central "
        "Bank reference rate (about 30 major currencies, updated once per business day). "
        "Returns the rate, the converted amount and the date of the rate."
    )
    args_model = CurrencyArgs

    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client

    async def run(self, args: CurrencyArgs) -> Conversion:
        source, target = args.from_currency, args.to_currency
        if source == target:
            rate, rate_date = 1.0, "n/a"
        else:
            rate, rate_date = await self._latest_rate(source, target)

        return Conversion(
            amount=args.amount,
            from_currency=source,
            to_currency=target,
            rate=rate,
            converted_amount=round(args.amount * rate, 2),
            rate_date=rate_date,
            source=SOURCE,
        )

    async def _latest_rate(self, source: str, target: str) -> tuple[float, str]:
        response = await self._client.get(LATEST_URL, params={"base": source, "symbols": target})
        # Frankfurter answers 404 (or 422) for a currency it does not publish.
        if response.status_code in (404, 422):
            raise self._unsupported(source, target)
        response.raise_for_status()
        try:
            data = _FrankfurterResponse.model_validate_json(response.content)
        except ValidationError as exc:
            raise ToolError("Frankfurter returned an unexpected response.") from exc
        if target not in data.rates:
            raise self._unsupported(source, target)
        return data.rates[target], data.date

    @staticmethod
    def _unsupported(source: str, target: str) -> ToolError:
        return ToolError(
            f"No ECB rate for {source} -> {target}: one of these currencies is not published "
            "by the European Central Bank. Convert via EUR or USD if a rate is known, or say "
            "the rate is unavailable."
        )

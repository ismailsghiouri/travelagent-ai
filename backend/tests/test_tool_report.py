import datetime as dt
from typing import Any

import pytest
from pydantic import ValidationError

from app.llm import ToolCall
from app.tools import GenerateReportTool, ToolRegistry
from app.tools.report import ReportArgs

TODAY = dt.date(2026, 10, 11)

ARGS: dict[str, Any] = {
    "title": "Hôtels à Paris pour vendredi",
    "summary": "Trois hôtels trouvés près du Louvre, de **180 à 260 EUR** la nuit.",
    "comparison": {
        "columns": ["Hôtel", "Prix / nuit", "Quartier"],
        "rows": [
            ["Hôtel du Louvre", "210 EUR", "1er"],
            ["Le Marais | Suites", "180 EUR", "4e\narrondissement"],
        ],
    },
    "recommendation": "Le Marais Suites : le moins cher et bien situé.",
    "sources": [
        {"label": "Booking.com [Paris]", "url": "https://example.com/hotels?q=(paris)"},
        {"label": "OpenStreetMap"},
    ],
}


@pytest.fixture
def tool() -> GenerateReportTool:
    return GenerateReportTool(today=lambda: TODAY)


async def test_renders_every_section_in_order(tool: GenerateReportTool) -> None:
    report = await tool.run(ReportArgs.model_validate(ARGS))

    assert report == (
        "# Hôtels à Paris pour vendredi\n"
        "\n"
        "_Rapport généré le 11 octobre 2026 par TravelAgent AI._\n"
        "\n"
        "## Résumé\n"
        "\n"
        "Trois hôtels trouvés près du Louvre, de **180 à 260 EUR** la nuit.\n"
        "\n"
        "## Comparatif\n"
        "\n"
        "| Hôtel | Prix / nuit | Quartier |\n"
        "| --- | --- | --- |\n"
        "| Hôtel du Louvre | 210 EUR | 1er |\n"
        "| Le Marais \\| Suites | 180 EUR | 4e arrondissement |\n"
        "\n"
        "## Recommandation\n"
        "\n"
        "Le Marais Suites : le moins cher et bien situé.\n"
        "\n"
        "## Sources\n"
        "\n"
        "1. [Booking.com \\[Paris\\]](<https://example.com/hotels?q=(paris)>)\n"
        "2. OpenStreetMap\n"
    )


async def test_the_comparison_table_is_optional(tool: GenerateReportTool) -> None:
    report = await tool.run(ReportArgs.model_validate({**ARGS, "comparison": None}))

    assert "## Comparatif" not in report
    assert "## Résumé" in report
    assert "## Recommandation" in report


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"sources": []}, "sources"),
        ({"summary": ""}, "summary"),
        ({"comparison": {"columns": ["A"], "rows": [["x"]]}}, "comparison.columns"),
        ({"comparison": {"columns": ["A", "B"], "rows": [["x"]]}}, "row 1 has 1 cells"),
        ({"sources": [{"label": "X", "url": "ftp://example.com"}]}, "sources.0.url"),
    ],
)
def test_rejects_invalid_arguments(change: dict[str, Any], error: str) -> None:
    with pytest.raises(ValidationError, match=error.replace(".", r"\.")):
        ReportArgs.model_validate({**ARGS, **change})


async def test_the_largest_report_is_never_truncated(tool: GenerateReportTool) -> None:
    # Every field at its maximum, made of characters that get escaped (worst case).
    pipes = "|" * 100
    args = ReportArgs.model_validate(
        {
            "title": "t" * 100,
            "summary": "s" * 1200,
            "comparison": {"columns": ["c" * 40] * 6, "rows": [[pipes] * 6] * 10},
            "recommendation": "r" * 1200,
            "sources": [{"label": "[" * 100, "url": "https://e.com/" + "u" * 486}] * 8,
        }
    )

    result = await ToolRegistry([tool]).execute(
        ToolCall(name="generate_report", arguments=args.model_dump(mode="json"))
    )

    assert result.ok
    assert len(result.content) <= tool.max_result_chars
    assert "truncated" not in result.content


async def test_via_registry_is_not_cached(tool: GenerateReportTool) -> None:
    result = await ToolRegistry([tool]).execute(ToolCall(name="generate_report", arguments=ARGS))

    assert result.ok
    assert not result.cached
    assert result.content.startswith("# Hôtels à Paris pour vendredi")
    assert tool.cacheable is False

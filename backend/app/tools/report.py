"""generate_report: turn what the agent found into a structured Markdown report.

The LLM fills in the sections (summary, comparison table, recommendation, sources) with
facts from earlier tool results; this tool only lays them out the same way every time.
It is local and deterministic: no network, no database.

Every field is bounded, so the largest possible report still fits in `max_result_chars`
and is never truncated on its way back to the LLM.
"""

import datetime as dt
from collections.abc import Callable
from typing import Annotated, ClassVar, Self

from pydantic import BaseModel, Field, HttpUrl, UrlConstraints, model_validator

from app.tools.base import Tool

FRENCH_MONTHS = (
    "janvier",
    "février",
    "mars",
    "avril",
    "mai",
    "juin",
    "juillet",
    "août",
    "septembre",
    "octobre",
    "novembre",
    "décembre",
)

SourceUrl = Annotated[HttpUrl, UrlConstraints(max_length=500)]


class ComparisonTable(BaseModel):
    columns: list[Annotated[str, Field(min_length=1, max_length=40)]] = Field(
        min_length=2,
        max_length=6,
        description='Column headers, the first one names the options, e.g. ["Hôtel", '
        '"Prix / nuit", "Quartier", "Note"].',
    )
    rows: list[list[Annotated[str, Field(max_length=100)]]] = Field(
        min_length=1,
        max_length=10,
        description="One row per option, one cell per column, in the same order as "
        'columns. Write units in the cells, e.g. "210 EUR". Use "n/d" for unknown values.',
    )

    @model_validator(mode="after")
    def _rows_match_columns(self) -> Self:
        for index, row in enumerate(self.rows, start=1):
            if len(row) != len(self.columns):
                raise ValueError(
                    f"row {index} has {len(row)} cells but there are {len(self.columns)} columns"
                )
        return self


class ReportSource(BaseModel):
    label: str = Field(
        min_length=1,
        max_length=100,
        description='What the source is, e.g. "Booking.com - Hôtel du Louvre" or "Open-Meteo".',
    )
    url: SourceUrl | None = Field(
        default=None, description="Page URL, when the fact comes from a web page."
    )


class ReportArgs(BaseModel):
    title: str = Field(min_length=1, max_length=100, description="Report title, in French.")
    summary: str = Field(
        min_length=1,
        max_length=1200,
        description="Short summary of the findings, in French Markdown.",
    )
    comparison: ComparisonTable | None = Field(
        default=None, description="Table comparing the options, when there are several."
    )
    recommendation: str = Field(
        min_length=1,
        max_length=1200,
        description="Which option to choose and why, in French Markdown.",
    )
    sources: list[ReportSource] = Field(
        min_length=1,
        max_length=8,
        description="Every source of the facts in the report (web pages, services).",
    )


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _cell(text: str) -> str:
    # A pipe would split the cell in two; line breaks would end the table row.
    return _one_line(text).replace("|", "\\|")


def _link_label(text: str) -> str:
    return _one_line(text).replace("[", "\\[").replace("]", "\\]")


def french_date(day: dt.date) -> str:
    return f"{day.day} {FRENCH_MONTHS[day.month - 1]} {day.year}"


def render_table(table: ComparisonTable) -> str:
    lines = [
        "| " + " | ".join(_cell(column) for column in table.columns) + " |",
        "|" + " --- |" * len(table.columns),
    ]
    lines += ["| " + " | ".join(_cell(cell) for cell in row) + " |" for row in table.rows]
    return "\n".join(lines)


def render_source(source: ReportSource) -> str:
    label = _link_label(source.label)
    # <...> around the URL: parentheses inside it cannot end the link early.
    return f"[{label}](<{source.url}>)" if source.url is not None else label


def render_report(args: ReportArgs, today: dt.date) -> str:
    """The report as Markdown. Headings and fixed texts are in French (shown to the user)."""
    sections = [
        f"# {_one_line(args.title)}",
        f"_Rapport généré le {french_date(today)} par TravelAgent AI._",
        f"## Résumé\n\n{args.summary.strip()}",
    ]
    if args.comparison is not None:
        sections.append(f"## Comparatif\n\n{render_table(args.comparison)}")
    sections.append(f"## Recommandation\n\n{args.recommendation.strip()}")
    sources = "\n".join(
        f"{number}. {render_source(source)}" for number, source in enumerate(args.sources, 1)
    )
    sections.append(f"## Sources\n\n{sources}")
    return "\n\n".join(sections) + "\n"


class GenerateReportTool(Tool[ReportArgs]):
    name = "generate_report"
    description = (
        "Lay out a structured Markdown report: summary, comparison table of the options, "
        "recommendation and numbered sources. Call it once, at the end, when the user asks "
        "for a summary, a comparison or a report, with facts that come from earlier tool "
        "results only. Returns the Markdown report."
    )
    args_model = ReportArgs
    # Rendering is cheaper than a database round-trip: nothing to gain from the cache.
    cacheable = False
    # Upper bound of the largest report the argument limits allow (see the tests).
    max_result_chars: ClassVar[int] = 24_000

    def __init__(self, *, today: Callable[[], dt.date] = dt.date.today) -> None:
        self._today = today

    async def run(self, args: ReportArgs) -> str:
        return render_report(args, self._today())

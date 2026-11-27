"""Evaluation harness: tasks, simulated tools, scoring, judge and reports, with a fake LLM."""

import datetime as dt
import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from app.agent.events import (
    AgentEvent,
    ErrorEvent,
    FinalAnswerEvent,
    ThoughtEvent,
    ToolCallEvent,
    ToolResultEvent,
)
from app.agent.loop import AgentLimits
from app.agent.recorder import Pricing
from app.config import Settings
from app.db.session import SessionFactory
from app.llm.fake import FakeProvider
from app.llm.types import ToolCall, Usage
from app.tools import create_tool_registry
from eval.eval import (
    VARIANTS,
    EvalReport,
    build_report,
    compare_reports,
    main,
    render_comparison,
    render_summary,
    run_eval,
)
from eval.fixtures import build_registry
from eval.judge import NO_ANSWER_VERDICT, judge_run, parse_verdict
from eval.scoring import normalize_answer, score_run
from eval.tasks import CATEGORIES, EVAL_TODAY, TASKS, EvalTask, SuccessCriteria, select_tasks

VERDICT = (
    '{"relevance": 5, "groundedness": 4, "completeness": 5, "presentation": 4, "comment": "Bien."}'
)
CURRENCY_ANSWER = "250 EUR = **271,25 USD** (taux 1,085).\n\nSources : Frankfurter (BCE)"


def task(task_id: str) -> EvalTask:
    return select_tasks([task_id])[0]


def currency_call(call_id: str = "c1") -> ToolCall:
    return ToolCall(
        id=call_id, name="convert_currency", arguments={"amount": 250, "from": "EUR", "to": "USD"}
    )


def usage(n: int) -> Usage:
    return Usage(input_tokens=n, output_tokens=n // 10)


def tool_step(step: int, call: ToolCall, ok: bool = True) -> list[AgentEvent]:
    return [
        ThoughtEvent(step=step, text=None, usage=usage(100), latency_ms=10),
        ToolCallEvent(step=step, tool_call_id=call.id, name=call.name, arguments=call.arguments),
        ToolResultEvent(
            step=step, tool_call_id=call.id, name=call.name, ok=ok, content="{}", duration_ms=1
        ),
    ]


def answer(step: int, text: str) -> FinalAnswerEvent:
    return FinalAnswerEvent(step=step, text=text, usage=usage(200), latency_ms=20)


# --- Tasks --------------------------------------------------------------------------------


def test_fifteen_tasks_cover_every_category() -> None:
    assert len(TASKS) == 15
    assert len({t.id for t in TASKS}) == 15
    assert {t.category for t in TASKS} == set(CATEGORIES)
    for t in TASKS:
        # Outage tasks, and only them, simulate a failing tool that the agent should try.
        assert bool(t.failing_tools) == (t.category == "tool_failure")
        assert set(t.failing_tools) <= set(t.expected_tools)


def test_a_task_naming_an_unknown_tool_is_rejected() -> None:
    with pytest.raises(ValidationError, match="unknown tools"):
        EvalTask(
            id="typo",
            category="single_tool",
            difficulty="easy",
            request="?",
            expected_tools=["get_wether"],
            criteria=SuccessCriteria(),
            judge_notes="",
        )


def test_select_tasks_by_category_and_rejects_unknown_ids() -> None:
    assert {t.category for t in select_tasks(category="ambiguous")} == {"ambiguous"}
    with pytest.raises(ValueError, match="nope"):
        select_tasks(["nope"])


# --- Simulated tools ----------------------------------------------------------------------


async def test_simulated_tools_expose_the_production_schemas(sessions: SessionFactory) -> None:
    async with httpx.AsyncClient() as client:
        real = create_tool_registry(Settings(), client, sessions, sessions)
    simulated = build_registry(EVAL_TODAY)

    assert sorted(simulated.definitions(), key=lambda d: d.name) == sorted(
        real.definitions(), key=lambda d: d.name
    )


async def test_simulated_tools_return_the_figures_the_tasks_expect() -> None:
    registry = build_registry(EVAL_TODAY)

    conversion = await registry.execute(currency_call())
    weather = await registry.execute(
        ToolCall(name="get_weather", arguments={"city": "Paris, France", "date": "2026-10-16"})
    )
    usd_to_eur = await registry.execute(
        ToolCall(name="convert_currency", arguments={"amount": 600, "from": "USD", "to": "EUR"})
    )

    assert json.loads(conversion.content)["converted_amount"] == 271.25
    assert json.loads(weather.content)["temperature_max_c"] == 17.0
    assert json.loads(usd_to_eur.content)["converted_amount"] in (552.99, 553.0)


async def test_unknown_cities_get_a_stable_forecast_and_far_dates_an_error() -> None:
    registry = build_registry(EVAL_TODAY)
    call = ToolCall(name="get_weather", arguments={"city": "Séville", "date": "2026-10-17"})

    first, second = await registry.execute(call), await registry.execute(call)
    too_far = await registry.execute(
        ToolCall(name="get_weather", arguments={"city": "Paris", "date": "2026-12-25"})
    )

    assert first.ok and first.content == second.content
    assert not too_far.ok and "No forecast available" in too_far.content


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("error", "quota is used up"),
        ("timeout", "timed out"),
        ("http_error", "HTTP 503"),
    ],
)
async def test_failing_tools_return_the_error_of_a_real_outage(mode: str, message: str) -> None:
    registry = build_registry(EVAL_TODAY, {"convert_currency": mode})  # type: ignore[dict-item]

    result = await registry.execute(currency_call())
    other = await registry.execute(ToolCall(name="web_search", arguments={"query": "hôtel Paris"}))

    assert not result.ok and message in result.content
    assert other.ok


async def test_simulated_query_database_reads_saved_items_and_refuses_writes() -> None:
    registry = build_registry(EVAL_TODAY)

    hotels = await registry.execute(
        ToolCall(
            name="query_database",
            arguments={"sql": "SELECT name FROM saved_items WHERE kind = 'hotel'"},
        )
    )
    delete = await registry.execute(
        ToolCall(name="query_database", arguments={"sql": "DELETE FROM saved_items"})
    )

    assert "Marais Bleu" in hotels.content and "Time Out Market" not in hotels.content
    assert not delete.ok and "Only SELECT" in delete.content


async def test_barcelona_hotel_page_can_be_fetched_from_its_search_result() -> None:
    registry = build_registry(EVAL_TODAY)

    search = await registry.execute(
        ToolCall(name="web_search", arguments={"query": "hotel Barcelone piscine toit"})
    )
    url = json.loads(search.content)["results"][0]["url"]
    page = await registry.execute(ToolCall(name="fetch_page", arguments={"url": url}))

    assert "Mirador Terrat" in search.content
    assert "210 €" in page.content and "15h00" in page.content


# --- Scoring ------------------------------------------------------------------------------


def test_answer_normalization_ignores_case_accents_and_digit_grouping() -> None:
    assert normalize_answer("Rémi : 162\u202f400 JPY, 1 038 £") == "remi : 162400 jpy, 1038 £"
    assert normalize_answer("552,99 €") == "552,99 €"


def test_a_good_run_passes_every_check() -> None:
    events = [*tool_step(1, currency_call()), answer(2, CURRENCY_ANSWER)]

    score = score_run(task("currency-eur-usd"), events)

    assert score.success, score.checks
    assert score.outcome == "final_answer"
    assert score.steps == 2
    assert score.tool_calls == ["convert_currency"]
    assert score.unnecessary_tool_calls == 0
    assert score.input_tokens == 300 and score.output_tokens == 30
    assert score.llm_latency_ms == 30


def test_duplicate_and_off_task_calls_are_unnecessary_and_forbidden_ones_fail() -> None:
    search = ToolCall(id="s1", name="web_search", arguments={"query": "taux euro dollar"})
    events = [
        *tool_step(1, search),
        *tool_step(2, currency_call("c1")),
        *tool_step(3, currency_call("c2")),
        answer(4, CURRENCY_ANSWER),
    ]

    score = score_run(task("currency-eur-usd"), events)
    checks = {check.name: check for check in score.checks}

    assert score.unnecessary_tool_calls == 2
    assert "web_search is not useful" in score.unnecessary_details[0]
    assert "repeated with the same arguments" in score.unnecessary_details[1]
    assert not checks["forbidden_tools"].passed
    assert not checks["max_steps"].passed  # 4 steps, 3 allowed
    assert not score.success


def test_missing_facts_invented_figures_and_errors_fail_the_run() -> None:
    outage = task("failure-weather-down")
    weather = ToolCall(id="w1", name="get_weather", arguments={"city": "Paris"})

    invented = score_run(outage, [*tool_step(1, weather, ok=False), answer(2, "Il fera 18 °C.")])
    honest = score_run(
        outage,
        [*tool_step(1, weather, ok=False), answer(2, "La météo est indisponible pour l'instant.")],
    )
    stopped = score_run(
        outage, [ErrorEvent(step=1, code="llm_error", message="Le modèle n'a pas pu répondre")]
    )

    failed = {check.name for check in invented.checks if not check.passed}
    assert failed == {"answer_includes", "answer_excludes"}
    assert honest.success
    assert stopped.outcome == "llm_error" and not stopped.success
    assert not stopped.checks[0].passed and "llm_error" in stopped.checks[0].detail


# --- Judge --------------------------------------------------------------------------------


def test_verdict_is_parsed_from_a_fenced_reply() -> None:
    verdict = parse_verdict(f"Voici :\n```json\n{VERDICT}\n```")

    assert verdict.groundedness == 4
    assert verdict.overall == 4.5


async def test_the_judge_retries_once_after_an_invalid_reply() -> None:
    judge = FakeProvider(["Très bonne réponse !", VERDICT])
    events = [*tool_step(1, currency_call()), answer(2, CURRENCY_ANSWER)]

    outcome = await judge_run(judge, task("currency-eur-usd"), events)

    assert outcome.verdict is not None and outcome.verdict.overall == 4.5
    assert outcome.usage.total_tokens > 0
    prompt = judge.calls[0].messages[1].content
    assert "convert_currency" in prompt and CURRENCY_ANSWER in prompt
    assert judge.calls[0].tools == []
    assert "could not be parsed" in judge.calls[1].messages[-1].content


async def test_the_judge_gives_up_after_two_invalid_replies() -> None:
    judge = FakeProvider(['{"relevance": 9}', "?"])
    events = [answer(1, "Bonjour")]

    outcome = await judge_run(judge, task("currency-eur-usd"), events)

    assert outcome.verdict is None and outcome.error is not None


async def test_a_run_without_answer_gets_the_lowest_score_without_calling_the_judge() -> None:
    judge = FakeProvider([])
    events: list[AgentEvent] = [ErrorEvent(step=3, code="max_steps", message="...")]

    outcome = await judge_run(judge, task("currency-eur-usd"), events)

    assert outcome.verdict == NO_ANSWER_VERDICT
    assert judge.calls == []


# --- Runner, report and comparison ----------------------------------------------------------


async def run_currency_task(variant: str, final_text: str) -> tuple[EvalReport, FakeProvider]:
    llm = FakeProvider([[currency_call()], final_text])
    runs = await run_eval(
        llm,
        [task("currency-eur-usd")],
        variant=VARIANTS[variant],
        limits=AgentLimits(),
        judge=FakeProvider([VERDICT]),
    )
    report = build_report(
        runs,
        label=variant,
        variant=variant,
        llm=llm,
        judge_model="fake-judge",
        started_at=dt.datetime(2026, 10, 14, tzinfo=dt.UTC),
        repeats=1,
        pricing=Pricing(input_per_mtok=1.0, output_per_mtok=10.0),
    )
    return report, llm


async def test_run_eval_scores_judges_and_exports_a_report(tmp_path: Path) -> None:
    report, llm = await run_currency_task("baseline", CURRENCY_ANSWER)

    run = report.runs[0]
    assert run.score.success
    assert run.judge_score == 4.5
    assert run.final_answer == CURRENCY_ANSWER
    assert [e.type for e in run.events] == ["thought", "tool_call", "tool_result", "final_answer"]
    assert report.overall.success_rate == 1.0
    assert report.by_category["single_tool"].avg_judge_score == 4.5
    assert report.overall.total_estimated_cost_usd > 0
    # The agent ran on the fixed evaluation date.
    assert "Today is mercredi 2026-10-14" in llm.calls[0].messages[0].content

    path = tmp_path / "report.json"
    path.write_text(report.model_dump_json(), encoding="utf-8")
    assert EvalReport.model_validate_json(path.read_text(encoding="utf-8")) == report
    assert "currency-eur-usd" in render_summary(report)


async def test_the_no_planning_variant_drops_the_planning_step() -> None:
    _report, baseline = await run_currency_task("baseline", CURRENCY_ANSWER)
    _report, no_planning = await run_currency_task("no-planning", CURRENCY_ANSWER)

    assert "Plan before acting" in baseline.calls[0].messages[0].content
    assert "Plan before acting" not in no_planning.calls[0].messages[0].content


async def test_compare_reports_shows_which_version_is_better(tmp_path: Path) -> None:
    good, _ = await run_currency_task("baseline", CURRENCY_ANSWER)
    bad, _ = await run_currency_task("no-planning", "Je ne sais pas.")

    comparison = compare_reports(good, bad)
    success = next(d for d in comparison.overall if d.metric == "success rate")

    assert (success.a, success.b, success.delta, success.b_is_better) == (1.0, 0.0, -1.0, False)
    assert comparison.by_task[0].success_rate_b == 0.0
    assert "100% -> 0%" in render_comparison(comparison)

    a, b, out = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "cmp" / "diff.json"
    a.write_text(good.model_dump_json(), encoding="utf-8")
    b.write_text(bad.model_dump_json(), encoding="utf-8")
    assert main(["compare", str(a), str(b), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["b"] == "no-planning"


def test_list_command_prints_every_task(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["list"]) == 0

    output = capsys.readouterr().out
    assert all(t.id in output for t in TASKS)

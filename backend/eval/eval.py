"""Evaluate the agent on the tasks of `tasks.py` and compare two versions.

From backend/:
    python -m eval.eval list
    python -m eval.eval run --variant baseline
    python -m eval.eval run --variant no-planning --repeats 3
    python -m eval.eval compare eval/results/A.json eval/results/B.json

`run` plays every task against the simulated tools (`fixtures.py`) with the LLM configured
in .env, scores each run (`scoring.py`), asks an LLM judge to grade the answer
(`judge.py`), prints a summary table and writes everything to a JSON report. `compare`
reads two reports and prints the difference, metric by metric and task by task.
"""

import argparse
import asyncio
import datetime as dt
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from app.agent.events import AgentEvent
from app.agent.loop import Agent, AgentLimits
from app.agent.prompts import build_system_prompt
from app.agent.recorder import Pricing
from app.config import Settings, get_settings
from app.llm.base import LLMProvider
from app.llm.factory import create_provider
from app.llm.types import Usage
from eval.fixtures import build_registry
from eval.judge import JudgeOutcome, judge_run
from eval.scoring import RunScore, score_run
from eval.tasks import CATEGORIES, EVAL_TODAY, TASKS, Category, EvalTask, select_tasks

RESULTS_DIR = Path(__file__).parent / "results"
REPORT_SCHEMA_VERSION = 1


# --- Variants: the versions of the agent that can be compared ---------------------------


@dataclass(frozen=True)
class Variant:
    description: str
    system_prompt: Callable[[dt.date], str]


VARIANTS: dict[str, Variant] = {
    "baseline": Variant(
        description="Current system prompt, with the planning step.",
        system_prompt=build_system_prompt,
    ),
    "no-planning": Variant(
        description="Same prompt without the 'plan before acting' step.",
        system_prompt=partial(build_system_prompt, planning=False),
    ),
}


# --- Report models (the JSON export) ------------------------------------------------------


class RunRecord(BaseModel):
    """One run of one task: its score, the judge's verdict and the full trace."""

    model_config = ConfigDict(frozen=True)

    task_id: str
    category: Category
    difficulty: str
    attempt: int
    # Wall-clock duration of the run (LLM calls + tools), judge excluded.
    latency_ms: float
    score: RunScore
    # None when the judge was disabled.
    judge: JudgeOutcome | None
    final_answer: str | None
    events: list[AgentEvent]

    @property
    def judge_score(self) -> float | None:
        verdict = self.judge.verdict if self.judge is not None else None
        return verdict.overall if verdict is not None else None


class Stats(BaseModel):
    """Aggregate of several runs (one task, one category or the whole evaluation)."""

    model_config = ConfigDict(frozen=True)

    runs: int
    success_rate: float
    avg_steps: float
    avg_tool_calls: float
    avg_unnecessary_calls: float
    avg_failed_tool_calls: float
    avg_tokens: float
    avg_latency_ms: float
    # Mean judge score over the graded runs; None when no run was graded.
    avg_judge_score: float | None
    judged_runs: int
    total_estimated_cost_usd: float


class EvalReport(BaseModel):
    schema_version: int = REPORT_SCHEMA_VERSION
    label: str
    variant: str
    variant_description: str
    llm_provider: str
    llm_model: str
    judge_model: str | None
    eval_today: dt.date
    started_at: dt.datetime
    repeats: int
    overall: Stats
    by_category: dict[str, Stats]
    by_task: dict[str, Stats]
    runs: list[RunRecord]


def compute_stats(runs: Sequence[RunRecord], pricing: Pricing) -> Stats:
    def mean(values: Sequence[float]) -> float:
        return statistics.fmean(values) if values else 0.0

    judged = [score for run in runs if (score := run.judge_score) is not None]
    return Stats(
        runs=len(runs),
        success_rate=mean([1.0 if run.score.success else 0.0 for run in runs]),
        avg_steps=mean([run.score.steps for run in runs]),
        avg_tool_calls=mean([len(run.score.tool_calls) for run in runs]),
        avg_unnecessary_calls=mean([run.score.unnecessary_tool_calls for run in runs]),
        avg_failed_tool_calls=mean([run.score.failed_tool_calls for run in runs]),
        avg_tokens=mean([run.score.input_tokens + run.score.output_tokens for run in runs]),
        avg_latency_ms=mean([run.latency_ms for run in runs]),
        avg_judge_score=round(mean(judged), 2) if judged else None,
        judged_runs=len(judged),
        total_estimated_cost_usd=sum(
            pricing.estimate(
                Usage(input_tokens=r.score.input_tokens, output_tokens=r.score.output_tokens)
            )
            for r in runs
        ),
    )


def build_report(
    runs: Sequence[RunRecord],
    *,
    label: str,
    variant: str,
    llm: LLMProvider,
    judge_model: str | None,
    started_at: dt.datetime,
    repeats: int,
    pricing: Pricing,
) -> EvalReport:
    by_category = {
        category: compute_stats(selected, pricing)
        for category in CATEGORIES
        if (selected := [run for run in runs if run.category == category])
    }
    task_ids = list(dict.fromkeys(run.task_id for run in runs))
    by_task = {
        task_id: compute_stats([run for run in runs if run.task_id == task_id], pricing)
        for task_id in task_ids
    }
    return EvalReport(
        label=label,
        variant=variant,
        variant_description=VARIANTS[variant].description,
        llm_provider=llm.name,
        llm_model=llm.model,
        judge_model=judge_model,
        eval_today=EVAL_TODAY,
        started_at=started_at,
        repeats=repeats,
        overall=compute_stats(runs, pricing),
        by_category=by_category,
        by_task=by_task,
        runs=list(runs),
    )


# --- Running ------------------------------------------------------------------------------


async def run_task(
    llm: LLMProvider,
    task: EvalTask,
    *,
    variant: Variant,
    limits: AgentLimits,
    judge: LLMProvider | None,
    attempt: int = 1,
) -> RunRecord:
    """Run the agent once on `task` with fresh simulated tools, then score and judge it."""
    agent = Agent(
        llm,
        build_registry(EVAL_TODAY, task.failing_tools),
        limits=limits,
        today=lambda: EVAL_TODAY,
        system_prompt=variant.system_prompt,
    )
    started = time.perf_counter()
    result = await agent.run_to_completion(task.request)
    latency_ms = (time.perf_counter() - started) * 1000
    return RunRecord(
        task_id=task.id,
        category=task.category,
        difficulty=task.difficulty,
        attempt=attempt,
        latency_ms=latency_ms,
        score=score_run(task, result.events),
        judge=await judge_run(judge, task, result.events) if judge is not None else None,
        final_answer=result.final_answer,
        events=result.events,
    )


async def run_eval(
    llm: LLMProvider,
    tasks: Sequence[EvalTask],
    *,
    variant: Variant,
    limits: AgentLimits,
    judge: LLMProvider | None,
    repeats: int = 1,
    pause_seconds: float = 0.0,
    progress: Callable[[str], None] = lambda _line: None,
) -> list[RunRecord]:
    """Run every task `repeats` times, one run at a time (free LLM tiers are rate-limited)."""
    runs: list[RunRecord] = []
    total = len(tasks) * repeats
    for attempt in range(1, repeats + 1):
        for task in tasks:
            if runs and pause_seconds > 0:
                await asyncio.sleep(pause_seconds)
            run = await run_task(
                llm, task, variant=variant, limits=limits, judge=judge, attempt=attempt
            )
            runs.append(run)
            progress(f"[{len(runs)}/{total}] {task.id} #{attempt}: {_run_line(run)}")
    return runs


def _run_line(run: RunRecord) -> str:
    score = run.score
    failed = [check.name for check in score.checks if not check.passed]
    status = "OK" if score.success else f"FAIL ({', '.join(failed)})"
    judge = f"{run.judge_score:.2f}" if run.judge_score is not None else "-"
    return (
        f"{status} | {score.steps} steps, {len(score.tool_calls)} calls "
        f"({score.unnecessary_tool_calls} unnecessary), "
        f"{score.input_tokens + score.output_tokens} tokens, "
        f"{run.latency_ms / 1000:.1f} s, judge {judge}"
    )


# --- Tables -------------------------------------------------------------------------------


def format_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Plain-text table; columns of figures ("12", "-0.5", "80% -> 90%") are right-aligned."""
    widths = [max(len(row[i]) for row in [headers, *rows]) for i in range(len(headers))]
    numeric = [
        i > 0 and all(row[i][:1] in "0123456789+-" for row in rows) for i in range(len(headers))
    ]

    def line(cells: Sequence[str]) -> str:
        return "  ".join(
            cell.rjust(width) if right else cell.ljust(width)
            for cell, width, right in zip(cells, widths, numeric, strict=True)
        ).rstrip()

    separator = "  ".join("-" * width for width in widths)
    return "\n".join([line(headers), separator, *(line(row) for row in rows)])


STATS_HEADERS = ["", "runs", "success", "steps", "calls", "unneeded", "tokens", "latency", "judge"]


def _stats_cells(name: str, stats: Stats) -> list[str]:
    judge = f"{stats.avg_judge_score:.2f}" if stats.avg_judge_score is not None else "-"
    return [
        name,
        str(stats.runs),
        f"{stats.success_rate:.0%}",
        f"{stats.avg_steps:.1f}",
        f"{stats.avg_tool_calls:.1f}",
        f"{stats.avg_unnecessary_calls:.1f}",
        f"{stats.avg_tokens:,.0f}",
        f"{stats.avg_latency_ms / 1000:.1f} s",
        judge,
    ]


def render_summary(report: EvalReport) -> str:
    title = (
        f"Evaluation '{report.label}' - variant {report.variant} - "
        f"{report.llm_provider}/{report.llm_model} - judge: {report.judge_model or 'off'}"
    )
    task_rows = [_stats_cells(task_id, stats) for task_id, stats in report.by_task.items()]
    category_rows = [_stats_cells(name, stats) for name, stats in report.by_category.items()]
    category_rows.append(_stats_cells("ALL", report.overall))
    cost = f"Estimated LLM cost (agent only): ${report.overall.total_estimated_cost_usd:.4f}"
    return "\n\n".join(
        [
            title,
            format_table(["task", *STATS_HEADERS[1:]], task_rows),
            format_table(["category", *STATS_HEADERS[1:]], category_rows),
            cost,
        ]
    )


# --- Comparison ---------------------------------------------------------------------------

# (label, attribute of Stats, format of a value, "higher is better")
_COMPARED_METRICS: list[tuple[str, str, str, bool]] = [
    ("success rate", "success_rate", "{:.0%}", True),
    ("avg steps", "avg_steps", "{:.2f}", False),
    ("avg tool calls", "avg_tool_calls", "{:.2f}", False),
    ("avg unnecessary calls", "avg_unnecessary_calls", "{:.2f}", False),
    ("avg failed tool calls", "avg_failed_tool_calls", "{:.2f}", False),
    ("avg tokens", "avg_tokens", "{:,.0f}", False),
    ("avg latency (ms)", "avg_latency_ms", "{:,.0f}", False),
    ("avg judge score", "avg_judge_score", "{:.2f}", True),
    ("est. cost (USD)", "total_estimated_cost_usd", "{:.4f}", False),
]


class MetricDelta(BaseModel):
    metric: str
    a: float | None
    b: float | None
    delta: float | None
    # True when B is better than A, None when equal or not comparable.
    b_is_better: bool | None


class TaskDelta(BaseModel):
    task_id: str
    success_rate_a: float | None
    success_rate_b: float | None
    avg_steps_a: float | None
    avg_steps_b: float | None
    judge_a: float | None
    judge_b: float | None


class Comparison(BaseModel):
    a: str
    b: str
    overall: list[MetricDelta]
    by_category: dict[str, list[MetricDelta]]
    by_task: list[TaskDelta]


def _deltas(a: Stats | None, b: Stats | None) -> list[MetricDelta]:
    deltas = []
    for label, attribute, _fmt, higher_is_better in _COMPARED_METRICS:
        value_a: float | None = getattr(a, attribute) if a is not None else None
        value_b: float | None = getattr(b, attribute) if b is not None else None
        delta = value_b - value_a if value_a is not None and value_b is not None else None
        better = None if not delta else (delta > 0) == higher_is_better
        deltas.append(
            MetricDelta(metric=label, a=value_a, b=value_b, delta=delta, b_is_better=better)
        )
    return deltas


def compare_reports(a: EvalReport, b: EvalReport) -> Comparison:
    categories = [c for c in CATEGORIES if c in a.by_category or c in b.by_category]
    task_ids = list(dict.fromkeys([*a.by_task, *b.by_task]))
    by_task = []
    for task_id in task_ids:
        stats_a, stats_b = a.by_task.get(task_id), b.by_task.get(task_id)
        by_task.append(
            TaskDelta(
                task_id=task_id,
                success_rate_a=stats_a.success_rate if stats_a else None,
                success_rate_b=stats_b.success_rate if stats_b else None,
                avg_steps_a=stats_a.avg_steps if stats_a else None,
                avg_steps_b=stats_b.avg_steps if stats_b else None,
                judge_a=stats_a.avg_judge_score if stats_a else None,
                judge_b=stats_b.avg_judge_score if stats_b else None,
            )
        )
    return Comparison(
        a=a.label,
        b=b.label,
        overall=_deltas(a.overall, b.overall),
        by_category={
            category: _deltas(a.by_category.get(category), b.by_category.get(category))
            for category in categories
        },
        by_task=by_task,
    )


def _fmt(value: float | None, fmt: str) -> str:
    return "-" if value is None else fmt.format(value)


def _delta_cell(delta: MetricDelta, fmt: str) -> str:
    if delta.delta is None:
        return "-"
    text = fmt.format(delta.delta)
    # A difference that rounds to zero ("-0") is noise, not an improvement.
    rounds_to_zero = not any(digit in text for digit in "123456789")
    marker = "" if rounds_to_zero else {True: " +", False: " -", None: ""}[delta.b_is_better]
    return f"{'+' if delta.delta >= 0 else ''}{text}{marker}"


def render_comparison(comparison: Comparison) -> str:
    formats = {label: fmt for label, _attr, fmt, _better in _COMPARED_METRICS}

    def metric_rows(deltas: Sequence[MetricDelta]) -> list[list[str]]:
        return [
            [
                d.metric,
                _fmt(d.a, formats[d.metric]),
                _fmt(d.b, formats[d.metric]),
                _delta_cell(d, formats[d.metric]),
            ]
            for d in deltas
        ]

    headers = ["metric", f"A: {comparison.a}", f"B: {comparison.b}", "B - A"]
    sections = [
        f"Comparison A = '{comparison.a}' vs B = '{comparison.b}' "
        "(in the last column, '+' marks B better and '-' B worse)",
        format_table(headers, metric_rows(comparison.overall)),
    ]
    for category, deltas in comparison.by_category.items():
        success = [d for d in deltas if d.metric in ("success rate", "avg judge score")]
        sections.append(format_table([category, *headers[1:]], metric_rows(success)))

    task_rows = [
        [
            t.task_id,
            f"{_fmt(t.success_rate_a, '{:.0%}')} -> {_fmt(t.success_rate_b, '{:.0%}')}",
            f"{_fmt(t.avg_steps_a, '{:.1f}')} -> {_fmt(t.avg_steps_b, '{:.1f}')}",
            f"{_fmt(t.judge_a, '{:.2f}')} -> {_fmt(t.judge_b, '{:.2f}')}",
        ]
        for t in comparison.by_task
    ]
    sections.append(format_table(["task", "success A -> B", "steps", "judge"], task_rows))
    return "\n\n".join(sections)


def load_report(path: Path) -> EvalReport:
    return EvalReport.model_validate_json(path.read_text(encoding="utf-8"))


# --- Command line -------------------------------------------------------------------------


def _create_judge(settings: Settings, model: str | None) -> LLMProvider:
    """The judge: same provider as the agent, with another model when one is given."""
    if model is None:
        return create_provider(settings)
    field = "gemini_model" if settings.llm_provider == "gemini" else "ollama_model"
    return create_provider(settings.model_copy(update={field: model}))


async def _command_run(args: argparse.Namespace) -> int:
    settings = get_settings()
    tasks = select_tasks(args.tasks.split(",") if args.tasks else None, args.category)
    if not tasks:
        print("No task matches the selection.", file=sys.stderr)
        return 2
    variant = VARIANTS[args.variant]
    label = args.label or args.variant
    llm = create_provider(settings)
    judge = None if args.no_judge else _create_judge(settings, args.judge_model)
    started_at = dt.datetime.now(dt.UTC)
    try:
        runs = await run_eval(
            llm,
            tasks,
            variant=variant,
            limits=AgentLimits.from_settings(settings),
            judge=judge,
            repeats=args.repeats,
            pause_seconds=args.pause,
            progress=lambda line: print(line, file=sys.stderr, flush=True),
        )
    finally:
        await llm.aclose()
        if judge is not None:
            await judge.aclose()

    report = build_report(
        runs,
        label=label,
        variant=args.variant,
        llm=llm,
        judge_model=judge.model if judge is not None else None,
        started_at=started_at,
        repeats=args.repeats,
        pricing=Pricing.from_settings(settings),
    )
    out: Path = args.out or RESULTS_DIR / f"{started_at:%Y%m%d-%H%M%S}-{label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    print(render_summary(report))
    print(f"\nReport written to {out}")
    return 0


def _command_compare(args: argparse.Namespace) -> int:
    comparison = compare_reports(load_report(args.a), load_report(args.b))
    print(render_comparison(comparison))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(comparison.model_dump_json(indent=2), encoding="utf-8")
        print(f"\nComparison written to {args.out}")
    return 0


def _command_list(_args: argparse.Namespace) -> int:
    rows = [
        [
            task.id,
            task.category,
            task.difficulty,
            ", ".join(task.expected_tools) or "-",
            ", ".join(f"{name}={mode}" for name, mode in task.failing_tools.items()) or "-",
        ]
        for task in TASKS
    ]
    print(format_table(["task", "category", "difficulty", "expected tools", "outage"], rows))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m eval.eval", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run the evaluation and write a JSON report")
    run.add_argument("--variant", choices=sorted(VARIANTS), default="baseline")
    run.add_argument("--label", help="name of this run in reports (default: the variant)")
    run.add_argument("--tasks", help="comma-separated task ids (default: all)")
    run.add_argument("--category", choices=CATEGORIES)
    run.add_argument("--repeats", type=int, default=1, help="runs per task (LLMs vary)")
    run.add_argument("--no-judge", action="store_true", help="skip the LLM-as-judge grading")
    run.add_argument("--judge-model", help="model of the judge (default: the agent's model)")
    run.add_argument("--pause", type=float, default=0.0, help="seconds between runs")
    run.add_argument("--out", type=Path, help="report path (default: eval/results/...)")

    compare = commands.add_parser("compare", help="compare two JSON reports")
    compare.add_argument("a", type=Path, help="report A (reference)")
    compare.add_argument("b", type=Path, help="report B (candidate)")
    compare.add_argument("--out", type=Path, help="also write the comparison as JSON")

    commands.add_parser("list", help="list the tasks")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        return asyncio.run(_command_run(args))
    if args.command == "compare":
        return _command_compare(args)
    return _command_list(args)


if __name__ == "__main__":
    sys.exit(main())

"""Score one run of a task: deterministic success checks and efficiency metrics.

A run succeeds when every check passes:
- `final_answer`: the run ended with an answer (not a guardrail or LLM error);
- `expected_tools`: every expected tool was called at least once;
- `forbidden_tools`: no forbidden tool was called;
- `answer_includes` / `answer_excludes`: expected facts present, invented ones absent;
- `max_steps`: no more LLM calls than the task allows.

A tool call is *unnecessary* when its tool is neither expected nor optional for the task,
or when it repeats an earlier call with the same arguments (the result cannot change).
"""

import json
import re
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from app.agent.events import (
    AgentEvent,
    ErrorEvent,
    FinalAnswerEvent,
    ThoughtEvent,
    ToolCallEvent,
    ToolResultEvent,
)
from app.llm.types import Usage
from eval.fixtures import normalize
from eval.tasks import EvalTask

# "162 400" -> "162400", so figures match however the LLM groups the digits (`normalize`
# already turns no-break spaces into plain ones). "552,99" and "552.99" are left alone.
_DIGIT_GROUP_SPACE = re.compile(r"(?<=\d) (?=\d{3}(?!\d))")


def normalize_answer(text: str) -> str:
    return _DIGIT_GROUP_SPACE.sub("", normalize(text))


class Check(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    passed: bool
    detail: str = ""


class RunScore(BaseModel):
    """Everything measured on one run, judge excluded."""

    model_config = ConfigDict(frozen=True)

    success: bool
    checks: list[Check]
    # "final_answer", or the code of the error that stopped the run.
    outcome: str
    # LLM calls, final answer included.
    steps: int
    tool_calls: list[str]
    failed_tool_calls: int
    unnecessary_tool_calls: int
    unnecessary_details: list[str]
    input_tokens: int
    output_tokens: int
    # Sum of the LLM call latencies (the wall-clock time of the run also counts the tools).
    llm_latency_ms: float


def _contains(answer: str, needle: str) -> bool:
    return normalize_answer(needle) in answer


def _unnecessary_calls(task: EvalTask, calls: Sequence[ToolCallEvent]) -> list[str]:
    allowed = {*task.expected_tools, *task.optional_tools}
    seen: set[tuple[str, str]] = set()
    details = []
    for call in calls:
        signature = (call.name, json.dumps(call.arguments, sort_keys=True))
        if call.name not in allowed:
            details.append(f"step {call.step}: {call.name} is not useful for this task")
        elif signature in seen:
            details.append(f"step {call.step}: {call.name} repeated with the same arguments")
        seen.add(signature)
    return details


def score_run(task: EvalTask, events: Sequence[AgentEvent]) -> RunScore:
    calls = [e for e in events if isinstance(e, ToolCallEvent)]
    results = [e for e in events if isinstance(e, ToolResultEvent)]
    last = events[-1] if events else None
    answer = last.text if isinstance(last, FinalAnswerEvent) else None
    called = {call.name for call in calls}
    steps = last.step if last is not None else 0

    checks: list[Check] = []
    if answer is not None:
        checks.append(Check(name="final_answer", passed=True))
    else:
        reason = f"{last.code}: {last.message}" if isinstance(last, ErrorEvent) else "no event"
        checks.append(Check(name="final_answer", passed=False, detail=reason))

    missing = [name for name in task.expected_tools if name not in called]
    checks.append(
        Check(
            name="expected_tools",
            passed=not missing,
            detail=f"not called: {', '.join(missing)}" if missing else "",
        )
    )
    forbidden = [name for name in task.criteria.forbidden_tools if name in called]
    checks.append(
        Check(
            name="forbidden_tools",
            passed=not forbidden,
            detail=f"called: {', '.join(forbidden)}" if forbidden else "",
        )
    )

    normalized = normalize_answer(answer or "")
    if task.criteria.answer_includes:
        absent = [
            group
            for group in task.criteria.answer_includes
            if not any(_contains(normalized, option) for option in group)
        ]
        checks.append(
            Check(
                name="answer_includes",
                passed=answer is not None and not absent,
                detail="; ".join(f"none of {group}" for group in absent),
            )
        )
    if task.criteria.answer_excludes:
        present = [text for text in task.criteria.answer_excludes if _contains(normalized, text)]
        checks.append(
            Check(
                name="answer_excludes",
                passed=answer is not None and not present,
                detail=f"found: {present}" if present else "",
            )
        )

    checks.append(
        Check(
            name="max_steps",
            passed=steps <= task.criteria.max_steps,
            detail=f"{steps} steps (max {task.criteria.max_steps})",
        )
    )

    usage = Usage()
    llm_latency_ms = 0.0
    for event in events:
        if isinstance(event, ThoughtEvent | FinalAnswerEvent):
            usage += event.usage
            llm_latency_ms += event.latency_ms

    unnecessary = _unnecessary_calls(task, calls)
    return RunScore(
        success=all(check.passed for check in checks),
        checks=checks,
        outcome=(
            "final_answer"
            if answer is not None
            else last.code
            if isinstance(last, ErrorEvent)
            else "no_event"
        ),
        steps=steps,
        tool_calls=[call.name for call in calls],
        failed_tool_calls=sum(not result.ok for result in results),
        unnecessary_tool_calls=len(unnecessary),
        unnecessary_details=unnecessary,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        llm_latency_ms=llm_latency_ms,
    )

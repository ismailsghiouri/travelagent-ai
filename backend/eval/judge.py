"""LLM-as-judge: grade the quality of the final answer (the report) of one run.

The judge sees the request, notes on what a good answer contains, the tool calls with
their results (so it can tell sourced facts from invented ones) and the final answer. It
replies with a JSON object of four 1-5 scores, parsed with Pydantic; an invalid reply gets
one retry with the parsing error, then the run is left ungraded.

It goes through the same `LLMProvider` interface as the agent, without tools.
"""

import json
import re
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field, computed_field

from app.agent.events import AgentEvent, FinalAnswerEvent, ToolCallEvent, ToolResultEvent
from app.llm.base import LLMError, LLMProvider
from app.llm.types import (
    AssistantMessage,
    Message,
    SystemMessage,
    TextResponse,
    Usage,
    UserMessage,
)
from eval.tasks import EvalTask

# Tool results are cut in the judge prompt: enough to check the figures, not the whole page.
MAX_RESULT_CHARS_FOR_JUDGE = 1500

JUDGE_SYSTEM_PROMPT = """\
You are a strict evaluator of an AI travel assistant. You grade its final answer to one \
user request. The assistant had tools; you see every tool call and its result. The answer \
must be in French.

Score each criterion from 1 (very poor) to 5 (excellent):
- relevance: answers exactly what was asked; states its assumptions when the request is \
ambiguous.
- groundedness: every figure and fact (price, rate, temperature, address...) comes from a \
tool result shown below; a tool failure is reported honestly instead of being papered \
over. Any invented figure caps this score at 2.
- completeness: covers every part of the request, with the expected facts (see the notes).
- presentation: clear, concise French Markdown (tables to compare, sources listed at the \
end), no copy of raw tool output.

Reply with one JSON object and nothing else:
{"relevance": <1-5>, "groundedness": <1-5>, "completeness": <1-5>, \
"presentation": <1-5>, "comment": "<one or two sentences explaining the main weakness>"}
"""


class JudgeVerdict(BaseModel):
    model_config = ConfigDict(frozen=True)

    relevance: int = Field(ge=1, le=5)
    groundedness: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    presentation: int = Field(ge=1, le=5)
    comment: str = ""

    @computed_field  # type: ignore[prop-decorator]  # pydantic's documented pattern
    @property
    def overall(self) -> float:
        scores = (self.relevance, self.groundedness, self.completeness, self.presentation)
        return round(sum(scores) / len(scores), 2)


class JudgeOutcome(BaseModel):
    """The verdict, or why there is none; plus what the judge itself cost."""

    model_config = ConfigDict(frozen=True)

    verdict: JudgeVerdict | None
    error: str | None = None
    usage: Usage = Usage()


# A run without a final answer has no report to grade: it gets the lowest score.
NO_ANSWER_VERDICT = JudgeVerdict(
    relevance=1,
    groundedness=1,
    completeness=1,
    presentation=1,
    comment="No final answer: the run was stopped before answering.",
)

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def parse_verdict(text: str) -> JudgeVerdict:
    """Read the verdict from the reply, tolerating code fences or text around the JSON."""
    match = _JSON_OBJECT.search(text)
    if match is None:
        raise ValueError("the reply contains no JSON object")
    return JudgeVerdict.model_validate_json(match.group(0))


def _shorten(text: str) -> str:
    if len(text) <= MAX_RESULT_CHARS_FOR_JUDGE:
        return text
    return text[:MAX_RESULT_CHARS_FOR_JUDGE] + " [...]"


def build_judge_prompt(task: EvalTask, events: Sequence[AgentEvent], answer: str) -> str:
    lines = [
        f"# User request\n{task.request}",
        f"# What a good answer contains (evaluator notes)\n{task.judge_notes}",
        "# Tool calls and results",
    ]
    results = {e.tool_call_id: e for e in events if isinstance(e, ToolResultEvent)}
    calls = [e for e in events if isinstance(e, ToolCallEvent)]
    for call in calls:
        result = results.get(call.tool_call_id)
        status = "missing" if result is None else ("ok" if result.ok else "ERROR")
        content = _shorten(result.content) if result is not None else ""
        arguments = json.dumps(call.arguments, ensure_ascii=False)
        lines.append(f"- {call.name}({arguments}) -> [{status}] {content}")
    if not calls:
        lines.append("(no tool was called)")
    lines.append(f"# Final answer of the assistant\n{answer}")
    return "\n\n".join(lines)


async def judge_run(
    judge: LLMProvider, task: EvalTask, events: Sequence[AgentEvent]
) -> JudgeOutcome:
    last = events[-1] if events else None
    if not isinstance(last, FinalAnswerEvent):
        return JudgeOutcome(verdict=NO_ANSWER_VERDICT)

    messages: list[Message] = [
        SystemMessage(content=JUDGE_SYSTEM_PROMPT),
        UserMessage(content=build_judge_prompt(task, events, last.text)),
    ]
    usage = Usage()
    error = ""
    for _attempt in range(2):
        try:
            response = await judge.chat(messages)
        except LLMError as exc:
            return JudgeOutcome(verdict=None, error=f"judge call failed: {exc}", usage=usage)
        usage += response.usage
        text = response.text if isinstance(response, TextResponse) else ""
        try:
            return JudgeOutcome(verdict=parse_verdict(text), usage=usage)
        except ValueError as exc:  # pydantic's ValidationError included
            error = f"invalid verdict: {exc}"
            messages += [
                AssistantMessage(content=text or "(no text)"),
                UserMessage(
                    content=f"Your reply could not be parsed ({error}). Reply with the JSON "
                    "object only, every score an integer from 1 to 5."
                ),
            ]
    return JudgeOutcome(verdict=None, error=error, usage=usage)

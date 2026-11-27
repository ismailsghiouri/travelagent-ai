"""Agent loop: scripted FakeProvider runs against toy tools, no network."""

import asyncio
import datetime as dt
import json

from pydantic import BaseModel, JsonValue

from app.agent import (
    Agent,
    AgentEventAdapter,
    AgentLimits,
    ErrorEvent,
    FinalAnswerEvent,
    ThoughtEvent,
    ToolCallEvent,
    ToolResultEvent,
)
from app.llm import AssistantMessage, LLMError, ToolCall, ToolMessage, Usage, UserMessage
from app.llm.fake import FakeProvider, ScriptedReply
from app.tools import Tool, ToolError, ToolRegistry

TODAY = dt.date(2026, 10, 14)  # a Wednesday


class CityArgs(BaseModel):
    city: str


class WeatherStub(Tool[CityArgs]):
    name = "get_weather"
    description = "Weather in a city."
    args_model = CityArgs

    async def run(self, args: CityArgs) -> dict[str, JsonValue]:
        if args.city == "Atlantis":
            raise ToolError(f"City {args.city!r} not found.")
        return {"city": args.city, "temp_c": 18}


class AmountArgs(BaseModel):
    amount: float
    to: str


class CurrencyStub(Tool[AmountArgs]):
    name = "convert_currency"
    description = "Convert EUR to another currency."
    args_model = AmountArgs

    async def run(self, args: AmountArgs) -> dict[str, JsonValue]:
        return {"amount": args.amount * 1.1, "currency": args.to}


class QueryArgs(BaseModel):
    query: str


class SearchStub(Tool[QueryArgs]):
    name = "web_search"
    description = "Search the web."
    args_model = QueryArgs

    async def run(self, args: QueryArgs) -> dict[str, JsonValue]:
        return {"results": [{"title": "Hôtel A", "url": "https://hotel-a.test", "price": 120}]}


class NoArgs(BaseModel):
    pass


class BarrierTool(Tool[NoArgs]):
    """Only finishes once `parties` calls are running at the same time."""

    description = "Waits for its siblings."
    args_model = NoArgs
    timeout_seconds = 1.0

    def __init__(self, name: str, barrier: asyncio.Barrier) -> None:
        self.name = name  # type: ignore[misc]  # one class, several registered names
        self._barrier = barrier

    async def run(self, args: NoArgs) -> str:
        await self._barrier.wait()
        return "done"


def make_agent(script: list[ScriptedReply], limits: AgentLimits | None = None) -> Agent:
    provider = FakeProvider(script)
    registry = ToolRegistry([WeatherStub(), CurrencyStub(), SearchStub()])
    return Agent(provider, registry, limits=limits, today=lambda: TODAY)


def provider_of(agent: Agent) -> FakeProvider:
    llm = agent._llm
    assert isinstance(llm, FakeProvider)
    return llm


def event_types(events: list[object]) -> list[str]:
    return [getattr(e, "type", "?") for e in events]


# --- Happy path ---------------------------------------------------------------------------


async def test_multi_step_run_feeds_tool_results_back_to_the_llm() -> None:
    weather = ToolCall(id="c1", name="get_weather", arguments={"city": "Paris"})
    currency = ToolCall(id="c2", name="convert_currency", arguments={"amount": 100, "to": "USD"})
    search = ToolCall(id="c3", name="web_search", arguments={"query": "hôtels Paris"})
    agent = make_agent(
        [
            [weather, currency],
            [search],
            "Résumé : Hôtel A à 120 € (source : https://hotel-a.test).",
        ]
    )

    result = await agent.run_to_completion("Trouve-moi des hôtels à Paris pour vendredi")

    assert event_types(result.events) == [
        "thought", "tool_call", "tool_call", "tool_result", "tool_result",
        "thought", "tool_call", "tool_result",
        "final_answer",
    ]  # fmt: skip
    assert [e.step for e in result.events] == [1, 1, 1, 1, 1, 2, 2, 2, 3]
    assert result.final_answer == "Résumé : Hôtel A à 120 € (source : https://hotel-a.test)."
    assert result.error is None

    results = [e for e in result.events if isinstance(e, ToolResultEvent)]
    assert [(r.tool_call_id, r.ok) for r in results] == [("c1", True), ("c2", True), ("c3", True)]
    assert json.loads(results[0].content) == {"city": "Paris", "temp_c": 18}

    provider = provider_of(agent)
    assert len(provider.calls) == 3
    first = provider.calls[0]
    assert first.messages[0].role == "system"
    assert "mercredi 2026-10-14" in first.messages[0].content
    assert first.messages[1] == UserMessage(content="Trouve-moi des hôtels à Paris pour vendredi")
    assert {t.name for t in first.tools} == {"get_weather", "convert_currency", "web_search"}

    # Third call sees: system, user, assistant(2 calls), 2 tool results, assistant, 1 result.
    third = provider.calls[2].messages
    assert [m.role for m in third] == [
        "system", "user", "assistant", "tool", "tool", "assistant", "tool",
    ]  # fmt: skip
    assert third[2] == AssistantMessage(tool_calls=[weather, currency])
    tool_messages = [m for m in third if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_messages] == ["c1", "c2", "c3"]

    assert result.usage.total_tokens > 0
    assert result.usage == sum(
        (e.usage for e in result.events if isinstance(e, ThoughtEvent | FinalAnswerEvent)),
        start=Usage(),
    )


async def test_direct_text_answer_ends_in_one_step() -> None:
    agent = make_agent(["Bonjour ! Où voulez-vous partir ?"])

    result = await agent.run_to_completion("Salut")

    assert event_types(result.events) == ["final_answer"]
    assert result.final_answer == "Bonjour ! Où voulez-vous partir ?"


async def test_thought_records_the_llm_call() -> None:
    agent = make_agent([[ToolCall(name="get_weather", arguments={"city": "Paris"})], "Fini."])

    result = await agent.run_to_completion("Météo ?")

    thought = result.events[0]
    assert isinstance(thought, ThoughtEvent)
    assert thought.text is None
    assert thought.usage.input_tokens > 0
    assert thought.latency_ms >= 0


async def test_history_is_inserted_between_system_prompt_and_request() -> None:
    agent = make_agent(["Oui."])
    history = [UserMessage(content="Je vais à Rome."), AssistantMessage(content="Super !")]

    await agent.run_to_completion("Il fera beau ?", history)

    messages = provider_of(agent).calls[0].messages
    assert [m.role for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[1:3] == history


async def test_tool_calls_of_one_response_run_in_parallel() -> None:
    # Each tool waits for the other: run sequentially, the first would time out.
    barrier = asyncio.Barrier(2)
    registry = ToolRegistry([BarrierTool("a", barrier), BarrierTool("b", barrier)])
    provider = FakeProvider([[ToolCall(name="a"), ToolCall(name="b")], "Ok."])
    agent = Agent(provider, registry, today=lambda: TODAY)

    result = await agent.run_to_completion("Go")

    results = [e for e in result.events if isinstance(e, ToolResultEvent)]
    assert [(r.name, r.ok, r.content) for r in results] == [
        ("a", True, "done"),
        ("b", True, "done"),
    ]
    assert result.final_answer == "Ok."


# --- Tool errors ----------------------------------------------------------------------------


async def test_tool_error_is_sent_to_the_llm_which_recovers() -> None:
    bad = ToolCall(id="c1", name="get_weather", arguments={"city": "Atlantis"})
    unknown = ToolCall(id="c2", name="teleport", arguments={})
    good = ToolCall(id="c3", name="get_weather", arguments={"city": "Athènes"})
    agent = make_agent(
        [[bad, unknown], [good], "Atlantis est introuvable ; à Athènes il fera 18 °C."]
    )

    result = await agent.run_to_completion("Météo à Atlantis ?")

    results = [e for e in result.events if isinstance(e, ToolResultEvent)]
    assert [(r.tool_call_id, r.ok) for r in results] == [("c1", False), ("c2", False), ("c3", True)]
    assert json.loads(results[0].content) == {"error": "City 'Atlantis' not found."}
    assert "Unknown tool 'teleport'" in json.loads(results[1].content)["error"]

    # The errors reached the LLM as tool messages, and the run still ended normally.
    second_call = provider_of(agent).calls[1].messages
    errors = [m for m in second_call if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in errors] == ["c1", "c2"]
    assert "not found" in errors[0].content
    assert result.final_answer == "Atlantis est introuvable ; à Athènes il fera 18 °C."


async def test_llm_error_stops_the_run_with_an_error_event() -> None:
    agent = make_agent(
        [[ToolCall(name="get_weather", arguments={"city": "Paris"})], LLMError("HTTP 503")]
    )

    result = await agent.run_to_completion("Météo ?")

    error = result.error
    assert error is not None
    assert (error.step, error.code) == (2, "llm_error")
    assert "HTTP 503" in error.message
    assert result.final_answer is None


# --- Guardrails -----------------------------------------------------------------------------


async def test_max_steps_stops_the_run_without_running_the_last_tools() -> None:
    # Different arguments on every step, so this is not a loop: just a never-ending agent.
    script: list[ScriptedReply] = [
        [ToolCall(name="web_search", arguments={"query": f"hôtels page {i}"})] for i in range(10)
    ]
    agent = make_agent(script, AgentLimits(max_steps=3))

    result = await agent.run_to_completion("Cherche encore et encore")

    assert len(provider_of(agent).calls) == 3
    assert event_types(result.events) == [
        "thought", "tool_call", "tool_result",
        "thought", "tool_call", "tool_result",
        "thought", "error",
    ]  # fmt: skip
    error = result.error
    assert error is not None
    assert (error.step, error.code) == (3, "max_steps")
    assert "(3)" in error.message
    assert result.final_answer is None


async def test_text_answer_on_the_last_allowed_step_is_accepted() -> None:
    call = ToolCall(name="get_weather", arguments={"city": "Paris"})
    agent = make_agent([[call], "Réponse finale."], AgentLimits(max_steps=2))

    result = await agent.run_to_completion("Météo ?")

    assert result.final_answer == "Réponse finale."


async def test_token_budget_stops_the_run() -> None:
    # The system prompt alone is a few hundred words, i.e. "tokens" for the FakeProvider.
    script: list[ScriptedReply] = [
        [ToolCall(name="web_search", arguments={"query": "hôtels"})],
        "jamais atteint",
    ]
    agent = make_agent(script, AgentLimits(max_tokens=50))

    result = await agent.run_to_completion("Hôtels ?")

    assert event_types(result.events) == ["thought", "error"]
    error = result.error
    assert error is not None
    assert error.code == "token_budget"
    assert "/ 50" in error.message
    assert provider_of(agent).remaining == 1


async def test_same_call_three_times_in_a_row_is_a_loop() -> None:
    same = {"city": "Paris"}
    agent = make_agent(
        [
            [ToolCall(name="get_weather", arguments=same)],
            [ToolCall(name="get_weather", arguments=same)],
            [ToolCall(name="get_weather", arguments=same)],
            "jamais atteint",
        ]
    )

    result = await agent.run_to_completion("Météo ?")

    error = result.error
    assert error is not None
    assert (error.step, error.code) == (3, "loop_detected")
    assert "get_weather" in error.message
    # The first two calls ran, the third did not.
    assert len([e for e in result.events if isinstance(e, ToolCallEvent)]) == 2


async def test_argument_order_does_not_hide_a_loop() -> None:
    a = {"amount": 10, "to": "USD"}
    b = {"to": "USD", "amount": 10}
    agent = make_agent([[ToolCall(name="convert_currency", arguments=args)] for args in (a, b, a)])

    result = await agent.run_to_completion("Convertis")

    assert result.error is not None
    assert result.error.code == "loop_detected"


async def test_interrupted_repetition_is_not_a_loop() -> None:
    paris = ToolCall(name="get_weather", arguments={"city": "Paris"})
    rome = ToolCall(name="get_weather", arguments={"city": "Rome"})
    agent = make_agent([[paris], [paris], [rome], [paris], [paris], "Comparaison faite."])

    result = await agent.run_to_completion("Compare Paris et Rome")

    assert result.final_answer == "Comparaison faite."


async def test_repetition_inside_one_response_counts() -> None:
    paris = {"city": "Paris"}
    agent = make_agent(
        [[ToolCall(name="get_weather", arguments=paris) for _ in range(3)], "jamais atteint"]
    )

    result = await agent.run_to_completion("Météo ?")

    assert event_types(result.events) == ["thought", "error"]
    assert result.error is not None
    assert result.error.code == "loop_detected"


# --- Events -----------------------------------------------------------------------------


async def test_run_streams_events_and_ends_with_a_terminal_event() -> None:
    agent = make_agent([[ToolCall(name="get_weather", arguments={"city": "Nice"})], "Ok."])

    seen = [event async for event in agent.run("Météo à Nice ?")]

    assert isinstance(seen[-1], FinalAnswerEvent)
    assert not any(isinstance(e, ErrorEvent) for e in seen)


async def test_events_round_trip_through_json() -> None:
    agent = make_agent(
        [[ToolCall(name="get_weather", arguments={"city": "Atlantis"})], LLMError("boom")]
    )
    result = await agent.run_to_completion("Météo ?")

    payload = AgentEventAdapter.dump_json(result.events)
    restored = AgentEventAdapter.validate_json(payload)

    assert restored == result.events
    assert [e["type"] for e in json.loads(payload)] == [
        "thought", "tool_call", "tool_result", "error",
    ]  # fmt: skip


def test_limits_come_from_settings() -> None:
    from app.config import Settings

    limits = AgentLimits.from_settings(Settings(agent_max_steps=4, agent_max_tokens=1234))

    assert (limits.max_steps, limits.max_tokens, limits.max_repeated_calls) == (4, 1234, 3)

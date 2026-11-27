import datetime as dt

from app.agent import build_system_prompt


def test_prompt_states_today_with_its_french_weekday() -> None:
    prompt = build_system_prompt(dt.date(2026, 10, 16))

    assert "Today is vendredi 2026-10-16" in prompt


def test_prompt_contains_the_core_rules() -> None:
    prompt = build_system_prompt(dt.date(2026, 10, 16))

    assert "Plan before acting" in prompt
    assert "Never invent a price" in prompt
    assert "Cite your sources" in prompt
    assert "Always answer in French" in prompt
    assert "call generate_report once" in prompt


def test_planning_step_can_be_switched_off() -> None:
    prompt = build_system_prompt(dt.date(2026, 10, 16), planning=False)

    assert "Plan before acting" not in prompt
    assert "1. Call tools to get facts." in prompt
    assert "4. If the request is ambiguous" in prompt

"""Tests for the planner prompt's plan-or-not decision.

The planner must size its plan to the request: a lookup gets an answer, a
multi-step job gets a TODO. What it must not do is create a TODO for
everything, which is what the prompt used to demand.
"""

from kader.prompts import KaderPlannerPrompt


def _render(kader_md_exists: bool = False, **kwargs) -> str:
    kwargs.setdefault("tools", [])
    kwargs.setdefault("subagents", [])
    kwargs.setdefault("default_executor", True)
    return KaderPlannerPrompt(
        kader_md_exists=kader_md_exists, **kwargs
    ).resolve_prompt()


# ── No unconditional plan ─────────────────────────────────────────────


def test_todo_is_no_longer_mandatory() -> None:
    rendered = _render()

    assert "Always create a TODO" not in rendered
    assert "CRITICAL: Always" not in rendered


def test_prompt_asks_for_a_decision_instead() -> None:
    rendered = _render()

    assert "decide whether it needs a plan" in rendered
    assert "Deciding whether to plan" in rendered


# ── The criteria themselves ───────────────────────────────────────────


def test_complex_requests_get_a_todo() -> None:
    rendered = _render()

    assert "three or more steps with ordering dependencies" in rendered
    assert "More than one file, module or system is involved" in rendered
    assert "destructive or hard to reverse" in rendered
    assert "must be verified before it counts as done" in rendered
    assert "delegated to one or more sub-agents" in rendered


def test_simple_requests_skip_the_todo() -> None:
    rendered = _render()

    assert "Skip the TODO when the request is" in rendered
    assert "A direct answer, a lookup" in rendered
    assert "A trivial change with no side effects" in rendered
    assert "Do not create an empty or ceremonial TODO" in rendered


def test_tie_breaker_is_complexity_based() -> None:
    rendered = _render()

    assert "no ordering dependencies and nothing to verify" in rendered


# ── Discipline is now conditional ─────────────────────────────────────


def test_todo_discipline_still_applies_while_a_todo_exists() -> None:
    rendered = _render()

    assert "CRITICAL: While a TODO exists, follow it strictly" in rendered
    assert "mark it 'completed' immediately when it is done" in rendered
    assert "never move on to the next item without updating" in rendered


def test_without_a_todo_the_turn_must_finish_now() -> None:
    rendered = _render()

    assert "Without a TODO you must finish the request in this turn" in rendered


def test_primary_instruction_falls_back_to_the_task() -> None:
    rendered = _render()

    assert "Without a TODO, use the task itself as the primary instruction" in rendered


def test_no_stale_todo_hint_in_the_prompt() -> None:
    # Unfinished items are handed over by the harness, not by the prompt.
    assert "PENDING TODO" not in _render()


# ── KADER.md numbering ────────────────────────────────────────────────


def test_kader_md_rule_keeps_its_place() -> None:
    rendered = _render(kader_md_exists=True)

    assert "5. CRITICAL: Before beginning any implementation work" in rendered
    assert "6. If you have enough information" in rendered
    assert "5. If you have enough information" not in rendered


def test_numbering_without_kader_md() -> None:
    rendered = _render(kader_md_exists=False)

    assert "KADER.md" not in rendered
    assert "5. If you have enough information" in rendered
    assert "6. If you have enough information" not in rendered


# ── The examples ──────────────────────────────────────────────────────


def test_example_covers_both_paths() -> None:
    rendered = _render()

    assert "Create the TODO list first" in rendered
    assert "No plan: read the code, answer in a sentence or two" in rendered

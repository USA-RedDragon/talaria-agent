"""Welding consecutive user rows never turns machine text into the person's words.

``_merge_consecutive_users`` joins a user;user run into one row (the model API wants roles to alternate).
The merged row used to keep only the FIRST row's authorship, so a typed message welded to a goal
continuation (a stopped turn leaves the person's message unanswered, then Hermes continues the goal) stayed
``{"by": "user"}`` with the goal prompt inside its content, and a client showed the whole row as the person's
bubble after a reload (2026-12-12). The merged row must say what each part was.
"""
import pytest

from session_rules import authorship as A
from session_rules.turns import _merge_consecutive_users

GOAL = "[Continuing toward your standing goal]\nGoal: make it fast\n\nContinue working toward this goal."
_TAIL = {"role": "assistant", "content": "ok"}


def _row(content, who):
    return {"role": "user", "content": content, "display_metadata": {"authorship": who}}


def _merge(first, second):
    merged, repairs = _merge_consecutive_users([first, second, dict(_TAIL)])
    assert repairs == 1
    return merged[0]


def test_typed_then_goal_keeps_only_the_typed_words_as_the_persons():
    row = _merge(_row("fix the build", A.typed()), _row(GOAL, A.injected(A.GOAL)))
    assert row["content"] == "fix the build\n\n" + GOAL
    assert A.authorship_of(row) == {"by": "user", "typed_text": "fix the build"}


def test_goal_then_typed_keeps_only_the_typed_words_as_the_persons():
    row = _merge(_row(GOAL, A.injected(A.GOAL)), _row("also the linter", A.typed()))
    assert A.authorship_of(row) == {"by": "user", "typed_text": "also the linter"}


def test_two_typed_rows_stay_the_persons():
    row = _merge(_row("one", A.typed()), _row("two", A.typed()))
    assert A.authorship_of(row) == {"by": "user", "typed_text": "one\n\ntwo"}


def test_typed_text_the_row_already_names_is_the_persons_part_not_the_notes():
    row = _merge(_row("ship it\n\n[Runtime note: cwd /repo]", A.typed("ship it")), _row(GOAL, A.injected(A.GOAL)))
    assert A.authorship_of(row) == {"by": "user", "typed_text": "ship it"}


@pytest.mark.parametrize("a,b,kind", [
    (A.GOAL, A.GOAL, A.GOAL),
    (A.GOAL, A.CRON, A.NOTE),
    (A.SUBAGENT_RESULT, A.PROCESS_NOTICE, A.NOTE),
])
def test_machine_rows_merge_to_a_machine_row(a, b, kind):
    row = _merge(_row("x", A.injected(a)), _row("y", A.injected(b)))
    assert A.authorship_of(row) == {"by": "hermes", "kind": kind}


def test_rows_without_authorship_merge_as_before():
    merged, repairs = _merge_consecutive_users([{"role": "user", "content": "a"}, {"role": "user", "content": "b"}, dict(_TAIL)])
    assert repairs == 1 and A.authorship_of(merged[0]) is None


@pytest.mark.parametrize("kind", sorted(A.KINDS))
def test_no_machine_kind_becomes_the_persons_by_a_merge(kind):
    """Every kind Hermes writes user rows as, welded before or after a typed row or another machine row."""
    machine = A.injected(kind)
    for first, second in ((_row("typed words", A.typed()), _row("machine text", machine)),
                          (_row("machine text", machine), _row("typed words", A.typed()))):
        found = A.authorship_of(_merge(first, second))
        assert found == {"by": "user", "typed_text": "typed words"}
    both = A.authorship_of(_merge(_row("a", machine), _row("b", machine)))
    assert both["by"] == "hermes" and both["kind"] == machine["kind"]

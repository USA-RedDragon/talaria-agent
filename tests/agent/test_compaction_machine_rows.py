"""A compaction never presents a row Hermes wrote as something the user typed.

Sanitized from a real chat: after a compaction the model "lost" the task and answered requests nobody sent. The
summary's ``All User Messages`` list quoted rows stored as ``role:user`` that Hermes wrote (the leftovers gate
notice, ``The user sent N messages ...``, goal continuations, cron results), because the readers classified a
row by guessing from its text prefix and ignored the row's recorded ``display_metadata.authorship``.
The summarizer is mocked at its model boundary.
"""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from agent import authorship as A
from agent.compaction_structured import user_messages_section
from agent.context_compressor import ContextCompressor
from agent.conversation_compression_scaffolding import (
    is_user_role_scaffolding, typed_user_words, user_authored_text,
)
from tests.agent.test_seamless_compaction import (
    COMPRESSION, SID, SUMMARY, _agent, _archive, _long_task, db, summarizer, window,  # noqa: F401
)
from tests.fixtures.legacy_seed import append_message
from tests.fixtures.storage_read import conversation

TYPED = "Please make the loader faster."
TYPED_ASK = "continue (3)"

# Text no prefix list knows: only the row's authorship says Hermes wrote it.
MACHINE_ROWS = {
    A.PROCESS_NOTICE: "Background job 7 finished with exit code 0.",
    A.BATCH_HEADER: "Messages that arrived while you were working:",
    A.SUBAGENT_RESULT: "The helper finished: 3 files changed.",
    A.SUBAGENT_TASK: "Look into why the loader is slow and report back.",
    A.AGENT_MESSAGE: "Katelyn says the roll is done.",
    A.CRON: "Nightly digest: 4 items need review.",
    A.NOTE: "Heads up, the workspace was moved.",
    A.SKILL: "Skill instructions for releasing the exporter.",
    A.NUDGE: "Please keep going and finish the task.",
    A.COMPACTION: "Earlier work was summarized above.",
    A.MODEL_SWITCH: "You are now running on a different model.",
    A.PERSONALITY_SWITCH: "Your personality is now terse.",
    A.AUTO_CONTINUE: "Carry on with what you were doing.",
    A.FAILED_TURN: "The last turn failed; try again.",
    A.HEARTBEAT: "Still alive check.",
    A.GOAL: "Continuing toward your standing goal: make the loader faster.",
    A.KANBAN: "Card 12 moved to review.",
    A.WAKE: "Time to wake up and check the queue.",
    A.LEFTOVERS_REVIEW: "Please tidy the files you created.",
    A.LEFTOVERS_GATE: "Files this agent created that still exist: a.py, b.py. Decide each.",
    A.PLUGIN: "A plugin wants you to check the inbox.",
    A.HIDDEN: "Hidden bookkeeping text.",
    A.UNATTRIBUTED: "The user sent 2 messages since your last step: do this.",
}


def _row(text, authorship):
    return A.user_row(text, authorship)


@pytest.mark.parametrize("kind", sorted(MACHINE_ROWS))
def test_a_row_hermes_wrote_is_never_the_users_words(kind):
    row = _row(MACHINE_ROWS[kind], A.injected(kind))
    assert user_authored_text(row) is None
    assert typed_user_words(row) is None
    assert is_user_role_scaffolding(row)


def test_a_typed_row_stays_the_users_words():
    row = _row(TYPED, A.typed())
    assert user_authored_text(row) == TYPED
    assert not is_user_role_scaffolding(row)


@pytest.mark.parametrize("kind", sorted(MACHINE_ROWS))
def test_the_user_message_list_leaves_out_machine_rows(kind):
    turns = [_row(TYPED, A.typed()), {"role": "assistant", "content": "Working."},
             _row(MACHINE_ROWS[kind], A.injected(kind))]
    section = user_messages_section("", turns)
    assert TYPED in section
    assert MACHINE_ROWS[kind] not in section


def test_the_summarizer_labels_machine_rows_as_not_the_user():
    comp = ContextCompressor.__new__(ContextCompressor)
    for kind, text in MACHINE_ROWS.items():
        label = comp._summary_record_label(_row(text, A.injected(kind)))
        assert label == "USER ROLE, NOT WRITTEN BY THE USER", kind
    assert comp._summary_record_label(_row(TYPED, A.typed())) == "USER"


def _seed_with_machine_rows(db):
    typed = A.typed()
    for m in _long_task():
        append_message(db, SID, m["role"], m.get("content"), tool_calls=m.get("tool_calls"),
                       tool_call_id=m.get("tool_call_id"),
                       display_metadata={"authorship": typed} if m["role"] == "user" else None)
    for kind in (A.LEFTOVERS_GATE, A.UNATTRIBUTED, A.GOAL, A.CRON):
        append_message(db, SID, "assistant", "Noted.")
        append_message(db, SID, "user", MACHINE_ROWS[kind], authorship=A.injected(kind))


def test_a_real_compaction_summary_lists_no_machine_row_as_a_user_message(db, summarizer, window):
    _seed_with_machine_rows(db)
    agent = _agent(db, config={"compression": {**COMPRESSION, "protect_last_n": 2, "summary_style": "compact"}})
    agent._compress_context(conversation(db, SID), None, approx_tokens=150_000, task_id="t")
    summaries = [m["content"] for m in conversation(db, SID)
                 if m["role"] in ("user", "assistant") and isinstance(m.get("content"), str)
                 and "All User Messages" in m["content"] or "User Messages" in m["content"]]
    assert summaries, "the compaction wrote no user-message list"
    user_list = [ln for ln in summaries[-1].split("User Messages", 1)[1].splitlines() if ln.startswith("- ")]
    assert any(TYPED_ASK in ln for ln in user_list)
    for kind in (A.LEFTOVERS_GATE, A.UNATTRIBUTED, A.GOAL, A.CRON):
        assert not any(MACHINE_ROWS[kind] in ln for ln in user_list), kind

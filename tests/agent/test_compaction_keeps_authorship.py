"""A compaction carries each user row's authorship into its protected tail.

Sanitized from a real chat ('relift'): after a compaction the hub showed Hermes' goal-continuation prompt and the
leftovers end-of-task notice as the user's own blue bubbles, because the carried copies of those rows had lost
``display_kind`` and ``display_metadata.authorship`` (the originals had them). The summarizer is mocked at its
model boundary; the rows are stored and replayed through the real store, as the gateway does.
"""

from __future__ import annotations

import pytest

from agent import authorship as A
from gateway.run import _build_gateway_agent_history
from tests.agent.test_seamless_compaction import (  # noqa: F401  (fixtures)
    COMPRESSION, SID, _agent, _archive, db, summarizer, window,
)
from persistence.conversation.messages import ConversationRequest
from tests.fixtures.legacy_seed import append_message
from tests.fixtures.storage_read import conversation

GOAL_TEXT = ("[Continuing toward your standing goal]\nGoal: make the loader faster\nContinue working toward this "
             "goal. Take the next concrete step.")
GATE_TEXT = ("Files this agent created that still exist\n\nBefore you report done, decide each item below:\n"
             "- delete it: leftovers(action=\"delete\", paths=[...])")
ASK = "What is left?"


def _seed(db):
    """A long task whose last turns are a goal continuation, a leftovers gate notice and the typed ask."""
    def user(text, authorship, kind=None):
        append_message(db, SID, "user", text, authorship=authorship, display_kind=kind)

    user("Make the loader faster.", A.typed())
    for i in range(20):
        append_message(db, SID, "assistant", "", tool_calls=[
            {"id": f"r{i}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}])
        append_message(db, SID, "tool", "x = 1\n" * 400, tool_call_id=f"r{i}")
        append_message(db, SID, "assistant", f"Read part {i}.")
        user(f"continue ({i})", A.typed())
    append_message(db, SID, "assistant", "Done with the parts.")
    user(GOAL_TEXT, A.injected(A.GOAL), kind="internal_notification")
    append_message(db, SID, "assistant", "Working on it.")
    user(GATE_TEXT, A.injected(A.LEFTOVERS_GATE))
    append_message(db, SID, "assistant", "Deciding the files.")
    user(ASK, A.typed())


def _authorship_by_start(db):
    """First 30 characters of each active user row's content -> its stored authorship."""
    out = {}
    for row in conversation(db, SID, ConversationRequest(repair_alternation=True)):
        if row["role"] == "user" and isinstance(row["content"], str):
            out[row["content"][:30]] = (row.get("display_metadata") or {}).get("authorship")
    return out


def test_compaction_carries_goal_and_gate_rows_authorship_into_the_tail(db, summarizer, window):
    _seed(db)
    before = _authorship_by_start(db)
    assert before[GOAL_TEXT[:30]] == {"by": "hermes", "kind": "goal"}
    agent = _agent(db, config={"compression": {**COMPRESSION, "protect_last_n": 8}})
    stored = [m.as_openai_message() for m in db.messages.read_conversation(
        SID, ConversationRequest(repair_alternation=True))]
    history, _observed = _build_gateway_agent_history(stored)  # what the gateway hands the agent
    agent._compress_context(history, None, approx_tokens=150_000, task_id="t")
    after = _authorship_by_start(db)
    assert after[GOAL_TEXT[:30]] == {"by": "hermes", "kind": "goal"}
    assert after[GATE_TEXT[:30]] == {"by": "hermes", "kind": "leftovers_gate"}
    assert after[ASK[:30]]["by"] == "user"
    kinds = {row["content"][:30]: row.get("display_kind") for row in conversation(
        db, SID, ConversationRequest(repair_alternation=True)) if row["role"] == "user"
        and isinstance(row["content"], str)}
    assert kinds[GOAL_TEXT[:30]] == "internal_notification"


def _reinsert(db, copy):
    """Insert *copy* as a fresh row the way a compaction does (the store's own row writer)."""
    from persistence.sqlite.conversation._store.messages import _insert_message_rows

    holder = db._bound_store().holder()
    holder._execute_write(lambda conn: _insert_message_rows(holder, conn, SID, [copy]))
    return copy


def _stored_copy(db, text, authorship, kind=None):
    append_message(db, SID, "user", text, authorship=authorship, display_kind=kind)
    (row,) = [m for m in conversation(db, SID) if m["role"] == "user"]
    return {"role": "user", "content": row["content"], "message_uid": row["message_uid"]}


def test_a_copy_without_metadata_takes_the_stored_originals_authorship_and_kind(db):
    copy = _stored_copy(db, GOAL_TEXT, A.injected(A.GOAL), kind="internal_notification")
    _reinsert(db, copy)
    rows = [m for m in conversation(db, SID) if m["role"] == "user" and m.get("message_uid") == copy["message_uid"]]
    assert rows and all(r["display_metadata"]["authorship"] == {"by": "hermes", "kind": "goal"} for r in rows)
    assert all(r.get("display_kind") == "internal_notification" for r in rows)


def test_a_typed_copy_whose_content_grew_keeps_the_typed_words(db):
    copy = _stored_copy(db, "ship it", A.typed())
    copy["content"] = "[summary Hermes wrote]\n\nship it"
    _reinsert(db, copy)
    meta = [m for m in conversation(db, SID) if m["role"] == "user"][-1]["display_metadata"]
    assert meta["authorship"] == {"by": "user", "typed_text": "ship it"}


def test_a_row_the_copy_has_no_original_for_stays_as_before(db):
    _reinsert(db, {"role": "user", "content": "written before authorship", "message_uid": "0" * 32})
    meta = [m for m in conversation(db, SID) if m["role"] == "user"][-1].get("display_metadata") or {}
    assert meta.get("authorship", {}).get("kind") in (None, "unattributed")

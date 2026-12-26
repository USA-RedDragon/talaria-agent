"""Reading an unchanged conversation again costs a revision probe, not a fetch and decode of every row.

Production t184 spent 4.7 s of 20 minutes in session reads, most of it ``get_messages_as_conversation``
fetching and decoding the same unchanged transcripts for transcript loads and continued subagents while
~55 subagents streamed. The repository keeps each projection per conversation revision.
"""

import json
import sqlite3
import time

import pytest

from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptView
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation import messages as repo
from persistence.sqlite.conversation._store.sessions import create_session

SESSIONS = 1800
ACTIVE = 60
ROUNDS = 10


class _Store:
    def __init__(self, holder):
        self._holder = holder

    def holder(self):
        return self._holder


def _round(i, r):
    call = {"id": f"c{i}-{r}", "type": "function", "function": {"name": "terminal", "arguments": json.dumps({"r": r})}}
    return [NewMessage(role="user", content=f"go {i} {r}", display_metadata={"authorship": {"by": "user"}}),
            NewMessage(role="assistant", content="t " * 300, tool_calls=(call,)),
            NewMessage(role="tool", content=f"out {i} {r} " + "o " * 3000, tool_call_id=call["id"],
                       tool_name="terminal")]


@pytest.fixture()
def fleet(tmp_path):
    handle = StoreHolder(tmp_path / "state.db")
    for n in range(SESSIONS):
        create_session(handle, f"s{n:04d}", "test")
    messages = repo.SQLiteMessageRepository(_Store(handle))
    for i in range(ACTIVE):
        for r in range(ROUNDS):
            messages.append_batch(f"s{i:04d}", _round(i, r))
    yield handle, messages
    handle.close()


def _uncached(holder, session_id, request):
    return repo._conversation(repo.get_messages_as_conversation(holder, session_id,
        include_ancestors=request.include_lineage, include_inactive=request.view is TranscriptView.ALL,
        repair_alternation=request.repair_alternation, include_row_ids=request.include_row_ids,
        include_compacted=request.view is TranscriptView.DISPLAY, keep_turn_tail=request.keep_turn_tail))


REQUESTS = [ConversationRequest(), ConversationRequest(include_row_ids=True),
            ConversationRequest(view=TranscriptView.DISPLAY, include_row_ids=True),
            ConversationRequest(view=TranscriptView.ALL), ConversationRequest(include_lineage=True,
                                                                              repair_alternation=True)]


def test_repeated_reads_of_unchanged_conversations_skip_the_fetch(fleet):
    holder, messages = fleet
    for i in range(ACTIVE):
        messages.read_conversation(f"s{i:04d}", ConversationRequest(include_row_ids=True))
    cpu = time.process_time()
    for _ in range(5):
        for i in range(ACTIVE):
            messages.read_conversation(f"s{i:04d}", ConversationRequest(include_row_ids=True))
    warm = (time.process_time() - cpu) / (5 * ACTIVE)
    cpu = time.process_time()
    for i in range(ACTIVE):
        _uncached(holder, f"s{i:04d}", ConversationRequest(include_row_ids=True))
    cold = (time.process_time() - cpu) / ACTIVE
    print(f"conversation read: warm {warm * 1e3:.3f} ms, full read {cold * 1e3:.3f} ms")
    assert warm * 3 < cold, (warm, cold)


def test_every_view_matches_a_fresh_read_through_writes(fleet):
    holder, messages = fleet
    sid = "s0003"
    for request in REQUESTS:
        assert messages.read_conversation(sid, request) == _uncached(holder, sid, request)
    messages.append_batch(sid, _round(3, 99))
    conn = sqlite3.connect(holder.db_path)
    try:
        newest = conn.execute("SELECT MAX(id) FROM messages WHERE session_id = ?", (sid,)).fetchone()[0]
        conn.execute("UPDATE messages SET display_metadata = ? WHERE id = ?", (json.dumps({"reactions": [1]}), newest))
        conn.commit()
        for request in REQUESTS:
            assert messages.read_conversation(sid, request) == _uncached(holder, sid, request)
        conn.execute("UPDATE messages SET content = 'edited' WHERE id = ?", (newest,))
        conn.commit()
        for request in REQUESTS:
            assert messages.read_conversation(sid, request) == _uncached(holder, sid, request)
        conn.execute("UPDATE messages SET active = 0 WHERE id = ?", (newest - 1,))
        conn.execute("UPDATE messages SET active = 1 WHERE id = ?", (newest - 1,))
        conn.execute("UPDATE messages SET observed = 1 WHERE id = ?", (newest - 2,))
        conn.commit()
    finally:
        conn.close()
    for request in REQUESTS:
        assert messages.read_conversation(sid, request) == _uncached(holder, sid, request)
    messages.rewind_user_turn(sid, -1)
    for request in REQUESTS:
        assert messages.read_conversation(sid, request) == _uncached(holder, sid, request)


def test_a_caller_editing_what_it_read_never_changes_the_next_read(fleet):
    _, messages = fleet
    first = messages.read_conversation("s0005")
    first[-2].tool_calls[0]["function"]["arguments"] = "{}"
    first[0].display_metadata["authorship"]["by"] = "someone else"
    again = messages.read_conversation("s0005")
    assert again[-2].tool_calls[0]["function"]["arguments"] == json.dumps({"r": ROUNDS - 1})
    assert again[0].display_metadata["authorship"]["by"] == "user"

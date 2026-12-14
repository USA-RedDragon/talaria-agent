"""``_turn_used_tools`` reads the real session store, not a stand-in.

2026-12-14, live on t95: every test patched ``_turn_used_tools`` out, and the function called
``db.get_messages`` on the store handle, which the handle does not forward. The call raised, the function
answered None for every turn, no turn ever counted as idle, and an idle goal was never escalated.
"""

from __future__ import annotations

from persistence_assembly import open_persistence, profile_scope

from hermes_cli import goals
from tests.fixtures.storage_seed import seed_messages, seed_session

SID = "sid-turn-tools"


def _handle(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    goals._DB_CACHE.clear()
    db = open_persistence(profile_scope(home=tmp_path), eager=True)
    goals._DB_CACHE[str(tmp_path)] = db
    seed_session(db, SID, "gui")
    return db


def test_a_turn_without_a_tool_call_is_idle_and_one_with_a_call_is_not(tmp_path, monkeypatch):
    db = _handle(tmp_path, monkeypatch)
    try:
        seed_messages(db, SID, {"role": "user", "content": "do it"}, {"role": "assistant", "content": "I will plan."})
        assert goals._turn_used_tools(SID) is False
        seed_messages(
            db, SID, {"role": "user", "content": "continue"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]},
            {"role": "tool", "content": "ok", "tool_call_id": "c1"},
            {"role": "assistant", "content": "done"})
        assert goals._turn_used_tools(SID) is True
        seed_messages(db, SID, {"role": "user", "content": "continue"}, {"role": "assistant", "content": "still planning"})
        assert goals._turn_used_tools(SID) is False
    finally:
        goals._DB_CACHE.clear()
        db.close()


def test_a_session_with_no_rows_cannot_be_told(tmp_path, monkeypatch):
    db = _handle(tmp_path, monkeypatch)
    try:
        assert goals._turn_used_tools(SID) is None
    finally:
        goals._DB_CACHE.clear()
        db.close()

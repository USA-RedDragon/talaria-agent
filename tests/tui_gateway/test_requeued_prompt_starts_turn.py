"""After a restart, a queued message the hub accepted is re-placed at the transcript end as an open user
turn (#125577). Nothing started it: it waited for the next user message or auto-continue. The mount hook
now starts that turn once, never reruns a message that already ran, and never starts one the user cancelled."""

from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.legacy_seed import append_message
from tests.fixtures.storage_read import transcript_rows
from tests.tui_gateway.test_queued_prompt_restart_retire import (
    _accept_busy_prompt_a_concludes, _busy, _desktop_session)
from tui_gateway import server

_TEXT = "queued prompt B START-MARKER"


def _stub_turn(monkeypatch):
    runs = []
    monkeypatch.setattr(server, "_start_agent_build", lambda sid, session: None)
    monkeypatch.setattr(server, "_wait_agent", lambda session, rid, timeout=30.0: None)
    monkeypatch.setattr(server, "_ensure_active_session_slot", lambda sid, session: None)
    monkeypatch.setattr(server, "_emit", lambda *a, **k: None)
    monkeypatch.setattr(server, "_start_session_work", lambda target, **kw: (target(), True)[1])
    monkeypatch.setattr(server, "_run_prompt_submit", lambda rid, sid, sess, text, **kw: runs.append(text))
    return runs


def _restart(tmp_path, key):
    fresh = open_persistence(profile_scope(home=tmp_path))
    fresh.sessions.reopen(key)  # the cold mount's re-place
    return fresh


def _mount(sid, key):
    session = server._sessions[sid]
    session["queued_prompt"] = None  # the restart discarded the in-memory queue
    session.pop("queued_prompts", None)
    session["running"] = False
    session.pop("_requeued_turn_scheduled", None)
    return server._maybe_schedule_auto_continue(sid, session, key)


def test_restart_with_a_queued_message_starts_exactly_one_turn(monkeypatch, tmp_path):
    db = open_persistence(profile_scope(home=tmp_path))
    sid, key = _desktop_session(monkeypatch, db)
    runs = _stub_turn(monkeypatch)
    try:
        _accept_busy_prompt_a_concludes(db, sid, key, _TEXT)
        fresh = _restart(tmp_path, key)
        fresh.close()
        _mount(sid, key)
        assert runs == [_TEXT]
        # A second mount (reconnect, sibling backend, another restart) finds nothing to start.
        _mount(sid, key)
        server._sessions[sid]["_requeued_turn_scheduled"] = False
        _mount(sid, key)
        assert runs == [_TEXT]
    finally:
        server._sessions.pop(sid, None)
        db.close()


def test_a_message_that_already_ran_is_not_rerun(monkeypatch, tmp_path):
    db = open_persistence(profile_scope(home=tmp_path))
    sid, key = _desktop_session(monkeypatch, db)
    runs = _stub_turn(monkeypatch)
    try:
        _accept_busy_prompt_a_concludes(db, sid, key, _TEXT)
        _restart(tmp_path, key).close()
        append_message(db, key, "assistant", "reply B")  # the re-placed message was read and answered
        _mount(sid, key)
        assert runs == []
    finally:
        server._sessions.pop(sid, None)
        db.close()


def test_a_message_the_user_cancelled_is_not_started(monkeypatch, tmp_path):
    db = open_persistence(profile_scope(home=tmp_path))
    sid, key = _desktop_session(monkeypatch, db)
    runs = _stub_turn(monkeypatch)
    try:
        server._ensure_session_db_row(server._sessions[sid])
        append_message(db, key, "user", "prompt A")
        session = server._sessions[sid]
        _busy(session)
        assert server._handle_busy_submit("r1", sid, session, _TEXT, "ws-1", queued=True,
                                          display_kind=None)["result"]["status"] == "queued"
        append_message(db, key, "assistant", "reply A")
        server._interrupt_session_turn(sid, session)  # Stop clears the queue
        _restart(tmp_path, key).close()
        _mount(sid, key)
        assert runs == []
        assert _TEXT not in [r["content"] for r in transcript_rows(db, key)]
    finally:
        server._sessions.pop(sid, None)
        db.close()


def test_a_running_turn_is_left_alone(monkeypatch, tmp_path):
    db = open_persistence(profile_scope(home=tmp_path))
    sid, key = _desktop_session(monkeypatch, db)
    runs = _stub_turn(monkeypatch)
    try:
        _accept_busy_prompt_a_concludes(db, sid, key, _TEXT)
        _restart(tmp_path, key).close()
        session = server._sessions[sid]
        session["queued_prompt"] = None
        session["running"] = True
        server._maybe_schedule_auto_continue(sid, session, key)
        assert runs == []  # the live turn wins; the message stays the open tail it reads
        assert db.sessions.has_requeued_prompt(key)
    finally:
        server._sessions.pop(sid, None)
        db.close()

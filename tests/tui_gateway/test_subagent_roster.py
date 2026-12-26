"""``subagent.roster``: the sessionless, profile-scoped feed the Desktop sidebar hydrates from."""

import json
import threading

import pytest


@pytest.fixture()
def roster(monkeypatch, tmp_path):
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session
    from tools import delegate_tool_registry as reg
    from tui_gateway import server

    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, "parent-a", "tui")
    monkeypatch.setattr(server, "_get_db", lambda: db)
    monkeypatch.setattr(reg, "_active_subagents", {})
    monkeypatch.setattr(reg, "_active_subagents_lock", threading.RLock())

    def call():
        resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "subagent.roster", "params": {}})
        return {e["session_id"]: e for e in resp["result"]["sessions"]}

    yield reg._active_subagents, call
    db.close()


def test_roster_reports_live_children_without_an_attached_session(roster):
    """A conversation nobody has open (no live session record, no transport) still reports its running
    top-level children, so its sidebar row can light up after a reload."""
    active, call = roster
    active["c1"] = {"subagent_id": "c1", "depth": 0, "owner_agent_session_id": "parent-a", "status": "running"}
    active["c2"] = {"subagent_id": "c2", "depth": 0, "owner_agent_session_id": "parent-a", "status": "running"}
    active["g1"] = {"subagent_id": "g1", "depth": 1, "owner_agent_session_id": "child-x", "status": "running"}

    assert call() == {"parent-a": {"session_id": "parent-a", "subagents": 2, "background": 0}}


def test_roster_omits_conversations_stored_in_another_profile(roster):
    """One process serves several profiles: a child whose conversation is not in the requested
    profile's state.db is never reported, so its session id does not leak across profiles."""
    active, call = roster
    active["c1"] = {"subagent_id": "c1", "depth": 0, "owner_agent_session_id": "other-profile-sid"}

    assert json.dumps(call()) == "{}"


def test_roster_resolves_a_background_process_route_key_to_its_stored_conversation(roster, monkeypatch):
    """On the gateway path a ``terminal(background=true)`` process carries the conversation's ROUTE
    (``agent:main:local:dm:...``) as its ``session_key``, not the stored id; the roster still reports it
    under the stored conversation that route belongs to, so a background-only row lights after a reload."""
    from tests.fixtures.storage_seed import seed_session
    from tools.process_registry import ProcessSession, process_registry
    from tui_gateway import server

    _, call = roster
    route = "agent:main:local:dm:desktop-chat-1"
    seed_session(server._get_db(), "local-abc123", "local", session_key=route)
    proc = ProcessSession(id="proc_route", command="sleep 90", session_key=route)
    monkeypatch.setattr(process_registry, "list_sessions", lambda **_: [{"session_id": proc.id}])
    monkeypatch.setattr(process_registry, "get", lambda pid: proc if pid == proc.id else None)

    assert call() == {"local-abc123": {"session_id": "local-abc123", "subagents": 0, "background": 1}}

def test_roster_with_sixty_children_reads_each_owner_once_without_prompts(roster, monkeypatch):
    """A sidebar poll while 60 children of a few conversations run, in a store of 1,800 sessions: one row read per
    owning conversation, never the prompt join or a usage drain."""
    from tests.fixtures.storage_seed import seed_session
    from tui_gateway import server
    import time

    active, call = roster
    db = server._get_db()
    for i in range(1800):
        seed_session(db, f"s-{i:04d}", "tui", system_prompt="You are a careful agent. " * 2000)
    for i in range(60):
        active[f"c{i}"] = {"subagent_id": f"c{i}", "depth": 0, "owner_agent_session_id": f"s-{i % 3:04d}"}
    active["gone"] = {"subagent_id": "gone", "depth": 0, "owner_agent_session_id": "deleted-sid"}
    holder = db._bound_store().holder()
    reads, flushes = [], []
    read_one, flush = holder._read_one, holder.flush_for_read
    monkeypatch.setattr(holder, "_read_one", lambda sql, params=(): reads.append(sql) or read_one(sql, params))
    monkeypatch.setattr(holder, "flush_for_read", lambda *a, **k: flushes.append(a) or flush(*a, **k))
    expected = {f"s-{i:04d}": {"session_id": f"s-{i:04d}", "subagents": 20, "background": 0} for i in range(3)}
    assert call() == expected
    session_reads = [sql for sql in reads if "FROM sessions" in sql]
    assert len(session_reads) == 4, len(session_reads)
    assert not any("system_prompts" in sql for sql in session_reads)
    assert not flushes
    cpu = time.process_time()
    for _ in range(60):
        assert call() == expected
    per_poll = (time.process_time() - cpu) / 60
    print(f"roster cpu/poll={per_poll * 1e3:.2f}ms cpu/min at 1 poll/s={per_poll * 60:.3f}s")
    assert per_poll <= 0.005, per_poll
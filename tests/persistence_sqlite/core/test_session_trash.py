"""Deleting a chat moves it to a trash: hidden everywhere, restorable until sessions.trash_days pass."""
import sys
import time

import pytest

import session_retention
from persistence.authority.runtime import parse_mutation
from persistence.conversation.sessions import SessionOrder, SessionQuery, SessionWindow, TrashedIds
from persistence.sqlite._state.trash import TRASH_PREFIX
from persistence.sqlite.conversation._store.retirement import RETIRED_PREFIX
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session

NEEDLE = "zebracrossing"
MEDIA = "/nonexistent-media-root"


@pytest.fixture
def store(tmp_path, trash_on, monkeypatch):
    from persistence_assembly import open_persistence, profile_scope
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with open_persistence(profile_scope(home=tmp_path)) as handle:
        yield handle


def _sql(store, query, params=()):
    with raw_holder(store)._read_ctx() as conn:
        return conn.execute(query, params).fetchone()[0]


def _write(store, query, params=()):
    raw_holder(store)._execute_write(lambda conn: conn.execute(query, params))


def _chat(store, sid, *, text=None, ended=False, **kw):
    seed_session(store, sid, "cli", **kw)
    seed_messages(store, sid, {"role": "user", "content": text or f"hello {sid}"})
    if ended:
        store.sessions.end(sid, "done")


def _family(store):
    """P with a delegate child C; the child also says the needle."""
    _chat(store, "P", text=f"parent says {NEEDLE}")
    seed_session(store, "C", "cli", parent_session_id="P", model_config={"_delegate_from": "P"})
    seed_messages(store, "C", {"role": "user", "content": f"child says {NEEDLE} too"})


def _listed(store, **query):
    query.setdefault("include_children", True)
    rows = store.sessions.list_sessions(SessionQuery(**query), SessionWindow(limit=200))
    return {row.session.session_id for row in rows}


def _hits(store):
    return {hit.session_id for hit in store.search.search_messages(NEEDLE)}


def _rows(store, sid):
    return _sql(store, "SELECT COUNT(*) FROM messages WHERE session_id = ?", (sid,))


def _delete(store, sid, **kw):
    return store.sessions.delete(sid, media_root=MEDIA, **kw)


def _trash(store):
    return store.sessions.list_trash()


def test_delete_then_restore_brings_back_children_and_search(store):
    _family(store)
    assert _hits(store) == {"P", "C"}

    removed = _delete(store, "P")
    assert isinstance(removed, TrashedIds) and sorted(removed) == ["C", "P"] and removed.purged == ()

    # Hidden everywhere, rows kept.
    assert "P" not in _listed(store) and "C" not in _listed(store)
    assert _hits(store) == set()
    assert store.sessions.get("P") is None and store.sessions.resolve_id("P") is None
    assert _rows(store, "P") == 1 and _rows(store, "C") == 1
    assert [(r.session_id, r.children, r.message_count) for r in _trash(store)] == [("P", 1, 2)]

    assert sorted(store.sessions.restore("P")) == ["C", "P"]

    assert "P" in _listed(store)
    assert _hits(store) == {"P", "C"}
    assert store.sessions.get("P").session_id == "P"
    assert _trash(store) == ()


def test_restore_by_child_id_or_prefix_restores_the_chat(store):
    _family(store)
    _delete(store, "P")
    assert store.sessions.resolve_trashed_id("P") == "P"
    assert store.sessions.resolve_trashed_id("nope") is None
    assert sorted(store.sessions.restore("P")) == ["C", "P"]
    assert store.sessions.restore("P") == ()


def test_trashed_chat_keeps_pin_and_system_prompt(store):
    seed_session(store, "pinned", "cli", system_prompt="sys prompt body")
    seed_messages(store, "pinned", {"role": "user", "content": "x"})
    store.sessions.set_pinned("pinned", True)
    _delete(store, "pinned")
    assert _sql(store, "SELECT COUNT(*) FROM system_prompts") >= 1
    assert _trash(store)[0].pinned is True
    store.sessions.restore("pinned")
    assert store.sessions.get("pinned").pinned
    assert "pinned" in _listed(store, include_pinned=True)


def test_trashing_does_not_notify_plugins_but_purge_does(store, monkeypatch):
    events = []
    monkeypatch.setattr(session_retention, "emit_session_deleted",
                        lambda _home, ids, **kw: events.append((sorted(ids), kw.get("reason"))))
    _family(store)

    def delete(**kw):
        removed = _delete(store, "P", **kw)
        session_retention.after_sessions_removed(store, store.scope.profile_dir, removed, reason="delete", primary="P")
        return removed
    assert delete()
    assert events == []
    assert delete(purge=True)
    assert events and events[0][0] == ["C", "P"]


def test_bulk_delete_goes_to_the_trash(store):
    for n in range(5):
        _chat(store, f"s{n}", ended=True)
    outcome = store.sessions.delete_many(["s0", "s1", "s2", "s3"], media_root=MEDIA)
    assert outcome.deleted == 4 and isinstance(outcome.removed_ids, TrashedIds)
    assert {r.session_id for r in _trash(store)} == {"s0", "s1", "s2", "s3"}
    assert _listed(store) == {"s4"}
    assert all(_rows(store, f"s{n}") == 1 for n in range(4))


def test_prune_and_clean_go_to_the_trash(store):
    _chat(store, "old", ended=True)
    seed_session(store, "blank", "cli", end_reason="done")
    assert list(store.sessions.delete_empty(media_root=MEDIA)) == ["blank"]
    assert [r.session_id for r in _trash(store)] == ["blank"]
    assert store.sessions.get("blank") is None
    assert store.maintenance.prune_sessions(older_than_days=0, media_root=MEDIA).count == 1
    assert {r.session_id for r in _trash(store)} == {"old", "blank"}
    assert _rows(store, "old") == 1
    # A second prune or clean never touches what is in the trash.
    assert store.maintenance.prune_sessions(older_than_days=0, media_root=MEDIA).count == 0
    assert store.sessions.delete_empty(media_root=MEDIA) == ()


def test_purge_after_trash_days(store):
    _family(store)
    _chat(store, "keep")
    _chat(store, "later")
    _delete(store, "P")
    _delete(store, "later")
    # P was trashed 8 days ago; "later" a minute ago.
    old = time.time() - 8 * 86400
    _write(store, "UPDATE state_meta SET value = json_set(value, '$.deleted_at', ?) WHERE key IN (?, ?)",
           (old, TRASH_PREFIX + "P", TRASH_PREFIX + "C"))
    assert sorted(store.sessions.purge_expired_trash(media_root=MEDIA)) == ["C", "P"]
    assert _sql(store, "SELECT COUNT(*) FROM sessions WHERE id IN ('P','C')") == 0
    assert _rows(store, "P") == 0 and _rows(store, "C") == 0
    assert _sql(store, "SELECT COUNT(*) FROM state_meta WHERE key LIKE ?", (TRASH_PREFIX + "%",)) == 1
    assert [r.session_id for r in _trash(store)] == ["later"]
    assert store.sessions.get("keep") is not None
    assert _hits(store) == set()


def test_a_delete_purges_what_expired(store):
    _chat(store, "a")
    _chat(store, "b")
    _delete(store, "a")
    old = time.time() - 9 * 86400
    _write(store, "UPDATE state_meta SET value = json_set(value, '$.deleted_at', ?) WHERE key = ?",
           (old, TRASH_PREFIX + "a"))
    removed = _delete(store, "b")
    assert list(removed) == ["b"] and list(removed.purged) == ["a"]
    assert [r.session_id for r in _trash(store)] == ["b"]
    assert _sql(store, "SELECT COUNT(*) FROM sessions WHERE id = 'a'") == 0


def test_purge_flag_deletes_now_even_when_trashed(store):
    _chat(store, "x")
    removed = _delete(store, "x", purge=True)
    assert removed == ("x",) and not isinstance(removed, TrashedIds)
    assert _trash(store) == ()
    assert _sql(store, "SELECT COUNT(*) FROM sessions WHERE id = 'x'") == 0
    _chat(store, "y")
    _delete(store, "y")
    assert _delete(store, "y", purge=True)
    assert _trash(store) == ()
    assert _sql(store, "SELECT COUNT(*) FROM state_meta WHERE key = ?", (TRASH_PREFIX + "y",)) == 0


def test_trash_days_zero_deletes_at_once(store, monkeypatch):
    monkeypatch.setenv("HERMES_SESSIONS_TRASH_DAYS", "0")
    _chat(store, "gone")
    assert not isinstance(_delete(store, "gone"), TrashedIds)
    assert _trash(store) == ()
    assert _sql(store, "SELECT COUNT(*) FROM sessions WHERE id = 'gone'") == 0


def test_hub_delete_hides_the_chat_from_the_gateway_list_and_restore_returns_it(store):
    """The gateway/hub delete (session.mutate delete) trashes; the picker list reads the same store."""
    _family(store)
    _chat(store, "other")
    epoch = store.runtime.begin_epoch(instance_id="owner")
    row = store.sessions.get("P")
    outcome = store.runtime.mutate(
        epoch, principal_id="p", session_id="P", request_id="r1", expected_revision=row.runtime_revision,
        expected_generation=row.runtime_generation, command=parse_mutation("delete", {}), media_root=MEDIA, owner=None)
    assert sorted(outcome.result["deleted_ids"]) == ["C", "P"]
    assert outcome.gone is None  # plugins hear of a trashed chat only when it is purged
    picker = dict(order=SessionOrder.LAST_ACTIVE, include_pinned=True, include_children=False)
    assert _listed(store, **picker) == {"other"}
    assert [r.session_id for r in _trash(store)] == ["P"]
    assert store.sessions.restore("P")
    assert _listed(store, **picker) == {"other", "P"}


def test_trashed_chat_fences_new_admissions_until_restored(store):
    _chat(store, "f")
    _delete(store, "f")
    assert _sql(store, "SELECT COUNT(*) FROM state_meta WHERE key = ?", (RETIRED_PREFIX + "f",)) == 1
    store.sessions.restore("f")
    assert _sql(store, "SELECT COUNT(*) FROM state_meta WHERE key = ?", (RETIRED_PREFIX + "f",)) == 0


def _run_cli(monkeypatch, *argv):
    import hermes_cli.main as main_mod
    monkeypatch.setattr(sys, "argv", ["hermes", "sessions", *argv])
    main_mod.main()


def test_cli_delete_trash_restore_and_purge(store, monkeypatch, capsys):
    _family(store)
    _run_cli(monkeypatch, "delete", "P", "--yes")
    out = capsys.readouterr().out
    assert "Moved session 'P' to the trash" in out and "hermes sessions restore P" in out

    _run_cli(monkeypatch, "trash")
    out = capsys.readouterr().out
    assert "P" in out and "+1 child" in out and "hermes sessions restore <id>" in out

    _run_cli(monkeypatch, "restore", "P")
    assert "Restored session 'P' and 1 child session" in capsys.readouterr().out
    assert store.sessions.get("P") is not None

    _run_cli(monkeypatch, "delete", "P", "--yes", "--purge")
    assert "Deleted session 'P'." in capsys.readouterr().out
    _run_cli(monkeypatch, "trash")
    assert "The trash is empty." in capsys.readouterr().out
    assert _sql(store, "SELECT COUNT(*) FROM sessions WHERE id = 'P'") == 0


def test_cli_prune_says_how_many_and_how_to_restore(store, monkeypatch, capsys):
    _chat(store, "old1", ended=True)
    _chat(store, "old2", ended=True)
    _run_cli(monkeypatch, "prune", "--older-than", "0", "--yes", "--force")
    out = capsys.readouterr().out
    assert "Pruned 2 session(s)." in out
    assert "hermes sessions trash" in out and "hermes sessions restore <id>" in out
    assert len(_trash(store)) == 2


def test_cli_restore_unknown_id_fails(store, monkeypatch, capsys):
    with pytest.raises(SystemExit):
        _run_cli(monkeypatch, "restore", "missing")
    assert "No trashed session matches 'missing'" in capsys.readouterr().out

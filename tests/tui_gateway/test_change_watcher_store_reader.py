"""The change watcher reads a watched profile's sessions through the store the process already holds open on it, not through a
new read-only handle per commit: a streaming turn commits about once a second, and opening a handle (connection,
pragmas, FTS probes, schema parse) per commit was most of what the watcher still cost after the projection revision."""

from __future__ import annotations

import os

import persistence_assembly
from persistence_assembly import open_persistence, profile_scope
from persistence.conversation.sessions import NewSession
from tui_gateway import server


def _bump(path):
    """Move the DB/WAL mtime past the racy window so the watcher reads again."""
    for name in ("state.db", "state.db-wal"):
        target = path / name
        if target.exists():
            stat = target.stat()
            os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000_000))


def test_sessions_watch_opens_no_reader_per_commit(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "_watcher_home", lambda: tmp_path)
    monkeypatch.setattr(server, "_served_profile_homes", [])
    store = open_persistence(profile_scope(home=tmp_path), eager=True)
    store.sessions.create(NewSession(session_id="s-1", source="cli"))
    opened = []
    real = persistence_assembly.open_persistence_reader

    def counting(target, **kwargs):
        opened.append(target)
        return real(target, **kwargs)

    monkeypatch.setattr(persistence_assembly, "open_persistence_reader", counting)
    try:
        signatures = []
        for n in range(5):
            store.sessions.set_title("s-1", f"title {n}")
            _bump(tmp_path)
            signatures.append(server._sessions_sig())
        assert len(set(signatures)) == 5
        assert opened == []
    finally:
        store.close()

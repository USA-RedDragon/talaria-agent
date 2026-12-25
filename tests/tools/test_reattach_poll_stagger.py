"""The process watchers a takeover reattaches poll first at staggered times, not all in the same tick."""
import threading
from types import SimpleNamespace

from tools import process_registry as pr


def _due(registry, sid):
    return next(m.due_at for g in registry._env_poll_groups.values() for k, m in g.members.items() if k == sid)


def test_reattached_watchers_first_poll_is_staggered(monkeypatch):
    registry = pr.ProcessRegistry()
    monkeypatch.setattr(threading.Thread, "start", lambda self: None)
    ids = [f"proc_{i:03d}" for i in range(53)]
    for sid in ids:
        session = pr.ProcessSession(id=sid, command="sleep 1", parent_session_id=f"chat-{sid}")
        session._reattached = True
        registry._join_env_group(session, SimpleNamespace(), ["log", "pid", "exit"])
    dues = [_due(registry, sid) for sid in ids]
    assert max(dues) - min(dues) >= pr.REATTACH_STAGGER_SPAN_SECONDS * 0.8
    assert len({round(d, 2) for d in dues}) >= 50

    plain = pr.ProcessSession(id="proc_new", command="sleep 1", parent_session_id="chat-new")
    registry._join_env_group(plain, SimpleNamespace(), ["log", "pid", "exit"])
    assert _due(registry, "proc_new") - min(dues) < pr.ENV_POLL_INTERVAL_SECONDS + 1.0

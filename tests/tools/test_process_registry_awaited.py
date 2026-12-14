"""A process the agent waits on is marked ``awaited``: a bounded job a /goal parks on (hermes_cli.goals)."""

import time
from types import SimpleNamespace
from typing import Any, cast


def _running(registry, sid, **kw):
    from tools.process_registry import ProcessSession

    session = ProcessSession(id=sid, command="sleep 9999", task_id="t", owner_task_id="owner",
                             session_key="k", started_at=time.time(), **kw)
    session.process = cast(Any, SimpleNamespace(poll=lambda: None, stdout=None, stderr=None, stdin=None))
    registry._running[sid] = session
    return session


def test_wait_marks_the_process_awaited_and_list_shows_it():
    from tools.process_registry import ProcessRegistry

    registry = ProcessRegistry()
    server = _running(registry, "proc_server")
    job = _running(registry, "proc_job")
    registry._wait_loop = lambda *a, **k: {"status": "timeout"}
    registry.wait("proc_job", timeout=1)
    listed = {e["session_id"]: e for e in registry.list_sessions(task_id="owner")}
    assert listed["proc_job"].get("awaited") is True and job.awaited
    assert "awaited" not in listed["proc_server"] and not server.awaited


def test_awaited_survives_the_checkpoint():
    from tools.process_registry import _CHECKPOINT_DEFAULTS, _CHECKPOINT_FIELDS

    assert "awaited" in _CHECKPOINT_FIELDS and _CHECKPOINT_DEFAULTS["awaited"] is False

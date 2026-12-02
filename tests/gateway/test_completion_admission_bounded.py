"""A process completion's duplicate check must not decode the chat's whole admission history on the gateway loop.

A busy chat (thousands of admissions, megabytes of payload JSON) paid a full ``admissions.list`` plus a JSON decode
of every row for each completion, synchronously on the event loop, which stalled every request the gateway serves.
"""
import ast
import inspect
import textwrap
import threading
from types import SimpleNamespace

import pytest

from gateway import session_automation


class _Admissions:
    def __init__(self):
        self.asked = []

    def list(self, **_kw):  # pragma: no cover - the failure this file guards against
        raise AssertionError("completion_admission walked the whole admission history")

    def automation_admission(self, *, session_id, identity):
        self.asked.append((session_id, identity, threading.current_thread() is threading.main_thread()))


def test_completion_admission_asks_for_the_identity_not_the_history(monkeypatch):
    admissions = _Admissions()
    monkeypatch.setattr("gateway.session_authorities.active_authority", lambda _runner: object())
    monkeypatch.setattr("gateway.session_detached.route_entry", lambda _authority, _key: {"owner": "chat-1"})
    monkeypatch.setattr(session_automation, "_route_owner", lambda _authority, _entry: "chat-1")
    monkeypatch.setattr(session_automation, "authority_persistence",
                        lambda _authority: SimpleNamespace(admissions=admissions))
    runner = SimpleNamespace(_completion_delivery_identity=lambda _evt: ("completion", "proc_1", 1.5))
    assert session_automation.completion_admission(runner, {"session_key": "k"}) is None
    assert admissions.asked == [("chat-1", '["completion","proc_1",1.5]', True)]


def _async_calls(name):
    """Names of the async functions in gateway/run_notifications.py that call ``name``."""
    from gateway import run_notifications
    tree = ast.parse(textwrap.dedent(inspect.getsource(run_notifications)))
    return sorted({node.name for node in ast.walk(tree) if isinstance(node, ast.AsyncFunctionDef)
                   for call in ast.walk(node) if isinstance(call, ast.Call)
                   and getattr(call.func, "id", getattr(call.func, "attr", None)) == name})


def test_async_callers_never_run_completion_admission_on_the_loop():
    assert not _async_calls("completion_admission"), "completion_admission called inline on the event loop"
    assert len(_async_calls("completion_admission_async")) >= 3, "the scan lost the callers"


@pytest.mark.asyncio
async def test_completion_admission_off_loop_helper_runs_in_a_worker(monkeypatch):
    seen = []

    def _admission(_runner, evt):
        seen.append(threading.current_thread() is threading.main_thread())
        return {"admission_id": "a"} if evt.get("hit") else None

    monkeypatch.setattr(session_automation, "completion_admission", _admission)
    assert await session_automation.completion_admission_async(object(), {"hit": True}) == {"admission_id": "a"}
    assert await session_automation.completion_admission_async(object(), {}) is None
    assert seen == [False, False]

"""delegation.restart_handoff: background subagents survive a graceful gateway restart.

The old gateway stops each child at a clean point and leaves the unit ``handed_off`` in the ledger (children that
finished keep their entries); the next gateway adopts it and resumes the rest from their stored transcripts under
the same delegation id. Two registry lifetimes are simulated with ``_reset_for_tests`` over one real ``state.db``;
the child runner and child agents are fakes.
"""

import json
import queue
import sqlite3
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from hermes_constants import get_hermes_home
from tests.waiting import wait_until
from tools import async_delegation as ad
from tools import delegate_tool_handoff as handoff
from tools.process_registry import process_registry

PARENT = "parent-sid"
ROUTE_KEY = "agent:main:telegram:dm:alice"


@pytest.fixture(autouse=True)
def _clean_state():
    ad._reset_for_tests()
    _drain(process_registry.completion_queue)
    yield
    ad._reset_for_tests()
    _drain(process_registry.completion_queue)


def _drain(q) -> list:
    items = []
    while True:
        try:
            items.append(q.get_nowait())
        except queue.Empty:
            return items


def _completions(delegation_id: str) -> list:
    return [e for e in _drain(process_registry.completion_queue)
            if isinstance(e, dict) and e.get("type") == "async_delegation" and e.get("delegation_id") == delegation_id]


def _row(delegation_id: str) -> dict:
    conn = sqlite3.connect(get_hermes_home() / "state.db")
    try:
        conn.row_factory = sqlite3.Row
        return dict(conn.execute("SELECT * FROM async_delegations WHERE delegation_id=?", (delegation_id,)).fetchone())
    finally:
        conn.close()


def _set_row(delegation_id: str, **cols) -> None:
    conn = sqlite3.connect(get_hermes_home() / "state.db")
    try:
        conn.execute(f"UPDATE async_delegations SET {', '.join(f'{k}=?' for k in cols)} WHERE delegation_id=?",
                     (*cols.values(), delegation_id))
        conn.commit()
    finally:
        conn.close()


def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def _entry(i: int, status: str, summary=None) -> dict:
    return {"task_index": i, "status": status, "summary": summary, "api_calls": 1, "duration_seconds": 1}


def _spec(n: int) -> dict:
    return {"version": 1, "parent": {"session_id": PARENT}, "task_count": n, "live_deleg_id": "deleg_call",
            "children": {str(i): {"goal": f"task {i}", "subagent_id": f"sa-{i}-0000", "session_id": f"child-{i}",
                                  "route": {"backend": "default", "route": {}}} for i in range(n)}}


def _dispatch(runner, handoff_fn, n=3, delegation_id="deleg_call"):
    handle = ad.dispatch_async_delegation_batch(
        goals=[f"task {i}" for i in range(n)], context=None, toolsets=None, role="leaf", model="m",
        session_key=ROUTE_KEY, parent_session_id=PARENT, runner=runner, delegation_id=delegation_id,
        handoff=_spec(n), handoff_fn=handoff_fn)
    assert handle["status"] == "dispatched"
    return handle["delegation_id"]


def _old_gateway_unit(*, finish_on_stop=False):
    """A unit whose child 0 finished before the restart and whose children 1 and 2 run until stopped."""
    started, stop = threading.Event(), threading.Event()
    calls = []

    def runner():
        ad.record_unit_child("deleg_call", _entry(0, "completed", "early result"))
        started.set()
        stop.wait(10)
        late = "completed" if finish_on_stop else "interrupted"
        return {"results": [_entry(0, "completed", "early result"), _entry(1, late), _entry(2, late)]}

    def handoff_fn(deadline, state):
        calls.append(deadline)
        state["1"] = {"cwd": "/work/one", "session_id": "child-1b"}
        stop.set()

    delegation_id = _dispatch(runner, handoff_fn)
    assert started.wait(5)
    return delegation_id, calls


def _resume_with(results_for):
    seen = {}

    def make_runner(unit):
        seen.update(unit)
        return (lambda: {"results": [unit["kept"].get(i) or results_for(i) for i in range(3)]}), None, None, None
    return make_runner, seen


def test_off_by_default(monkeypatch):
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    assert DEFAULT_CONFIG["delegation"]["restart_handoff"] is False
    monkeypatch.setattr("tools.delegate_tool_config._load_config", dict)
    assert handoff.unit_handoff(SimpleNamespace(children=[]), None) == (None, None)
    release = threading.Event()
    handle = ad.dispatch_async_delegation_batch(
        goals=["a"], context=None, toolsets=None, role="leaf", model="m", session_key=ROUTE_KEY,
        parent_session_id=PARENT, runner=lambda: release.wait(5) and {"results": [_entry(0, "completed")]})
    assert ad.hand_off_for_restart(0.1, 0.1) == 0  # no handoff record: interrupted as before
    assert _row(handle["delegation_id"])["state"] == "running"
    release.set()
    wait_until(lambda: _completions(handle["delegation_id"]), what="the unit delivered as usual")


def test_finished_children_are_kept_and_the_rest_resume_on_the_next_gateway():
    delegation_id, calls = _old_gateway_unit()
    assert ad.hand_off_for_restart(1.0, 5.0) == 1
    assert calls and _completions(delegation_id) == []  # nothing delivered by the old gateway
    row = _row(delegation_id)
    assert row["state"] == "handed_off"
    assert [r["task_index"] for r in json.loads(row["result_json"])["results"]] == [0]
    spec = json.loads(row["task_json"])["handoff"]
    assert spec["resume"] == [1, 2]
    assert spec["children"]["1"]["cwd"] == "/work/one" and spec["children"]["1"]["session_id"] == "child-1b"

    # Old gateway gone: no recovery path marks the row unknown or delivers it.
    _set_row(delegation_id, owner_pid=_dead_pid())
    ad._reset_for_tests()
    assert ad.recover_abandoned_delegations() == 0
    assert ad.restore_undelivered_completions(queue.Queue()) == 0
    assert ad.sweep_orphaned_completions(queue.Queue(), now=time.time() + 3600) == 0
    from agent.subagent_lifecycle import SubagentLifecycleService as peers
    ad.stage_handed_off_delegations()
    assert {p.session_id for p in peers.list_active() if p.parent_session_id == PARENT} == {"child-1b", "child-2"}
    assert _row(delegation_id)["state"] == "handed_off"

    make_runner, seen = _resume_with(lambda i: _entry(i, "completed", f"resumed {i}"))
    assert ad.adopt_handed_off_delegations(make_runner) == 1
    assert ad.adopt_handed_off_delegations(make_runner) == 0  # one adopter only
    assert set(seen["kept"]) == {0} and seen["handoff"]["resume"] == [1, 2]
    assert seen["session_key"] == ROUTE_KEY and seen["parent_session_id"] == PARENT

    events = wait_until(lambda: _completions(delegation_id), what="the resumed unit's completion")
    assert len(events) == 1
    event = events[0]
    assert event["status"] == "completed" and event["session_key"] == ROUTE_KEY
    assert [(r["task_index"], r["summary"]) for r in event["results"]] == [
        (0, "early result"), (1, "resumed 1"), (2, "resumed 2")]
    wait_until(lambda: _row(delegation_id)["state"] == "completed", what="the durable completion")
    assert _row(delegation_id)["delivery_state"] == "pending"
    assert not any(p.parent_session_id == PARENT for p in peers.list_active())
    assert ad.claim_completion_delivery(delegation_id, "first") is True
    assert ad.claim_completion_delivery(delegation_id, "second") is False
    assert _completions(delegation_id) == []


def test_next_gateway_with_the_option_off_delivers_interrupted(monkeypatch):
    delegation_id, _ = _old_gateway_unit()
    assert ad.hand_off_for_restart(1.0, 5.0) == 1
    ad._reset_for_tests()
    monkeypatch.setattr("tools.delegate_tool_config._load_config", lambda: {"restart_handoff": False})
    assert handoff.resume_handed_off_delegations() == 1
    event = wait_until(lambda: _completions(delegation_id), what="the interrupted completion")[0]
    assert [(r["task_index"], r["status"]) for r in event["results"]] == [
        (0, "completed"), (1, "interrupted"), (2, "interrupted")]
    assert "restart_handoff is off" in event["results"][1]["error"]


def test_unit_that_finished_during_the_handoff_is_delivered_as_usual():
    delegation_id, _ = _old_gateway_unit(finish_on_stop=True)
    assert ad.hand_off_for_restart(1.0, 5.0) == 0
    event = wait_until(lambda: _completions(delegation_id), what="the normal completion")[0]
    assert [r["status"] for r in event["results"]] == ["completed"] * 3
    assert _row(delegation_id)["state"] == "completed"


def test_failed_child_during_a_restart_is_delivered_only_by_the_successor():
    stop = threading.Event()

    def runner():
        assert stop.wait(10)
        return {"results": [_entry(0, "error")]}

    delegation_id = _dispatch(runner, lambda deadline, state: stop.set(), n=1)
    assert ad.hand_off_for_restart(1.0, 5.0) == 1
    assert _row(delegation_id)["state"] == "handed_off"
    assert _completions(delegation_id) == []
    ad._reset_for_tests()
    assert ad.adopt_handed_off_delegations(handoff._resume_unit) == 1
    event = wait_until(lambda: _completions(delegation_id), what="the successor reporting the failure")[0]
    assert event["results"] == [_entry(0, "error")]


def test_process_killed_during_the_handoff_is_still_resumed():
    wedged = threading.Event()

    def runner():
        ad.record_unit_child("deleg_call", _entry(0, "completed", "early result"))
        wedged.wait(10)
        return {"results": []}

    delegation_id = _dispatch(runner, lambda deadline, state: None)
    wait_until(lambda: json.loads(_row(delegation_id)["result_json"] or "{}").get("results"), what="child 0 recorded")
    assert ad.hand_off_for_restart(0.05, 0.3) == 0  # the unit never settles before the process "dies"
    assert _row(delegation_id)["state"] == "handed_off"
    ad._reset_for_tests()
    wedged.set()  # the dead process's worker finds no record: nothing is finalized twice

    make_runner, seen = _resume_with(lambda i: _entry(i, "completed", f"resumed {i}"))
    assert ad.adopt_handed_off_delegations(make_runner) == 1
    assert set(seen["kept"]) == {0}
    event = wait_until(lambda: _completions(delegation_id), what="the resumed completion")[0]
    assert [r["summary"] for r in event["results"]] == ["early result", "resumed 1", "resumed 2"]


def test_a_runner_that_cannot_be_built_reports_interrupted():
    delegation_id, _ = _old_gateway_unit()
    assert ad.hand_off_for_restart(1.0, 5.0) == 1
    ad._reset_for_tests()

    def broken(unit):
        raise RuntimeError("record unreadable")

    assert ad.adopt_handed_off_delegations(broken) == 1
    event = wait_until(lambda: _completions(delegation_id), what="the fallback completion")[0]
    assert [r["status"] for r in event["results"]] == ["completed", "interrupted", "interrupted"]
    assert "record unreadable" in event["results"][2]["error"]


# ── Stopping children at a clean point ───────────────────────────────────────
class _Child:
    def __init__(self, tool=None):
        self.tool, self.stops, self._subagent_id, self.session_id = tool, [], "sa-0-test", "child-0"

    def get_activity_summary(self):
        return {"current_tool": self.tool}

    def hard_interrupt(self, message=None, *, tool_reason=None):
        self.stops.append(tool_reason)


def test_children_stop_after_their_tool_call_or_at_the_deadline(monkeypatch):
    busy, idle, stuck = _Child("terminal"), _Child(), _Child("terminal")
    state = {}
    worker = threading.Thread(target=handoff._handoff_fn({0: busy, 1: idle}), args=(time.monotonic() + 10, state))
    worker.start()
    wait_until(lambda: idle.stops, what="the idle child stopped")
    assert busy.stops == []  # still inside its tool call
    busy.tool = None
    worker.join(5)
    assert busy.stops == [handoff.RESTART_TOOL_REASON] and idle.stops == [handoff.RESTART_TOOL_REASON]
    assert busy._delegate_restart_handoff is True and set(state) == {"0", "1"}

    monkeypatch.setattr(handoff, "YIELD_SETTLE_SECONDS", 0.2)
    handoff._handoff_fn({0: stuck})(time.monotonic() + 0.2, {})
    assert stuck.stops == [handoff.RESTART_TOOL_REASON]  # cut at the bound: its call reads "gateway restart"


def test_handed_off_child_keeps_its_tool_state():
    from tools.delegate_tool_child_run import _ChildRun
    calls = []
    child = SimpleNamespace(
        _delegate_restart_handoff=True, session_id="child-0", close=lambda: calls.append("close"),
        release_clients=lambda: calls.append("release"),
        _finalize_owned_session_row=lambda: calls.append(("finalize", child._end_session_on_close)))
    run = _ChildRun(child, SimpleNamespace(), 0, "goal", None, None)
    run.cleanup(heartbeat=SimpleNamespace(stop=lambda: None), child_pool=None, leased_cred_id=None,
                close_deferred=False)
    assert calls == ["release", ("finalize", False)]  # processes, terminal and the session row stay open


# ── Resuming a child ─────────────────────────────────────────────────────────
def _session_db():
    from persistence_assembly import open_persistence, profile_scope
    return open_persistence(profile_scope())


def _conversation(db, session_id):
    from persistence.conversation.messages import ConversationRequest
    return [m.as_openai_message() for m in db.messages.read_conversation(session_id, ConversationRequest())]


def _stored_child(db, *, cut: bool):
    from tests.fixtures.storage_seed import seed_messages, seed_session
    seed_session(db, PARENT, "telegram")
    seed_session(db, "child-1", "subagent", parent_session_id=PARENT,
                 model_config={"_delegate_from": PARENT, "_subagent_id": "sa-1-abcd"})
    calls = [{"id": "call_a", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
             {"id": "call_b", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]
    seed_messages(db, "child-1", {"role": "user", "content": "task 1"},
                  {"role": "assistant", "content": "", "tool_calls": calls},
                  {"role": "tool", "content": "file text", "tool_name": "read_file", "tool_call_id": "call_a"})
    if not cut:
        seed_messages(db, "child-1",
                      {"role": "tool", "content": "[Tool execution cancelled - terminal was abandoned: gateway restart]",
                       "tool_name": "terminal", "tool_call_id": "call_b"},
                      {"role": "assistant", "content": "Operation interrupted."})
    db.sessions.end("child-1", "agent_close")


def test_a_tool_call_cut_by_the_restart_reads_as_interrupted():
    db = _session_db()
    _stored_child(db, cut=True)
    assert handoff._close_cut_tool_calls(db, "child-1") == 1
    assert handoff._close_cut_tool_calls(db, "child-1") == 0
    tail = _conversation(db, "child-1")[-1]
    assert tail["role"] == "tool" and tail["tool_call_id"] == "call_b"
    assert json.loads(tail["content"]) == {"status": "interrupted", "error": handoff.CUT_TOOL_RESULT}


def test_a_closed_interrupted_turn_is_left_as_written():
    db = _session_db()
    _stored_child(db, cut=False)
    assert handoff._close_cut_tool_calls(db, "child-1") == 0


def _resume_unit():
    child = {"goal": "task 1", "context": "ctx", "role": None, "subagent_id": "sa-1-abcd", "session_id": "child-1",
             "cwd": "/work/one", "route": {"backend": "model_map", "label": "quick",
                                           "route": {"base_url": "http://ollama.example.com/v1", "model": "qwen"}}}
    spec = {"version": 1, "parent": {"session_id": PARENT, "model": "main", "provider": "custom",
                                     "base_url": "http://ollama.example.com/v1"},
            "children": {"1": child}, "task_count": 2, "live_deleg_id": "deleg_call", "top_role": "leaf"}
    return {"delegation_id": "deleg_call", "parent_session_id": PARENT, "goals": ["task 0", "task 1"],
            "handoff": spec, "kept": {}}


@pytest.fixture
def resume_seams(monkeypatch):
    built = {}

    def build(**kwargs):
        built.update(kwargs)
        return SimpleNamespace(_progress_identity_ref={})

    monkeypatch.setattr("tools.delegate_tool_results._build_child_preserving_parent_tools", build)
    monkeypatch.setattr("tools.delegate_tool_config._load_config", lambda: {"restart_handoff": True})
    monkeypatch.setattr("tools.delegate_tool_routes._resolve_delegation_credentials", lambda route, parent: {
        "model": route.get("model"), "provider": None, "base_url": route.get("base_url"), "api_key": None,
        "api_mode": None})
    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", lambda **kw: {
        "base_url": "http://ollama.example.com/v1", "api_key": "local"})

    def never(*args, **kwargs):
        raise AssertionError("the recorded route must not be asked of the backend again")
    monkeypatch.setattr("tools.delegate_tool_routes._route_one", never)
    return built


def test_child_resumes_its_stored_session_on_its_recorded_route(resume_seams):
    db = _session_db()
    _stored_child(db, cut=True)
    unit = handoff._ResumedUnit(_resume_unit())
    parent = handoff._ResumeParent(unit.spec["parent"], db)
    child = unit._build(1, unit.spec["children"]["1"], parent, db)

    assert resume_seams["resume_session_id"] == "child-1" and resume_seams["subagent_id"] == "sa-1-abcd"
    assert resume_seams["model"] == "qwen" and resume_seams["override_base_url"] == "http://ollama.example.com/v1"
    assert resume_seams["parent_agent"].session_id == PARENT and resume_seams["goal"] == "task 1"
    assert resume_seams["context"] == "ctx"
    assert db.sessions.get("child-1").ended_at is None  # reopened for the continue turn
    resume = child._delegate_handoff_turn
    assert resume["message"] == handoff.RESUME_MESSAGE and resume["cwd"] == "/work/one"
    assert [m.get("tool_call_id") for m in resume["history"] if m["role"] == "tool"] == ["call_a", "call_b"]
    assert child._delegate_route == {"backend": "model_map", "label": "quick"}
    assert child._delegation_id == "deleg_call" and child._progress_identity_ref == {"delegation_id": "deleg_call"}


def test_last_tool_checkpoint_survives_handover(tmp_path, resume_seams):
    from tools import delegate_tool_resumable as resume
    from tools.delegate_tool_child_run import _ChildRun
    from tools.terminal_tool import clear_session_cwd, get_session_cwd, record_session_cwd

    raw = _resume_unit()
    spec = raw["handoff"]["children"]["1"]
    sid = spec["subagent_id"]
    latest = tmp_path / "latest"
    latest.mkdir()
    try:
        with _session_db() as db:
            _stored_child(db, cut=False)
            parent = SimpleNamespace(_session_db=db, session_id=PARENT, _current_task_id=None)
            child = SimpleNamespace(_subagent_id=sid, session_id=spec["session_id"], tool_progress_callback=None,
                                    _delegate_resume=spec, _delegate_handoff_turn={"cwd": str(tmp_path)})
            run = _ChildRun(child, parent, 1, spec["goal"], sid, None)
            run.seed_workspace()
            child._delegate_restart_handoff = True
            record_session_cwd(sid, str(latest))
            child.tool_progress_callback("tool.completed", "terminal")
            spec.update(handoff._child_state(child))
            assert db.coordination.get_subagent(subagent_id=sid).document["cwd"] == str(latest)
            resume.record_stop(run, {"status": "interrupted"})
        clear_session_cwd(sid)
        unit = handoff._ResumedUnit(json.loads(json.dumps(raw)))
        with _session_db() as db:
            stored = db.coordination.get_subagent(subagent_id=sid)
            assert stored.document["cwd"] == str(latest)
            assert stored.stop_cause == "gateway_shutdown"
            parent = handoff._ResumeParent(unit.spec["parent"], db)
            rebuilt = unit._build(1, unit.spec["children"]["1"], parent, db)
            assert rebuilt._delegate_handoff_turn["cwd"] == str(latest)
            assert resume_seams["context"] == spec["context"]
            _ChildRun(rebuilt, parent, 1, spec["goal"], sid, None).seed_workspace()
            assert get_session_cwd(sid) == str(latest)
    finally:
        clear_session_cwd(sid)


def test_resumed_child_is_built_with_the_whole_goal_and_context_it_was_given(resume_seams):
    goal = "first line\n" + "a long line of the goal " * 2000
    context = "context\n\n  indented " + "z" * 40000
    db = _session_db()
    _stored_child(db, cut=True)
    raw = _resume_unit()
    raw["handoff"]["children"]["1"].update(goal=goal, context=context)
    unit = handoff._ResumedUnit(raw)
    parent = handoff._ResumeParent(unit.spec["parent"], db)
    unit._build(1, unit.spec["children"]["1"], parent, db)
    assert resume_seams["goal"] == goal and resume_seams["context"] == context


def test_child_without_a_stored_session_is_not_resumed(resume_seams):
    db = _session_db()
    unit = handoff._ResumedUnit(_resume_unit())
    with pytest.raises(handoff._NotResumable):
        unit._build(1, unit.spec["children"]["1"], handoff._ResumeParent(unit.spec["parent"], db), db)


def test_resumed_unit_reports_a_missing_session_as_interrupted(resume_seams, monkeypatch):
    unit = _resume_unit()
    unit["kept"] = {0: _entry(0, "completed", "early result")}
    result = handoff._ResumedUnit(unit).run()
    assert [(r["task_index"], r["status"]) for r in result["results"]] == [(0, "completed"), (1, "interrupted")]
    assert "could not be resumed" in result["results"][1]["error"]
    assert result["delegation_id"] == "deleg_call"


def test_route_with_a_credential_is_stored_without_it_and_asked_again(monkeypatch):
    from tools.delegate_tool_routes import TaskRoute
    route = TaskRoute({}, {"provider": "openrouter", "model": "m", "api_key": "sk-test", "label": "deep"},
                      backend="model_map", label="deep")
    spec = handoff._route_spec(route)
    assert spec == {"backend": "model_map", "label": "deep", "route": {"provider": "openrouter", "model": "m"},
                    "reask": True}
    assert "sk-test" not in json.dumps(spec)

    monkeypatch.setattr("tools.delegate_tool_routes._active_provider", lambda config: SimpleNamespace(name="model_map"))
    monkeypatch.setattr("tools.delegate_tool_routes._declared_parameters", lambda provider, config: {})
    answer = {"provider": "openrouter", "model": "m", "api_key": "sk-test", "label": "deep"}
    monkeypatch.setattr("tools.delegate_tool_routes._route_one", lambda *args: dict(answer))
    task = {"goal": "g", "task": {"goal": "g"}}
    assert handoff._ask_again(1, task, spec["route"], "model_map", {}) == {
        "provider": "openrouter", "model": "m", "api_key": "sk-test"}
    answer["model"] = "other"
    with pytest.raises(handoff._NotResumable):
        handoff._ask_again(1, task, spec["route"], "model_map", {})


def test_child_run_continues_the_stored_transcript(tmp_path):
    from tools.delegate_tool_child_run import _ChildRun
    from tools.terminal_tool import get_session_cwd
    seen = {}
    history = [{"role": "user", "content": "task 1"}, {"role": "assistant", "content": "working"}]

    class Child:
        _delegate_handoff_turn = {"history": history, "message": handoff.RESUME_MESSAGE, "cwd": str(tmp_path)}

        def run_conversation(self, user_message, **kw):
            seen.update(kw, user_message=user_message)
            return {"final_response": "done", "completed": True}

    def no_worktree(*args):
        raise AssertionError("a resumed child keeps its workspace")

    run = _ChildRun(Child(), SimpleNamespace(_current_task_id=None), 1, "task 1", "sa-1-abcd", None)
    from unittest.mock import patch
    with patch("tools.delegate_tool_child_run._create_isolated_worktree", no_worktree):
        run.seed_workspace()
        result, failure, _ = run.await_child()
    assert failure is None and result["final_response"] == "done"
    assert seen["user_message"] == handoff.RESUME_MESSAGE and seen["conversation_history"] == history
    assert get_session_cwd("sa-1-abcd") == str(tmp_path)


@pytest.mark.asyncio
async def test_gateway_hands_off_only_on_a_restart_with_the_option_on(monkeypatch):
    from gateway.run_shutdown import GatewayShutdownMixin
    calls = []
    monkeypatch.setattr(ad, "hand_off_for_restart", lambda grace, timeout: calls.append((grace, timeout)))
    monkeypatch.setattr("gateway.run_shutdown._effective_watchdog_leash", lambda runner: 90.0)
    ctx = SimpleNamespace(elapsed=lambda: 0.0)
    monkeypatch.setattr("tools.delegate_tool_config._load_config", lambda: {"restart_handoff": True})
    await GatewayShutdownMixin._stop_hand_off_delegations(SimpleNamespace(_restart_requested=False), ctx)
    assert calls == []
    await GatewayShutdownMixin._stop_hand_off_delegations(SimpleNamespace(_restart_requested=True), ctx)
    assert calls == [(30.0, 60.0)]
    monkeypatch.setattr("tools.delegate_tool_config._load_config", dict)
    await GatewayShutdownMixin._stop_hand_off_delegations(SimpleNamespace(_restart_requested=True), ctx)
    assert calls == [(30.0, 60.0)]


def test_resumed_unit_runs_the_child_through_the_usual_child_run(resume_seams, monkeypatch):
    from unittest.mock import MagicMock
    db = _session_db()
    _stored_child(db, cut=True)
    child = MagicMock()
    child.run_conversation.return_value = {"final_response": "finished after the restart", "completed": True,
                                           "interrupted": False, "api_calls": 2, "messages": []}
    for name, value in (("_delegate_restart_handoff", False), ("_delegate_live_writer", None),
                        ("_live_transcript_path", None), ("_delegate_output_schema", None), ("_delegate_images", []),
                        ("_credential_pool", None), ("_subagent_id", "sa-1-abcd")):
        setattr(child, name, value)
    monkeypatch.setattr("tools.delegate_tool_results._build_child_preserving_parent_tools", lambda **kw: child)
    unit = _resume_unit()
    unit["kept"] = {0: _entry(0, "completed", "early result")}
    result = handoff._ResumedUnit(unit).run()
    assert [(r["task_index"], r["status"], r["summary"]) for r in result["results"]] == [
        (0, "completed", "early result"), (1, "completed", "finished after the restart")]
    kwargs = child.run_conversation.call_args.kwargs
    assert kwargs["user_message"] == handoff.RESUME_MESSAGE
    assert kwargs["conversation_history"][-1]["tool_call_id"] == "call_b"  # the cut call reads as interrupted
    child.close.assert_called_once_with()  # finished normally: torn down as usual


def test_secret_filter_keeps_settings_and_drops_credentials():
    value = {"extra_body": {"thinking": {"budget_tokens": 2048}}, "max_tokens": 10,
             "extra_headers": {"X-Api-Key": "k1", "Ocp-Apim-Subscription-Key": "k2", "Authorization": "Bearer k3"},
             "access_token": "k4", "base_url": "https://llm.example.com/v1?key=k5"}
    clean, dropped = handoff._strip_secrets(value)
    assert dropped and clean == {"extra_body": {"thinking": {"budget_tokens": 2048}}, "max_tokens": 10,
                                 "extra_headers": {}}


def test_child_stopped_for_the_handoff_is_not_recorded_as_finished():
    stop, recorded, wedged = threading.Event(), threading.Event(), threading.Event()

    def runner():
        stop.wait(10)
        ad.record_unit_child("deleg_call", _entry(0, "completed", "finished in the grace window"))
        ad.record_unit_child("deleg_call", _entry(1, "interrupted"))  # stopped child; its sibling never settles
        recorded.set()
        wedged.wait(10)
        return {"results": []}

    delegation_id = _dispatch(runner, lambda deadline, state: stop.set())
    assert ad.hand_off_for_restart(0.1, 0.5) == 0
    assert recorded.wait(5)
    kept = json.loads(_row(delegation_id)["result_json"])["results"]
    assert [(r["task_index"], r["status"]) for r in kept] == [(0, "completed")]
    ad._reset_for_tests()
    wedged.set()
    make_runner, seen = _resume_with(lambda i: _entry(i, "completed", f"resumed {i}"))
    assert ad.adopt_handed_off_delegations(make_runner) == 1
    assert set(seen["kept"]) == {0}
    wait_until(lambda: _completions(delegation_id), what="the resumed completion")


class _BusyChild:
    """A child inside a tool call until its tool thread is asked to yield (``yields``) or forever."""

    def __init__(self, tid, yields):
        import threading
        self._tool_worker_threads = {tid}
        self._tool_worker_threads_lock = threading.Lock()
        self.in_tool, self.yields, self.session_id = True, yields, f"child-{tid}"

    def get_activity_summary(self):
        return {"current_tool": "terminal" if self.in_tool else None}


def test_child_in_a_command_at_the_deadline_yields_it_instead_of_being_cut(monkeypatch):
    import time
    from tools import delegate_tool_handoff as dh
    stopped, yielded = [], []
    children = {0: _BusyChild(101, yields=True), 1: _BusyChild(102, yields=False)}

    def request_yield(tid):
        yielded.append(tid)
        for child in children.values():
            if tid in child._tool_worker_threads and child.yields:
                child.in_tool = False

    monkeypatch.setattr("tools.interrupt.request_yield", request_yield)
    monkeypatch.setattr(dh, "_signal_child_stop", lambda child, **kw: stopped.append((child.session_id, child.in_tool)))
    monkeypatch.setattr(dh, "_child_state", lambda child: {"session_id": child.session_id})
    monkeypatch.setattr(dh, "YIELD_SETTLE_SECONDS", 0.6)
    state = {}
    started = time.monotonic()
    dh._handoff_fn(children)(started + 0.2, state)
    assert sorted(yielded) == [101, 102]
    assert stopped[0] == ("child-101", False)
    assert stopped[1] == ("child-102", True)
    assert time.monotonic() - started >= 0.8
    assert set(state) == {"0", "1"}


def _occupy_only_slot():
    release, occupied = threading.Event(), threading.Event()

    def occupy():
        occupied.set()
        release.wait(10)
        return {"status": "completed", "summary": "slot released"}

    handle = ad.dispatch_async_delegation(
        goal="occupy", context=None, toolsets=None, role="leaf", model="m", session_key=ROUTE_KEY,
        runner=occupy, max_async_children=1)
    assert handle["status"] == "dispatched" and occupied.wait(5)
    return release


def test_queued_unit_is_handed_off_whole_and_queued_again_on_the_next_gateway():
    """delegation.at_capacity: queue -- a unit still waiting for a slot survives the restart and keeps waiting."""
    first_release = _occupy_only_slot()
    released, ran = [], threading.Event()
    handle = ad.dispatch_async_delegation_batch(
        goals=[f"task {i}" for i in range(3)], context=None, toolsets=None, role="leaf", model="m",
        session_key=ROUTE_KEY, parent_session_id=PARENT, runner=lambda: ran.set() or {"results": []},
        delegation_id="deleg_call", handoff=_spec(3), handoff_fn=lambda deadline, state: None, max_async_children=1,
        queue_at_capacity=True, release_fn=lambda: released.append(True))
    assert handle["status"] == "queued"
    assert ad.hand_off_for_restart(0.1, 0.5) == 1
    assert released == [True] and not ran.is_set()
    assert _completions("deleg_call") == []
    row = _row("deleg_call")
    spec = json.loads(row["task_json"])["handoff"]
    assert row["state"] == "handed_off" and spec["queued"] is True and spec["resume"] == [0, 1, 2]
    assert spec["max_async_children"] == 1
    first_release.set()

    ad._reset_for_tests()
    _drain(process_registry.completion_queue)
    second_release = _occupy_only_slot()
    make_runner, _seen = _resume_with(lambda i: _entry(i, "completed", f"resumed {i}"))
    assert ad.adopt_handed_off_delegations(make_runner) == 1
    assert [r["status"] for r in ad.list_async_delegations() if r["delegation_id"] == "deleg_call"] == ["queued"]
    assert _completions("deleg_call") == []
    second_release.set()
    event = wait_until(lambda: _completions("deleg_call"), what="the queued unit's completion")[0]
    assert [(r["task_index"], r["summary"]) for r in event["results"]] == [
        (0, "resumed 0"), (1, "resumed 1"), (2, "resumed 2")]


# ── Start time and tool count survive the handoff ───────────────────────────
def _registered_child(subagent_id, **attrs):
    from tools.delegate_tool_child_run import _register_child
    child = SimpleNamespace(_subagent_id=subagent_id, model="m", _delegate_depth=1, _parent_session_id=PARENT, **attrs)
    assert _register_child(child, SimpleNamespace(session_id=PARENT), "goal", owner_session_id=None,
                           owner_transport=None, owner_session_record=None) == subagent_id
    return child


def _record(subagent_id) -> dict:
    from tools.delegate_tool_registry import list_active_subagents
    return next(r for r in list_active_subagents() if r["subagent_id"] == subagent_id)


def test_handed_off_child_reports_its_original_start_and_tool_count(resume_seams):
    from tools.delegate_tool_registry import _active_subagents, _active_subagents_lock, _unregister_subagent
    from tools.delegate_tool_progress import _ChildProgressRelay
    from tools.delegate_tool_child_run import _ChildRun

    # Old gateway: a running child that has made 7 tool calls since its start 20 minutes ago.
    started = time.time() - 1200
    old = _registered_child("sa-1-abcd", tool=None, stops=[], session_id="child-1")
    old.hard_interrupt = lambda message=None, *, tool_reason=None: None
    old.get_activity_summary = lambda: {"current_tool": None}
    with _active_subagents_lock:
        _active_subagents["sa-1-abcd"].update(started_at=started, tool_count=7)
    state = {}
    handoff._handoff_fn({1: old})(time.monotonic() + 5, state)
    assert state["1"]["started_at"] == started and state["1"]["tool_count"] == 7
    _unregister_subagent("sa-1-abcd", agent=old)

    # The spec the old gateway stored; the next gateway builds the child from it.
    unit = _resume_unit()
    unit["handoff"]["children"]["1"].update(state["1"])
    db = _session_db()
    _stored_child(db, cut=True)
    ru = handoff._ResumedUnit(unit)
    parent = handoff._ResumeParent(ru.spec["parent"], db)
    child = ru._build(1, ru.spec["children"]["1"], parent, db)
    child._subagent_id, child.model, child._delegate_depth, child._parent_session_id = "sa-1-abcd", "m", 1, PARENT

    # New gateway: registered with the original start and count, and the next call counts on from 7.
    from tools.delegate_tool_child_run import _register_child
    _register_child(child, parent, "task 1", owner_session_id=None, owner_transport=None, owner_session_record=None)
    rec = _record("sa-1-abcd")
    assert rec["started_at"] == started and rec["tool_count"] == 7
    relay = _ChildProgressRelay(1, "task 1", None, lambda *a, **k: None, 2, "sa-1-abcd", None, 0, "m", None, {})
    relay._on_tool_started("terminal", "ls", {}, {})
    assert _record("sa-1-abcd")["tool_count"] == 8 and relay.tool_count == 8
    assert _record("sa-1-abcd")["started_at"] == started

    # Elapsed time counts from the original start, not from the new gateway.
    run = _ChildRun(child, parent, 1, "task 1", "sa-1-abcd", None)
    assert run.elapsed() >= 1199
    _unregister_subagent("sa-1-abcd", agent=child)


def test_resumed_child_without_a_recorded_start_uses_the_dispatch_time_and_stored_tool_results(resume_seams):
    db = _session_db()
    _stored_child(db, cut=True)  # two tool calls, one result stored
    unit = _resume_unit()
    unit["dispatched_at"] = time.time() - 600
    ru = handoff._ResumedUnit(unit)
    child = ru._build(1, ru.spec["children"]["1"], handoff._ResumeParent(ru.spec["parent"], db), db)
    assert child._delegate_started_at == unit["dispatched_at"]
    assert child._delegate_tool_count == 2  # call_a and the closed call_b


def test_route_request_survives_the_handoff_so_continue_can_route_again(resume_seams):
    """A restart must not strip the request a route was made from: the durable record of the resumed run is
    written from it, and ``action='continue'`` re-routes with it."""
    from tools.delegate_tool_routes import TaskRoute
    request = {"option": "opus"}
    route = TaskRoute({}, {"model": "qwen", "base_url": "http://ollama.example.com/v1", "label": "opus"},
                      backend="model_map", label="opus", request=request)
    saved = handoff._route_spec(route)
    assert saved["request"] == request

    unit = handoff._ResumedUnit(_resume_unit())
    parent = handoff._ResumeParent(unit.spec["parent"], _session_db())
    rebuilt = unit._route(1, {"route": json.loads(json.dumps(saved)), "goal": "g"}, parent, {})
    assert rebuilt.request == request and rebuilt.label == "opus" and rebuilt.backend == "model_map"


def test_handoff_record_from_before_the_request_was_kept_still_resumes(resume_seams):
    unit = handoff._ResumedUnit(_resume_unit())
    parent = handoff._ResumeParent(unit.spec["parent"], _session_db())
    rebuilt = unit._route(1, unit.spec["children"]["1"], parent, {})
    assert rebuilt.request is None  # older handoffs lack the request but still carry the effective label


def test_restart_keeps_continue_route_and_endpoint_through_record_start(resume_seams, monkeypatch):
    from tools.delegate_tool_resumable import _spec
    db = _session_db()
    _stored_child(db, cut=True)
    unit = handoff._ResumedUnit(_resume_unit())
    spec = unit.spec["children"]["1"]
    spec["route"]["request"] = {"option": "quick"}
    parent = handoff._ResumeParent(unit.spec["parent"], db)
    child = SimpleNamespace(session_id="child-1", model="qwen", _progress_identity_ref={},
                            _delegate_resume={"endpoint": ("custom", "digest"), "goal": "task 1"})
    monkeypatch.setattr("tools.delegate_tool_results._build_child_preserving_parent_tools", lambda **kw: child)
    record = _spec(unit._build(1, spec, parent, db))
    assert record["route_request"] == {"option": "quick"}
    assert record["endpoint"] == ["custom", "digest"] and record["goal"] == "task 1"

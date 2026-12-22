"""A subagent lane that ends must not drop out of its parent's view: its run's end (completed, stopped by the
parent, cut off, or killed with the gateway) is written onto the parent's durable todo list, and the
post-compaction snapshot shows it until the parent continues the lane, re-dispatches it, or closes the item.

Found live in Jacob's relift chat (2026-12-06): items such as 'winci' and 'lgame' stayed 'blocked [owner sa-...]'
for a day after their subagents had ended, lanes the parent stopped were never re-listed, and every compaction
replayed them as if a lane were still on them. Real SQLite, real compaction fold, real boot recovery.
"""

import json
import time
from types import SimpleNamespace
from unittest.mock import patch

from tests.fixtures.legacy_seed import create_session, end_session
from tests.tools.test_delegate_continue import _parent
from tools.todo_tool import TODO_INJECTION_HEADER, TodoStore, todo_tool


class _Agent(SimpleNamespace):
    """A stand-in AIAgent for the todo tool (weak-referenceable)."""


def _agent(db, session_id):
    return _Agent(session_id=session_id, _session_db=db, persistence=db, _todo_store=TodoStore())


def _todos(db, session_id, **kwargs):
    return json.loads(todo_tool(store=(a := _agent(db, session_id))._todo_store, agent=a, **kwargs))


def _run(parent, sid, goal="port the Windows corpus CI job to Wine"):
    child = SimpleNamespace(session_id=f"child-{sid}", model="m", _parent_session_id=parent.session_id,
                            _delegate_resume={"goal": goal, "route": SimpleNamespace(request={})})
    return SimpleNamespace(child=child, parent_agent=parent, subagent_id=sid, worktree_info=None, child_task_id="t")


def _start_and_stop(parent, sid, entry, **kw):
    from tools import delegate_tool_resumable as r
    run = _run(parent, sid, **kw)
    with patch.object(r, "_child_cwd", return_value=None):
        r.record_start(run)
        r.record_stop(run, entry)
    return run


def _snapshot_after_compaction(db, old, new):
    """One compaction onto a fresh agent (the gateway builds one per message): the injected todo text."""
    from agent.conversation_compression import _fold_todo_snapshot
    create_session(db, new, source="cli", parent_session_id=old)
    end_session(db, old, "compression")
    compressed = [{"role": "user", "content": "summary"}, {"role": "assistant", "content": "ok"}]
    _fold_todo_snapshot(_agent(db, new), compressed)
    texts = [str(m.get("content")) for m in compressed if TODO_INJECTION_HEADER in str(m.get("content"))]
    assert texts, compressed
    return texts[0]


def test_lane_end_uses_the_tip_list_without_rereading_its_ancestors(monkeypatch):
    from tests.gateway.test_session_list_scale import _statements
    from tools.todo_lane_ends import note_end

    db = _parent('part0').persistence
    for n in range(1, 41):
        create_session(db, f'part{n}', source='cli', parent_session_id=f'part{n-1}')
        end_session(db, f'part{n-1}', 'compression')
    _todos(db, 'part40', todos=[{'id': 'work', 'owner': 'sa-child', 'content': 'Work', 'status': 'blocked'}])
    start = time.process_time()
    with _statements(monkeypatch) as statements:
        assert note_end(db, 'sa-child', {'parent_session_id': 'part40'}, {'status': 'completed'})
    print('lane end CPU', time.process_time() - start, 'statements', len(statements))
    assert 'ended' in db.sessions.get_todos('part40')['todos'][0]
    assert len(statements) < 20


def test_a_lane_that_finished_marks_its_open_item_and_the_mark_survives_compaction():
    parent = _parent("relift-0")
    db = parent.persistence
    _todos(db, "relift-0", todos=[{"id": "winci", "content": "win-ci: wine job under 15 min", "status": "blocked",
                                   "owner": "sa-winci"}])
    _start_and_stop(parent, "sa-winci", {"status": "completed", "exit_reason": "completed"})

    item = {i["id"]: i for i in _todos(db, "relift-0")["todos"]}["winci"]
    assert item["status"] == "blocked" and "ended" in item and "completed" in item["ended"]
    text = _snapshot_after_compaction(db, "relift-0", "relift-1")
    line = next(ln for ln in text.splitlines() if "winci." in ln)
    assert "sa-winci" in line and "ENDED" in line, text
    assert "no subagent is working" in text


def test_a_lane_stopped_without_an_item_gets_one_that_survives_compaction():
    parent = _parent("relift-0")
    db = parent.persistence
    _todos(db, "relift-0", todos=[{"id": "gate", "content": "gate round13", "status": "in_progress"}])
    _start_and_stop(parent, "sa-gba", {"status": "interrupted"}, goal="relift GBA: take the guest's next step")

    items = {i["id"]: i for i in _todos(db, "relift-0")["todos"]}
    lane = items["lane-sa-gba"]
    assert lane["status"] == "blocked" and lane["owner"] == "sa-gba"
    assert "relift GBA: take the guest's next step" in lane["content"] and "stopped" in lane["ended"]
    text = _snapshot_after_compaction(db, "relift-0", "relift-1")
    assert "lane-sa-gba." in text and "relift GBA" in text and "ENDED" in text


def test_a_lane_that_completed_with_nothing_open_adds_nothing():
    parent = _parent("relift-0")
    db = parent.persistence
    _todos(db, "relift-0", todos=[{"id": "gate", "content": "gate round13", "status": "in_progress"}])
    _start_and_stop(parent, "sa-done", {"status": "completed", "exit_reason": "completed"})
    assert [i["id"] for i in _todos(db, "relift-0")["todos"]] == ["gate"]


def test_continuing_the_lane_clears_the_mark():
    from tools import delegate_tool_resumable as r
    parent = _parent("relift-0")
    db = parent.persistence
    _todos(db, "relift-0", todos=[{"id": "lgame", "content": "Neverball, Tux Racer", "status": "blocked",
                                   "owner": "sa-lg"}])
    run = _start_and_stop(parent, "sa-lg", {"status": "completed", "exit_reason": "completed"})
    run.child._delegate_run_origin = "continue"  # delegate_task(action='continue') starts the same subagent again
    with patch.object(r, "_child_cwd", return_value=None):
        r.record_start(run)
    item = {i["id"]: i for i in _todos(db, "relift-0")["todos"]}["lgame"]
    assert "ended" not in item
    assert "ENDED" not in _snapshot_after_compaction(db, "relift-0", "relift-1")


def test_reassigning_the_item_clears_the_mark():
    parent = _parent("relift-0")
    db = parent.persistence
    _todos(db, "relift-0", todos=[{"id": "lgame", "content": "Tux Racer", "status": "blocked", "owner": "sa-old"}])
    _start_and_stop(parent, "sa-old", {"status": "completed", "exit_reason": "completed"})
    out = _todos(db, "relift-0", todos=[{"id": "lgame", "owner": "sa-new", "status": "in_progress"}], merge=True)
    assert "ended" not in {i["id"]: i for i in out["todos"]}["lgame"]


def test_a_lane_killed_with_its_gateway_is_recorded_at_boot_and_survives_compaction():
    """The 2026-12-05 cpu_sampler segfaults: every running subagent's owner died; boot recovery must put each
    lane on its parent's list, not only answer the delegation with 'owner exited'."""
    from tools import delegate_tool_resumable as r
    from tools.async_delegation import recover_abandoned_delegations

    parent = _parent("relift-0")
    db = parent.persistence
    _todos(db, "relift-0", todos=[{"id": "gate", "content": "gate", "status": "in_progress"}])
    run = _run(parent, "sa-crash", goal="relift NDS: take the DS guest's next step")
    with patch.object(r, "_child_cwd", return_value=None), \
            patch.object(r, "_owner_identity", return_value={"owner_pid": 2 ** 22 + 7, "owner_started_at": 1}):
        r.record_start(run)  # running, owned by a process that no longer exists; no stop record ever lands
    recover_abandoned_delegations()

    lane = {i["id"]: i for i in _todos(db, "relift-0")["todos"]}["lane-sa-crash"]
    assert "NDS" in lane["content"] and "died" in lane["ended"]
    assert "lane-sa-crash." in _snapshot_after_compaction(db, "relift-0", "relift-1")


def test_an_owner_exited_result_names_the_goal_and_how_to_respawn():
    from tools.async_delegation import _recoveries
    row = SimpleNamespace(owner_pid=2 ** 22 + 7, owner_started_at=1, delegation_id="deleg_x", state="running",
                          task={"goal": "relift N64: next step", "task_transcripts": {}}, result=None,
                          origin_session="k", origin_ui_session_id="", origin_session_id="relift-0",
                          parent_session_id="relift-0", dispatched_at=time.time() - 60, updated_at=time.time())
    ledger = SimpleNamespace(list_inflight_delegations=lambda: [row])
    with patch("tools.delegate_tool_resumable.continuable_of", return_value=[]):
        recoveries, _ = _recoveries(ledger, lambda pid, started: False, {})
    error = recoveries[0].event["error"]
    assert "relift N64: next step" in error and "re-dispatch" in error


def _handed_off(parent, sid):
    """A child the restart handoff stopped at a step boundary: flagged, entry ``interrupted``/``handed_off``."""
    run = _run(parent, sid, goal="port the corpus job")
    run.child._delegate_restart_handoff = True
    return run


def test_a_child_handed_over_in_a_restart_is_carried_not_stopped_by_the_user():
    """Found live 2026-12-12: a roll's handoff left rows 'stopped' and lanes 'stopped (by you or the user)'."""
    from tools import delegate_tool_resumable as r
    parent = _parent("carry-0")
    db = parent.persistence
    _todos(db, "carry-0", todos=[{"id": "lane", "content": "lane", "status": "in_progress", "owner": "sa-h"}])
    run = _handed_off(parent, "sa-h")
    with patch.object(r, "_child_cwd", return_value=None):
        r.record_start(run)
        r.record_stop(run, {"status": "interrupted", "exit_reason": "handed_off"})

    from tests.tools.test_delegate_resumable import _db_rows
    state, _pinned, record = _db_rows(parent)["sa-h"]
    assert (state, record["resume_mode"], record["stop_cause"]) == ("resumable", "AUTO_ON_BOOT", "gateway_shutdown")
    ended = {i["id"]: i for i in _todos(db, "carry-0")["todos"]}["lane"]["ended"]
    assert "carried over a restart" in ended and "user" not in ended, ended


def test_a_failed_handoff_still_leaves_the_child_for_the_boot_resume():
    """The relay failing must not lose the child: its row is resumable and due once another process owns the gateway."""
    from tools import delegate_tool_auto_resume as auto
    from tools import delegate_tool_resumable as r
    from tests.tools.test_delegate_resumable import _db_rows
    parent = _parent("carry-1")
    run = _handed_off(parent, "sa-f")
    with patch.object(r, "_child_cwd", return_value=None):
        r.record_start(run)
        r.record_stop(run, {"status": "interrupted", "exit_reason": "handed_off"})
    state, _pinned, record = _db_rows(parent)["sa-f"]
    assert state == "resumable"
    with patch.object(r, "_owner_identity", return_value={"owner_pid": 2 ** 22 + 9, "owner_started_at": 5}):
        assert auto._due(record, time.time())
    assert auto._cause(record) == "a gateway restart"


def test_a_plain_interrupt_without_the_handoff_flag_is_still_a_user_stop():
    from tools import delegate_tool_resumable as r
    parent = _parent("carry-2")
    run = _run(parent, "sa-u")
    with patch.object(r, "_child_cwd", return_value=None):
        r.record_start(run)
        r.record_stop(run, {"status": "interrupted", "exit_reason": "interrupted"})
    from tests.tools.test_delegate_resumable import _db_rows
    assert _db_rows(parent)["sa-u"][0] == "stopped"

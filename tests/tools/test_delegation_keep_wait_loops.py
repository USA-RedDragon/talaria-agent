"""delegation.keep_child_processes keeps real work, not wait loops.

A finished subagent's background process that only waited on the subagent's own work (``while pgrep -f ...; do
sleep N; done``, which matches its own command line and never ends) stops with the subagent and is reported as
stopped; builds, runs and servers move to the parent with a note that says what each one is. A process the child
handed off itself (process_manage handoff) is the parent's already and is left alone.
"""

from __future__ import annotations

import time
import types

import pytest

import tools.delegate_tool_config as delegate_config
from tools.delegate_tool_child_run import _ChildRun
from tools.process_kinds import describe_process, is_wait_loop
from tools.process_registry import process_registry


@pytest.fixture(autouse=True)
def _plain_spawn(monkeypatch):
    import tools.process_registry as _pr
    monkeypatch.setattr(_pr, "_SYSTEMD_SCOPE_AVAILABLE", False)
    monkeypatch.setattr(delegate_config, "_get_keep_child_processes", lambda: True)


def _run(sid):
    parent = types.SimpleNamespace(session_id="sess-wait", _current_task_id="parent-turn-w")
    child = types.SimpleNamespace(_process_owner_task_ids={sid}, _delegate_restart_handoff=False,
                                  _handed_off_processes=[])
    run = types.SimpleNamespace(child=child, parent_agent=parent, child_task_id=sid, subagent_id=sid)
    run.keep_background_processes = lambda: _ChildRun.keep_background_processes(run)
    return run


@pytest.mark.parametrize("command,wait", [
    ('while pgrep -f "corpus_run --all" >/dev/null; do sleep 30; done', True),
    ("until ! pgrep -f ninja; do sleep 5; done; echo finished", True),
    ("while true; do sleep 60; done", True),
    ("bash -c 'while kill -0 4123 2>/dev/null; do sleep 10; done'", True),
    ("while [ -e build/.lock ]; do sleep 2; done", True),
    ("sleep 300", False),
    ("ninja -C build", False),
    ("while pgrep -f x; do sleep 5; rsync -a out/ host:out/; done", False),
    ("while pgrep -f $(cat pidfile); do sleep 1; done", False),
    ("while pgrep x; do sleep 1; done && make install", False),
    ("while read l; do echo $l; done < list", False),
])
def test_is_wait_loop(command, wait):
    assert is_wait_loop(command) is wait


@pytest.mark.parametrize("command,what", [
    ("cd ~/src && ninja -C build -j8", "a build"), ("ctest --test-dir build", "a test run"),
    ("python -m http.server 8000", "a server"), ("rsync -a a/ b/", "a download or sync"),
    ("./corpus_run --all", "a run of corpus_run"),
])
def test_describe_process(command, what):
    assert describe_process(command) == what


def _wait_exit(proc):
    deadline = time.time() + 10
    while not proc.exited and time.time() < deadline:
        time.sleep(0.05)
    return proc.exited


def test_wait_loop_stops_with_the_child_real_work_is_kept_and_named():
    sid = "sa-0-wait01"
    work = process_registry.spawn_local("sleep 30", task_id=sid, owner_task_id=sid)
    loop = process_registry.spawn_local("while pgrep -f 'sleep 30' >/dev/null; do sleep 1; done", task_id=sid,
                                        owner_task_id=sid)
    run = _run(sid)
    try:
        entry: dict = {}
        _ChildRun.account_background_processes(run, entry)
        assert [k["session_id"] for k in entry["handed_off_processes"]] == [work.id]
        kept = entry["handed_off_processes"][0]
        assert kept["what"] == "a run of sleep" and "it is a run of sleep" in kept["note"]
        assert work.owner_task_id == "parent-turn-w" and work.kept_from_child
        assert [w["session_id"] for w in entry["stopped_wait_loops"]] == [loop.id]
        assert "orphaned_processes" not in entry
        assert loop.owner_task_id == sid  # child teardown kills it
        process_registry.kill_all(sid, source="agent_close")
        assert _wait_exit(loop)
        assert process_registry.poll(work.id)["status"] == "running"
    finally:
        for p in (work, loop):
            process_registry.kill_process(p.id, source="test")


def test_wait_loop_the_child_handed_off_stays_with_the_parent():
    sid = "sa-0-wait02"
    loop = process_registry.spawn_local("while true; do sleep 1; done", task_id=sid, owner_task_id=sid)
    try:
        assert process_registry.transfer_ownership(loop.id, from_owner=sid, to_owner="parent-turn-w",
                                                   to_task_id="parent-turn-w", to_session_key="sess-wait", note="mine")
        entry: dict = {}
        _ChildRun.account_background_processes(_run(sid), entry)
        assert "stopped_wait_loops" not in entry and loop.owner_task_id == "parent-turn-w"
        process_registry.kill_all(sid, source="agent_close")
        assert process_registry.poll(loop.id)["status"] == "running"
    finally:
        process_registry.kill_process(loop.id, source="test")

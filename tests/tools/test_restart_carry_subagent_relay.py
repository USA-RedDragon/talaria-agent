"""gateway.restart_turn_handoff_per_turn: a background subagent waiting (resume_on_exit) on a process that a busy carrier
held back.

Live, the carrier kept the process until its last carried tool call ended; the process ended on the carrier first, so
it was never handed over, the next gateway had no record of it and the woken subagent ran its command again. Now the
carrier relays the process to the next gateway at once: the adopted subagent waits on it there and is woken with its
real exit and output, and the command runs once.
"""

import fcntl
import os

from tests.tools.test_delegate_child_wait import _waiting_child
from tests.tools.test_delegate_child_wait import (  # fixtures too
    _Parent, _call, _clean_state, _completions, _fake_child, seams,
)
from tests.waiting import wait_until
from tools import async_delegation as ad
from tools import delegate_tool_handoff as handoff
import tools.process_registry as pr
import tools.process_registry_restart_handoff as prh
from tools.delegate_tool_registry import _active_subagents, _active_subagents_lock
from tools.process_registry import ProcessRegistry


def _delegation_events(registry, delegation_id) -> list:
    events = []
    while not registry.completion_queue.empty():
        event = registry.completion_queue.get_nowait()
        if isinstance(event, dict) and event.get("type") == "async_delegation" and event.get(
                "delegation_id") == delegation_id:
            events.append(event)
    return events


def test_a_subagent_waiting_on_a_held_process_is_woken_with_its_real_output_on_the_next_gateway(
        seams, monkeypatch, tmp_path):
    monkeypatch.setattr(pr, "_checkpoint_path", lambda _p=tmp_path / "processes.json": _p)
    monkeypatch.setattr(prh, "configured_handoff_backends", lambda: ["device"])
    child = _waiting_child(f"for i in 1 2 3 4; do echo tick$i >> {tmp_path}/runs; echo tick$i; sleep 0.5; done; "
                           "echo zd-sub-done")
    seams(child)
    run_id = _call(_Parent(), "run it and wait")["delegation_id"]
    from hermes_constants import get_hermes_home
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session
    with open_persistence(profile_scope(home=get_hermes_home())) as store:  # what the next gateway rebuilds it from
        seed_session(store, "child-0", "subagent")
        seed_messages(store, "child-0", {"role": "user", "content": "run it and wait"},
                      {"role": "assistant", "content": "waiting for the job"})
    wait_until(lambda: any(r.get("status") == "waiting" for r in _active_subagents.values()), what="waiting")
    session = child.seen["session"]
    session.backend = "device"  # a device command, as live

    # The restart hands the waiting subagent over (0016); the busy carrier relays its process (this patch).
    assert ad.hand_off_for_restart(2.0, 8.0) == 1
    carrier = pr.process_registry
    lock = tmp_path / ".turn-carry.lock"
    fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        assert carrier.relay_to_successor(tmp_path / "relay", lock, ["device"]) == [session.id]

        # The next gateway: its own process registry reattaches the relayed process, then adopts the subagent.
        nxt = ProcessRegistry()
        monkeypatch.setattr(pr, "process_registry", nxt)
        assert nxt.recover_from_checkpoint() == 1
        ad._reset_for_tests()
        with _active_subagents_lock:
            _active_subagents.clear()
        second = _fake_child()
        seams(second)
        assert ad.adopt_handed_off_delegations(handoff._resume_unit) == 1

        # The next gateway delivers the subagent's result (its registry's queue).
        event = wait_until(lambda: _delegation_events(nxt, run_id), timeout=30, what="the woken subagent's result")[0]
        assert session.exited  # it ended on the carrier, which still runs
    finally:
        os.close(fd)
    assert event["status"] == "completed"
    assert len(second.conversations) == 1
    woken = second.conversations[0]["user_message"]
    assert "zd-sub-done" in woken and "exited with code 0" in woken and "no record" not in woken
    assert (tmp_path / "runs").read_text().splitlines() == ["tick1", "tick2", "tick3", "tick4"]  # ran once
    assert nxt.get(session.id).exit_code == 0
    assert all(e.get("type") != "completion" for e in list(carrier.completion_queue.queue))
    assert _completions(run_id) == []  # nothing from the carrier

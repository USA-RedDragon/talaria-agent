"""The per-turn carry hands each background unit over when its own children reached their step boundary, and the next
gateway resumes that unit then, not when the slowest unit of the carry is handed over too.

A subagent waiting on a background process reaches its boundary at once (the carrier stops the wait and its process is
relayed to the next gateway). It was then recorded as handed off, but the next gateway adopted handed-off units only
once the carrier had handed over every unit: a waiting lane sat in neither gateway for the whole carry (seven minutes
on 2026-12-03), so a message to it found no subagent and its process's exit woke nobody.
"""
import threading

from tests.tools.test_restart_carry_subagent_boundary import _unit, ledger
from tests.waiting import wait_until
from tools import async_delegation as ad


def test_a_unit_at_its_boundary_is_resumed_while_another_is_still_carried(ledger):
    fast, _fast_calls, _ = _unit("interrupted", delegation_id="deleg_fast")
    slow, _slow_calls, release = _unit("interrupted", release_on_handoff=False, delegation_id="deleg_slow")
    carried = threading.Thread(target=ad.hand_off_for_restart, args=(0.0, 30.0),
                               kwargs={"boundary_seconds": 30.0}, daemon=True)
    carried.start()
    wait_until(lambda: ad.handed_off_units() == {fast}, what="the fast unit handed over on its own")
    assert slow not in ad.handed_off_units()
    assert ad.pending_handoff_count() == 1

    seen = []

    def make_runner(unit):
        seen.append(unit["delegation_id"])
        return (lambda: {"results": [{"task_index": 0, "status": "completed", "summary": "resumed",
                                      "api_calls": 1, "duration_seconds": 1}]}), None, None, None
    # The next gateway takes the handed-over unit only; the one still carried stays the carrier's.
    assert ad.adopt_handed_off_delegations(make_runner, only=[fast, "deleg_unknown"]) == 1
    assert seen == [fast]
    wait_until(lambda: (ad._records.get(fast) or {}).get("status") not in ("running", "finalizing"),
               what="the resumed unit finished")

    release.set()
    carried.join(10)
    assert ad.adopt_handed_off_delegations(make_runner) == 1  # the rest, once the carry is over
    assert seen == [fast, slow]
    wait_until(lambda: (ad._records.get(slow) or {}).get("status") not in ("running", "finalizing"),
               what="the last unit finished")

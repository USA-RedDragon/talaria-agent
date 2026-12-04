"""The successor resumes the carrier's subagents a few seconds after it started serving, not in the same second.

Right after a takeover every hub client reconnects and re-reads its sessions; resuming a dozen handed-off
subagents in that same second doubled the new gateway's CPU (about 0.9 core for 8 s). Their adoption waits until
``ADOPT_SETTLE_S`` after the watch began; what arrives earlier is kept and adopted together then."""

import types

from gateway import turn_carry


def _remote(started):
    return types.SimpleNamespace(watch_started=started)


def test_adoption_waits_for_the_settle_window():
    remote = _remote(100.0)
    assert not turn_carry._adoption_due(remote, 100.0 + turn_carry.ADOPT_SETTLE_S - 0.1)
    assert turn_carry._adoption_due(remote, 100.0 + turn_carry.ADOPT_SETTLE_S)


def test_the_settle_window_is_a_few_seconds():
    assert 3.0 <= turn_carry.ADOPT_SETTLE_S <= 15.0


def test_a_remote_without_a_start_time_adopts_at_once():
    assert turn_carry._adoption_due(types.SimpleNamespace(), 0.0)

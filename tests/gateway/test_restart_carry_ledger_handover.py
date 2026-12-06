"""A restart carrier hands the lifecycle ledger over with the profile: the next gateway boots while the carrier
still runs (often in another pod), and must not read the carrier's ``running`` claim as an unclean death."""

import asyncio
import os

import pytest

from gateway import turn_boundary, turn_carry, turn_handoff
from gateway.lifecycle_ledger import detect_unclean_exit, get_lifecycle_sentinel_path, record_startup
from tests.gateway.test_restart_carry_device_link import _carry_one, _clean, _end
from tests.gateway.test_restart_turn_carry import _old_runner, _reserve_profile


@pytest.mark.asyncio
async def test_the_ledger_reads_handed_over_before_the_profile_lock_is_free(owner, tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.lifecycle_ledger._handed_over", False)
    record_startup(home=tmp_path)
    phases = []
    from gateway.runtime_ownership import process_ownership
    real_release = process_ownership.release

    def release(home):
        phases.append(get_lifecycle_sentinel_path(tmp_path).read_text())
        return real_release(home)
    monkeypatch.setattr(process_ownership, "release", release)
    _reserve_profile(tmp_path)
    runner = _old_runner(owner)
    row, agent, carry = await _carry_one(owner, tmp_path, runner)

    assert phases and all('"handed_over"' in p for p in phases)  # already stamped when the lock goes
    monkeypatch.setattr("process_identity.persistent_record_pidns_checkable", lambda ns: False)
    monkeypatch.setattr("gateway.runtime_ownership.runtime_lock_held_elsewhere", lambda home: False)
    assert detect_unclean_exit(home=tmp_path) is None  # the next gateway's boot while the carrier still runs
    agent._executing_tools = False
    await _end(owner, row, carry, runner)


def test_a_plain_restart_stop_hands_the_ledger_over_before_the_profile_lock_is_free(tmp_path, monkeypatch):
    """The stopped gateway frees the lock, then runs on (listener relay, os._exit teardown) and stamps its exit
    last: the successor boots in between, in another pod, and must not read ``running`` as an unclean death."""
    from gateway import run_bootstrap

    monkeypatch.setattr("gateway.lifecycle_ledger._handed_over", False)
    record_startup(home=tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    seen = []
    run_bootstrap._release_lock_after_handover(lambda: seen.append(get_lifecycle_sentinel_path(tmp_path).read_text()))

    assert seen and '"handed_over"' in seen[0]
    monkeypatch.setattr("process_identity.persistent_record_pidns_checkable", lambda ns: False)
    monkeypatch.setattr("gateway.runtime_ownership.runtime_lock_held_elsewhere", lambda home: False)
    assert detect_unclean_exit(home=tmp_path) is None

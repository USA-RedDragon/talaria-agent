import asyncio
import threading

import pytest

from hermes_cli.deployment_identity import PodIdentity


@pytest.mark.asyncio
async def test_two_pods_cannot_exchange_one_credential_revision(tmp_path):
    from agent.secret_sources.rotation import CredentialSlot, RotationConflict, open_rotating_credentials

    old = open_rotating_credentials(root=tmp_path, owner=PodIdentity("pod-a", "epoch-a"))
    new = open_rotating_credentials(root=tmp_path, owner=PodIdentity("pod-b", "epoch-b"))
    slot = CredentialSlot("claude", "account-a")
    extra_slot = CredentialSlot("claude", "account-b")
    initial = await old.provision(slot, 0, b"fixture-initial")
    await new.provision(extra_slot, 0, b"fixture-other")
    started, release = threading.Event(), threading.Event()
    calls = []

    def exchange(value):
        assert value == b"fixture-initial"
        calls.append("first")
        started.set()
        assert release.wait(timeout=5)
        return b"fixture-next"

    def duplicate(value):
        calls.append("duplicate")
        return value

    first = asyncio.create_task(old.rotate(slot, initial.version, exchange))
    try:
        assert await asyncio.to_thread(started.wait, 3)
        assert not first.done()
        claimed = await new.read(slot)
        assert claimed.owner == PodIdentity("pod-a", "epoch-a")
        assert claimed.payload is None
        assert (await new.read(extra_slot)).payload == b"fixture-other"
        with pytest.raises(RotationConflict):
            await new.rotate(slot, claimed.version, duplicate)
    finally:
        release.set()
    completed = await first
    with pytest.raises(RotationConflict):
        await new.rotate(slot, initial.version, duplicate)
    assert (await new.read(slot)).payload == b"fixture-next"
    assert completed.owner is None
    assert calls == ["first"]


@pytest.mark.asyncio
async def test_ambiguous_failed_exchange_never_replays_old_payload(tmp_path):
    from agent.secret_sources.rotation import CredentialSlot, RotationConflict, RotationFailed, open_rotating_credentials

    first = open_rotating_credentials(root=tmp_path, owner=PodIdentity("pod-a", "epoch-a"))
    slot = CredentialSlot("claude-code", "fixture-slot")
    current = await first.provision(slot, 0, b"fixture-old")
    assert "fixture-old" not in repr(current)

    def ambiguous(_):
        raise RuntimeError("fixture-diagnostic-must-not-leak")

    with pytest.raises(RotationFailed) as failure:
        await first.rotate(slot, current.version, ambiguous)
    assert "fixture-diagnostic" not in str(failure.value)
    second = open_rotating_credentials(root=tmp_path, owner=PodIdentity("pod-a", "epoch-b"))
    blocked = await second.read(slot)
    assert blocked.payload is None
    assert blocked.owner == PodIdentity("pod-a", "epoch-a")
    with pytest.raises(RotationConflict):
        await second.rotate(slot, blocked.version, ambiguous)
    replaced = await second.provision(slot, blocked.version, b"fixture-reauthenticated")
    assert replaced.payload == b"fixture-reauthenticated"
    assert replaced.owner is None


@pytest.mark.asyncio
async def test_rotation_constructor_and_slot_names_fail_closed(tmp_path):
    from agent.secret_sources.rotation import CredentialSlot, open_rotating_credentials

    with pytest.raises(ValueError, match="unknown"):
        open_rotating_credentials("broken", root=tmp_path)
    source = open_rotating_credentials(root=tmp_path)
    with pytest.raises(ValueError, match="slot"):
        await source.read(CredentialSlot("claude", "../escape"))

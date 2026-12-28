"""gateway.restart_turn_handoff_per_turn: at the release the carrier tells each reattach provider (the device plugin)
where the next gateway's listener accepts, so that the plugin serves the next gateway's device calls over the device
connections the carrier keeps until its processes are handed over. Without it a device command of a turn on the next
gateway waited for a device that stayed connected to the carrier and failed (``pre_tool_call plugin callback timed
out``).
"""

import asyncio
import json
import os
import socket
import threading
from types import SimpleNamespace

import pytest

from gateway import turn_boundary, turn_carry, turn_handoff
from tests.gateway.test_restart_turn_carry import _claimed_turn, _old_runner, _reserve_profile, _until


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(turn_handoff, "_handing_off", False)
    monkeypatch.setattr(turn_boundary, "_resuming", set())
    monkeypatch.setattr(turn_boundary, "_handed_off", set())
    monkeypatch.setattr(turn_carry, "_released", False)
    monkeypatch.setattr(turn_carry, "_api_target", None)
    monkeypatch.setattr(turn_carry, "_carrying", False)

    async def noop(*_a, **_k):
        return None
    for name in ("_stop_cron", "_hand_off_background", "_disconnect_messaging"):
        monkeypatch.setattr(turn_carry, name, noop)
    from gateway.run_shutdown import GatewayShutdownMixin
    monkeypatch.setattr(GatewayShutdownMixin, "_stop_hand_off_processes", staticmethod(noop))


@pytest.mark.asyncio
async def test_sigterm_under_writer_contention_still_stops_and_releases_profile(owner, tmp_path, monkeypatch):
    import signal
    from functools import partial
    from gateway.run_bootstrap import _start_gateway_make_shutdown_signal_handler
    from gateway.run_shutdown import GatewayShutdownMixin
    from tests.fixtures.storage_holder import raw_holder

    ownership = _reserve_profile(tmp_path)
    runner = _old_runner(owner, sigterm_restart_wait=True)
    runner._running = True
    runner._restart_task_started = False
    runner.request_drain_restart = partial(GatewayShutdownMixin.request_drain_restart, runner)
    runner._await_active_work_before_drain_restart = partial(turn_carry.carry_restart, runner)
    stopped = asyncio.Event()
    disconnected = []

    async def stop(**kwargs):
        assert kwargs['restart'] and kwargs['service_restart']
        stopped.set()

    async def hand_off(_runner):
        disconnected.append(True)

    runner.stop = stop
    monkeypatch.setattr(GatewayShutdownMixin, '_stop_hand_off_processes', staticmethod(hand_off))
    holder = raw_holder(owner.persistence)
    monkeypatch.setattr(holder, '_WRITE_PATIENCE_S', 0.05)
    try:
        # The carry write is on a worker. Keep the real writer mutex through its timeout.
        with holder._lock:
            _start_gateway_make_shutdown_signal_handler(runner, [False])(signal.SIGTERM)
            await asyncio.wait_for(runner._restart_task, 2)
        assert stopped.is_set()
        assert not disconnected, 'the device was cut before the carry record committed'
        assert not turn_carry.carrier_alive(tmp_path)
        # Use the bootstrap's actual release after stop, not the carrier's early release.
        from gateway.run_bootstrap import _release_lock_after_handover
        from gateway.status import release_gateway_runtime_lock
        _release_lock_after_handover(release_gateway_runtime_lock)
        assert not ownership.owns(tmp_path)
    finally:
        ownership.release(tmp_path)
        if runner._turn_carry is not None and runner._turn_carry.lock_fd is not None:
            os.close(runner._turn_carry.lock_fd)


@pytest.mark.asyncio
async def test_device_can_connect_while_the_carry_write_is_pending(owner, tmp_path, monkeypatch):
    from gateway.run_api import GatewayRuntimeAPI
    from gateway.run_shutdown import GatewayShutdownMixin
    from starlette.testclient import TestClient
    from starlette.websockets import WebSocket

    runner = _old_runner(owner, restart_wait_plugin_sockets=['device'])
    runner._running = True
    recording = asyncio.Event()
    prepared = False

    async def blocked_record(carry):
        recording.set()
        await asyncio.Event().wait()

    async def prepare(_runner):
        nonlocal prepared
        prepared = True  # device.prepare refuses every later leg until process exit

    async def device(scope, receive, send):
        ws = WebSocket(scope, receive, send)
        await ws.accept()
        if prepared:
            await ws.close(1013, 'gateway handoff in progress')
        else:
            await ws.send_json({'type': 'welcome'})
            await ws.close()

    def connect():
        client = TestClient(GatewayRuntimeAPI(device, runner, None))
        try:
            with client.websocket_connect('/api/plugins/device/ws') as leg:
                return leg.receive_json()
        finally:
            client.close()

    monkeypatch.setattr(turn_carry, '_record', blocked_record)
    monkeypatch.setattr(GatewayShutdownMixin, '_stop_hand_off_processes', staticmethod(prepare))
    task = asyncio.create_task(turn_carry.carry_restart(runner))
    try:
        await asyncio.wait_for(recording.wait(), 2)
        assert await asyncio.wait_for(asyncio.to_thread(connect), 2) == {'type': 'welcome'}
        assert not task.done()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_failed_release_does_not_leave_writers_mirroring_into_a_closed_relay(owner, tmp_path, monkeypatch):
    runner = _old_runner(owner)
    _, live, _ = _claimed_turn(owner, 'failed-release')

    async def fail(carry):
        assert live.event_stream.mirror is not None
        raise OSError('listener failed')

    monkeypatch.setattr(turn_carry, '_release', fail)
    with pytest.raises(OSError, match='listener failed'):
        await turn_carry.carry_restart(runner)
    assert not turn_carry.carrier_alive(tmp_path)
    assert live.event_stream.mirror is None


@pytest.mark.asyncio
@pytest.mark.parametrize("all_ready", [True, False])
async def test_idle_carry_keeps_device_legs_until_all_replacements_open(owner, tmp_path, monkeypatch, all_ready, caplog):
    from gateway.run_shutdown import GatewayShutdownMixin

    caplog.set_level('INFO', logger=turn_carry.__name__)
    ready = set()
    if not all_ready:
        monkeypatch.setattr(turn_carry, 'REPLACEMENT_GRACE_S', 0.5)
    device = _Provider()
    device.replacement_counts = lambda: (len(ready), 3)
    device.replacements_ready = lambda: len(ready) == 3
    _providers(monkeypatch, device=device)
    ownership = _reserve_profile(tmp_path)
    runner = _old_runner(owner, restart_wait_plugin_sockets=['device'])
    monkeypatch.setattr(turn_carry, '_successor_listener', lambda runner: ('127.0.0.1', 9120))
    cuts = []

    async def prepare(_runner):
        cuts.append((ownership.owns(tmp_path), len(ready)))

    monkeypatch.setattr(GatewayShutdownMixin, '_stop_hand_off_processes', staticmethod(prepare))
    task = asyncio.create_task(turn_carry.carry_restart(runner))
    try:
        await _until(lambda: device.targets)
        ready.update([1, 2])
        assert not cuts, f'device legs closed before successor accepted them: {cuts}'
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(task), 0.25)
        assert not cuts
        if all_ready:
            ready.add(3)
        assert await asyncio.wait_for(task, 2)
        assert cuts == [(False, 3 if all_ready else 2)]
        records = [msg for msg in caplog.messages if msg.startswith('Restart: standby wait')]
        assert len(records) == 1
        assert f'acknowledged={len(ready)}/3 grace_expired={not all_ready} elapsed_ms=' in records[0]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        ownership.release(tmp_path)
        if runner._turn_carry and runner._turn_carry.lock_fd is not None:
            os.close(runner._turn_carry.lock_fd)


class _Provider:
    def __init__(self, released=None):
        self.targets = []
        self.released = released

    def carry_released(self, target):
        self.targets.append((target, turn_carry.released()))
        if self.released:
            self.released()


def _providers(monkeypatch, **providers):
    from tools.process_registry import process_registry
    monkeypatch.setattr(process_registry, "_reattach_providers", dict(providers), raising=False)


@pytest.mark.asyncio
async def test_a_blocked_device_probe_cannot_hold_the_loop_or_extend_grace(owner, tmp_path, monkeypatch, caplog):
    from gateway.run_shutdown import GatewayShutdownMixin

    caplog.set_level('INFO', logger=turn_carry.__name__)
    monkeypatch.setattr(turn_carry, 'REPLACEMENT_GRACE_S', 0.3)
    monkeypatch.setattr(turn_carry, '_successor_listener', lambda _runner: ('127.0.0.1', 9120))
    entered, resume, exited = threading.Event(), threading.Event(), threading.Event()
    device = _Provider()

    def check():
        entered.set()
        try:
            return resume.wait(3)
        finally:
            exited.set()

    device.replacements_ready = check
    _providers(monkeypatch, device=device)
    ownership = _reserve_profile(tmp_path)
    runner = _old_runner(owner, restart_wait_plugin_sockets=['device'])
    cuts = asyncio.Event()

    async def prepare(_runner):
        cuts.set()

    monkeypatch.setattr(GatewayShutdownMixin, '_stop_hand_off_processes', staticmethod(prepare))
    carry = asyncio.create_task(turn_carry.carry_restart(runner))
    try:
        await _until(entered.is_set)
        assert not cuts.is_set() and not exited.is_set()
        await asyncio.wait_for(cuts.wait(), 1.5)
        assert not exited.is_set()
        (report,) = [msg for msg in caplog.messages if msg.startswith('Restart: standby wait')]
        assert 'acknowledged=unknown grace_expired=True' in report
        assert await asyncio.wait_for(carry, 2)
    finally:
        resume.set()
        if entered.is_set():
            await _until(exited.is_set)
        carry.cancel()
        await asyncio.gather(carry, return_exceptions=True)
        ownership.release(tmp_path)
        if runner._turn_carry and runner._turn_carry.lock_fd is not None:
            os.close(runner._turn_carry.lock_fd)


async def _carry_one(owner, tmp_path, runner):
    row, _live, agent = _claimed_turn(owner, "cmd")
    agent._executing_tools = True  # a carried foreground device command runs: the carrier keeps the device legs
    carry = asyncio.ensure_future(turn_carry.carry_restart(runner))
    await _until(turn_carry.released)
    return row, agent, carry


async def _end(owner, row, carry, runner):
    from tests.fixtures.legacy_seed import settle_session_input
    settle_session_input(owner.persistence, epoch=owner.epoch, admission_id=row["admission_id"],
                         generation=row["generation"], outcome="completed")
    await asyncio.wait_for(carry, 5.0)
    os.close(runner._turn_carry.lock_fd)


@pytest.mark.asyncio
async def test_device_ack_lost_before_cut_must_be_reconfirmed_within_grace(owner, tmp_path, monkeypatch, caplog):
    from gateway.run_shutdown import GatewayShutdownMixin

    caplog.set_level('INFO', logger=turn_carry.__name__)
    monkeypatch.setattr(turn_carry, '_successor_listener', lambda _runner: ('127.0.0.1', 9120))
    ready, checked_missing = threading.Event(), threading.Event()
    ready.set()
    device = _Provider()

    def check():
        if ready.is_set():
            return True
        checked_missing.set()
        return False

    device.replacements_ready = check
    device.replacement_counts = lambda: (int(ready.is_set()), 1)
    _providers(monkeypatch, device=device)
    ownership = _reserve_profile(tmp_path)
    runner = _old_runner(owner, restart_wait_plugin_sockets=['device'])
    cuts = []

    async def prepare(_runner):
        cuts.append(ready.is_set())

    monkeypatch.setattr(GatewayShutdownMixin, '_stop_hand_off_processes', staticmethod(prepare))
    row, agent, carry = await _carry_one(owner, tmp_path, runner)
    try:
        await _until(lambda: 'acknowledged=1/1 grace_expired=False' in caplog.text)
        assert not cuts
        ready.clear()
        agent._executing_tools = False
        await _until(lambda: checked_missing.is_set() or cuts)
        assert checked_missing.is_set() and not cuts
        ready.set()
        await _until(lambda: cuts)
        assert cuts == [True]
        await _end(owner, row, carry, runner)
        runner._turn_carry.lock_fd = None
    finally:
        carry.cancel()
        await asyncio.gather(carry, return_exceptions=True)
        ownership.release(tmp_path)
        if runner._turn_carry.lock_fd is not None:
            os.close(runner._turn_carry.lock_fd)


@pytest.mark.asyncio
async def test_the_device_plugin_learns_the_standby_listener_at_the_release(owner, tmp_path, monkeypatch):
    import gateway.listener_relay as relay
    from gateway import run_bootstrap
    monkeypatch.setattr(relay, "standby_listener_record",
                        lambda home: {"host": "10.1.2.3", "port": 9120, "netns": "net:[2]"})
    run_bootstrap._write_standby_marker(tmp_path / run_bootstrap.STANDBY_MARKER)
    monkeypatch.setattr(relay, "net_namespace_id", lambda: "net:[1]")
    device, other = _Provider(), object()  # a provider without the hook is left alone
    _providers(monkeypatch, device=device, other=other)
    _reserve_profile(tmp_path)
    runner = _old_runner(owner)
    row, agent, carry = await _carry_one(owner, tmp_path, runner)
    await _until(lambda: device.targets)
    # Once released (the next gateway owns the profile), while the carried turn is still in its tool round.
    assert device.targets == [(("10.1.2.3", 9120), True)]
    assert not runner._turn_carry.processes_handed.is_set()
    agent._executing_tools = False
    await _end(owner, row, carry, runner)
    assert len(device.targets) == 1


@pytest.mark.asyncio
async def test_on_the_same_host_it_is_this_listener_and_a_failing_provider_does_not_stop_the_carry(
        owner, tmp_path, monkeypatch):
    listening = socket.socket()
    listening.bind(("0.0.0.0", 0))
    listening.listen()
    try:
        def boom():
            raise RuntimeError("no route")
        device = _Provider(released=boom)
        _providers(monkeypatch, device=device)
        _reserve_profile(tmp_path)
        runner = _old_runner(owner)
        runner.session_api = SimpleNamespace(socket=listening, api=None, task=SimpleNamespace(done=lambda: True))
        row, agent, carry = await _carry_one(owner, tmp_path, runner)
        await _until(lambda: device.targets)
        from gateway.webapp_listener import dial_host
        assert device.targets == [((dial_host("0.0.0.0"), listening.getsockname()[1]), True)]
        agent._executing_tools = False
        await _end(owner, row, carry, runner)
    finally:
        listening.close()

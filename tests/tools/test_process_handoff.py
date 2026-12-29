"""terminal.process_handoff_backends: background processes survive a graceful gateway restart."""
import json
import os
import subprocess
import tempfile
import time
from types import SimpleNamespace

import pytest

import tools.process_registry as pr
import tools.process_registry_restart_handoff as handoff
from gateway.session_context import _SESSION_ID, _UNSET
from tools.process_registry import ProcessRegistry


class ShellEnv:
    """A non-local backend whose shell runs on this host; ``reachable=False`` answers like a
    device that is reconnecting."""

    def __init__(self, temp_dir):
        self.temp_dir = str(temp_dir)
        self.reachable = True
        self.session_ids = set()

    def get_temp_dir(self):
        return self.temp_dir

    def execute(self, command, cwd="", timeout=10, **_kwargs):
        value = _SESSION_ID.get()
        if value is not _UNSET:
            self.session_ids.add(value)
        if not self.reachable:
            return {"output": "[device alice-pc is not connected, so the command did not run]", "returncode": 255}
        with tempfile.TemporaryFile(dir=self.temp_dir) as out:
            result = subprocess.run(["bash", "-c", command], check=False, stdout=out, stderr=subprocess.STDOUT,
                                    timeout=timeout, cwd=cwd or None, stdin=subprocess.DEVNULL)
            out.seek(0)
            return {"output": out.read().decode(errors="replace"), "returncode": result.returncode}


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "processes.json"
    monkeypatch.setattr(pr, "_checkpoint_path", lambda: path)
    monkeypatch.setattr(pr, "ENV_POLL_INTERVAL_SECONDS", 0.05)
    monkeypatch.setattr(handoff, "configured_handoff_backends", lambda: ["device"])
    return path


def _wait(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def _completions(registry):
    events = []
    while not registry.completion_queue.empty():
        event = registry.completion_queue.get_nowait()
        if event.get("type") == "completion":
            events.append(event)
    return events


def _spawn(registry, env, command):
    session = registry.spawn_via_env(env, command, task_id="t1", session_key="agent:main:webapp:dm:1",
                                     backend="device")
    session.notify_on_complete = True
    session.parent_session_id = "sess-1"
    session.watcher_platform = "webapp"
    session.watcher_chat_id = "chat-1"
    session.watcher_interval = 5
    registry._write_checkpoint()
    return session


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def test_backends_default_to_none(monkeypatch):
    monkeypatch.setattr("tools.process_registry_wait_policy._effective_config", dict)
    assert handoff.configured_handoff_backends() == []
    monkeypatch.setattr("tools.process_registry_wait_policy._effective_config",
                        lambda: {"terminal": {"process_handoff_backends": ["device", "local", " "]}})
    assert handoff.configured_handoff_backends() == ["device"]


@pytest.mark.platforms("linux")
def test_env_process_runs_on_and_reports_through_the_next_gateway(tmp_path, checkpoint, monkeypatch):
    env = ShellEnv(tmp_path)
    old = ProcessRegistry()
    session = _spawn(old, env, "printf 'first\\n'; sleep 1.5; printf 'second\\n'; exit 3")
    assert _wait(lambda: "first" in session.output_buffer)

    assert old.hand_off_for_restart(["device"]) == 1
    assert session.handed_off and not session.exited
    assert old.kill_all(source="gateway_shutdown") == 0
    assert old.kill_process(session.id)["status"] == "handed_off"
    host_pid = int(open(session.env_files[1]).read())
    assert _pid_alive(host_pid)
    entry = json.loads(checkpoint.read_text())[0]
    assert entry["session_id"] == session.id
    assert entry["reattach"]["kind"] == "env"
    assert entry["reattach"]["offset"] == len("first\n")
    assert entry["reattach"]["output_tail"] == "first\n"

    new = ProcessRegistry()
    monkeypatch.setattr(handoff, "_environment_for", lambda backend, s: env)
    assert new.recover_from_checkpoint() == 1
    resumed = new.get(session.id)
    assert resumed is not None and resumed.started_at == session.started_at
    assert [w["session_id"] for w in new.pending_watchers] == [session.id]
    assert resumed._completion_event.wait(10)
    (event,) = _completions(new)
    assert event["session_id"] == session.id
    assert event["started_at"] == session.started_at
    assert event["exit_code"] == 3
    assert event["output"].count("first") == 1 and event["output"].count("second") == 1
    assert env.session_ids == {"sess-1"}
    time.sleep(0.3)
    assert _completions(old) == []
    assert not session.exited


@pytest.mark.platforms("linux")
def test_without_backends_nothing_is_handed_off(tmp_path, checkpoint):
    env = ShellEnv(tmp_path)
    registry = ProcessRegistry()
    session = _spawn(registry, env, "sleep 30")
    assert registry.hand_off_for_restart([]) == 0
    assert registry.hand_off_for_restart(["docker"]) == 0
    assert not session.handed_off
    assert registry.kill_all(source="gateway_shutdown") == 1
    assert session.exited


@pytest.mark.platforms("linux")
def test_unreachable_backend_is_not_an_exit(tmp_path, checkpoint, monkeypatch):
    env = ShellEnv(tmp_path)
    registry = ProcessRegistry()
    session = _spawn(registry, env, "sleep 0.5; exit 7")
    env.reachable = False
    time.sleep(1.0)
    assert not session.exited
    env.reachable = True
    assert _wait(lambda: session.exited)
    assert session.exit_code == 7


@pytest.mark.platforms("linux")
def test_backend_unreachable_past_the_cap_is_lost(tmp_path, checkpoint, monkeypatch):
    monkeypatch.setattr(pr, "ENV_UNREACHABLE_LOST_SECONDS", 0.3)
    env = ShellEnv(tmp_path)
    registry = ProcessRegistry()
    session = _spawn(registry, env, "sleep 30")
    env.reachable = False
    assert _wait(lambda: session.exited)
    assert session.completion_reason == "lost"


class PipeProvider:
    def __init__(self, command):
        self.command = command
        self.calls = []

    def prepare(self):
        self.calls.append("prepare")

    def detach(self, session):
        self.calls.append("detach")
        return {"token": "abc"} if session.backend == "fake" else None

    def commit(self):
        self.calls.append("commit")

    def reattach(self, state):
        self.calls.append(("reattach", state["token"]))
        return subprocess.Popen(["bash", "-c", self.command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, text=True)


@pytest.mark.platforms("linux")
def test_provider_process_is_reattached_by_the_next_gateway(checkpoint):
    old = ProcessRegistry()
    provider = PipeProvider("printf 'later\\n'; exit 4")
    old.register_reattach_provider("fake", provider)
    proc = subprocess.Popen(["bash", "-c", "printf 'early\\n'; sleep 0.5"], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True)
    session = old.adopt_local(proc, command="build", cwd=None, task_id="t1", notify_on_complete=True)
    session.backend = "fake"
    assert _wait(lambda: "early" in session.output_buffer)

    assert old.hand_off_for_restart(["fake"]) == 1
    assert provider.calls == ["prepare", "detach", "commit"]
    proc.wait(5)
    time.sleep(0.3)
    assert _completions(old) == [] and not session.exited

    new = ProcessRegistry()
    new.register_reattach_provider("fake", provider)
    assert new.recover_from_checkpoint() == 1
    resumed = new.get(session.id)
    assert resumed._completion_event.wait(10)
    (event,) = _completions(new)
    assert event["exit_code"] == 4
    assert event["output"].index("early") < event["output"].index("later")


@pytest.mark.platforms("linux")
def test_handed_off_process_without_a_provider_is_reported_lost(checkpoint):
    started = time.time() - 60
    checkpoint.write_text(json.dumps([{
        "session_id": "proc_handed000001", "command": "build", "pid": None, "pid_scope": "sandbox",
        "started_at": started, "task_id": "t1", "notify_on_complete": True, "watcher_interval": 5,
        "watcher_platform": "webapp", "watcher_chat_id": "chat-1",
        "reattach": {"kind": "gone", "output_tail": "partial\n", "total_output_chars": 8},
    }]))
    registry = ProcessRegistry()
    assert registry.recover_from_checkpoint() == 0
    (event,) = _completions(registry)
    assert event["session_id"] == "proc_handed000001"
    assert event["completion_reason"] == "lost"
    assert event["started_at"] == started
    assert "partial" in event["output"]
    assert [w["session_id"] for w in registry.pending_watchers] == ["proc_handed000001"]
    assert json.loads(checkpoint.read_text()) == []


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
@pytest.mark.parametrize("writable", [True, False])
async def test_failed_successor_leaves_incoming_relay_for_retry(tmp_path, checkpoint, monkeypatch, writable):
    import fcntl
    from unittest.mock import AsyncMock, Mock

    from gateway.run import GatewayRunner

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    carrier, failed, retry = ProcessRegistry(), ProcessRegistry(), ProcessRegistry()
    session = pr.ProcessSession(id="proc_retry", command="job", backend="device", notify_on_complete=True,
                                watcher_interval=5, parent_session_id="owner", session_key="chat")
    carrier._running[session.id] = session
    monkeypatch.setattr(pr, "process_registry", failed)
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._restart_requested = False
    runner._start_flush_runtime_status = AsyncMock()
    failed.kill_process = Mock(return_value={"status": "killed"})

    async def boot():
        if not writable:
            runner._start_register_plugins_relay_hooks = Mock()
            runner._start_relay_provision_retry = Mock()
            runner._subscribe_plugin_rewire = Mock()
            runner.hooks = Mock()
            runner._recover_secondary_process_checkpoints = lambda registry: 0
            await runner._start_recover_previous_run()
            pytest.fail("accepted work without a writable checkpoint")
        assert failed.recover_from_checkpoint() == 1
        runner._running = True
        raise OSError(28, "native recovery failed")

    runner._start_impl = boot
    with (tmp_path / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert carrier.relay_to_successor(tmp_path / "relay", lock.name, ["device"]) == [session.id]
        try:
            with monkeypatch.context() as boot_patch:
                write = Mock(side_effect=OSError(28, "checkpoint full"))
                if not writable:
                    boot_patch.setattr("utils.atomic_json_write", write)
                with pytest.raises(OSError, match="native recovery failed" if writable else "checkpoint full"):
                    await runner.start()
                await runner._stop_hand_off_processes()
                assert failed.kill_all(source="gateway_shutdown") == 0
                failed.kill_process.assert_not_called()
                if not writable:
                    assert write.call_args.args[0] == checkpoint
            assert retry.recover_from_checkpoint() == 1
            assert retry.pending_watchers[0]["parent_session_id"] == "owner"
            carrier._ingest_output(session, "done")
        finally:
            carrier._finish_exited(session, 0)
        assert retry.get(session.id)._completion_event.wait(5)
        (event,) = _completions(retry)
        assert event["exit_code"] == 0 and event["output"] == "done"
        assert not _completions(failed) and not _completions(carrier)


@pytest.mark.asyncio
async def test_gateway_hands_off_only_on_a_restart(monkeypatch):
    from gateway.run_shutdown import GatewayShutdownMixin
    calls = []
    monkeypatch.setattr(handoff, "configured_handoff_backends", lambda: ["device"])
    monkeypatch.setattr(pr.process_registry, "hand_off_for_restart", lambda backends: calls.append(backends))

    await GatewayShutdownMixin._stop_hand_off_processes(SimpleNamespace(_restart_requested=False))
    assert calls == []
    await GatewayShutdownMixin._stop_hand_off_processes(SimpleNamespace(_restart_requested=True))
    assert calls == [["device"]]
    monkeypatch.setattr(handoff, "configured_handoff_backends", list)
    await GatewayShutdownMixin._stop_hand_off_processes(SimpleNamespace(_restart_requested=True))
    assert calls == [["device"]]


@pytest.mark.platforms("linux")
def test_other_backends_still_read_error_text_as_an_exit(tmp_path, checkpoint, monkeypatch):
    monkeypatch.setattr(handoff, "configured_handoff_backends", list)
    env = ShellEnv(tmp_path)
    registry = ProcessRegistry()
    session = _spawn(registry, env, "sleep 30")
    env.reachable = False
    assert _wait(lambda: session.exited)
    assert session.exit_code == -1
    registry.kill_all(source="gateway_shutdown")


@pytest.mark.platforms("linux")
def test_reattached_session_does_not_exit_while_its_device_is_away(tmp_path, checkpoint, monkeypatch):
    env = ShellEnv(tmp_path)
    old = ProcessRegistry()
    session = _spawn(old, env, "printf 'first\\n'; sleep 1.5; exit 5")
    assert _wait(lambda: "first" in session.output_buffer)
    old.hand_off_for_restart(["device"])
    files = list(session.env_files)

    class Elsewhere(ShellEnv):
        """Commands land where the handed-over files are missing (the device has not reconnected)."""
        def execute(self, command, **kwargs):
            if self.reachable:
                for path in files:
                    command = command.replace(path, path + ".absent")
            return super().execute(command, **kwargs)

    away = Elsewhere(tmp_path)
    monkeypatch.setattr(handoff, "_environment_for", lambda backend, s: away)
    new = ProcessRegistry()
    assert new.recover_from_checkpoint() == 1
    resumed = new.get(session.id)
    time.sleep(0.5)
    assert not resumed.exited and resumed.output_buffer == "first\n"
    assert resumed._heartbeat_total_at_last == resumed.total_output_chars
    files.clear()
    assert resumed._completion_event.wait(10)
    assert resumed.exit_code == 5


def test_another_writer_keeps_handed_off_entries(checkpoint):
    checkpoint.write_text(json.dumps([{"session_id": "proc_handed000002", "command": "x", "pid": None,
                                       "started_at": 1.0, "reattach": {"kind": "env"}}]))
    ProcessRegistry()._write_checkpoint()
    assert [e["session_id"] for e in json.loads(checkpoint.read_text())] == ["proc_handed000002"]


@pytest.mark.platforms("linux")
def test_handoff_stops_env_pollers_before_providers_prepare(tmp_path, checkpoint, monkeypatch):
    monkeypatch.setattr(pr, "ENV_POLL_INTERVAL_SECONDS", 2)
    env = ShellEnv(tmp_path)
    registry = ProcessRegistry()
    session = _spawn(registry, env, "sleep 30")
    order = []

    class Recorder:
        def prepare(self):
            order.append(("prepare", session._reader_thread.is_alive()))

        def detach(self, _session):
            return None

    registry.register_reattach_provider("device", Recorder())
    time.sleep(0.2)
    started = time.monotonic()
    assert registry.hand_off_for_restart(["device"]) == 1
    assert time.monotonic() - started < 1.5
    assert order == [("prepare", False)]


@pytest.mark.platforms("linux")
def test_handoff_does_not_wait_out_a_poller_stuck_in_a_probe(tmp_path, checkpoint):
    # A poller inside a probe of a backend that answers slowly (a device mid-restart) used to hold the handoff for
    # the whole 20 s join, with the old gateway's request listener holding every request meanwhile. Nothing needs
    # that wait: the handed-off flag is set under the session lock, and a poller that comes back reads it.
    import threading
    release = threading.Event()

    class SlowEnv(ShellEnv):
        probing = threading.Event()

        def execute(self, command, cwd="", timeout=10, **kwargs):
            if "sleep 30" not in command and self.armed:
                self.probing.set()
                release.wait(30)
            return super().execute(command, cwd=cwd, timeout=timeout, **kwargs)

    env = SlowEnv(tmp_path)
    env.armed = False
    registry = ProcessRegistry()
    session = _spawn(registry, env, "sleep 30")
    env.armed = True
    assert SlowEnv.probing.wait(5), "the poller never probed"
    started = time.monotonic()
    try:
        assert registry.hand_off_for_restart(["device"]) == 1
        assert time.monotonic() - started < 6
        assert session.handed_off
    finally:
        release.set()
        session._reader_thread.join(15)

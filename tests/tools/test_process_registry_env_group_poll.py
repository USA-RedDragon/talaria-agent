"""Background processes of one backend are polled together: one exec per tick, no thread per process."""

import queue
import shlex
import subprocess
import tempfile
import threading
import time

import pytest

import tools.process_registry as pr
from tools.process_registry import ProcessRegistry

COUNT = 60


@pytest.fixture()
def registry(monkeypatch):
    monkeypatch.setattr("hermes_cli.process_identity._update_supervised_pgids", lambda verb, pgids: None)
    monkeypatch.setattr(pr, "ENV_POLL_INTERVAL_SECONDS", 0.2)
    return ProcessRegistry()


class ShellDevice:
    """A fake device backend: each execute() is one bash run on this host, like one device exec."""

    def __init__(self, temp_dir, key="device-1"):
        self.temp_dir = str(temp_dir)
        self.key = key
        self.polls = 0
        self.poll_seconds = []
        self.lock = threading.Lock()

    def get_temp_dir(self):
        return self.temp_dir

    def poll_group_key(self):
        return self.key

    def execute(self, command, cwd="", timeout=None, **kwargs):
        poll = "nohup" not in command
        if poll:
            with self.lock:
                self.polls += 1
        t0 = time.monotonic()
        with tempfile.TemporaryFile(mode="w+") as out:
            done = subprocess.run(["bash", "-s"], input=command, stdout=out, stderr=subprocess.STDOUT, text=True,
                                  timeout=30, cwd=cwd or self.temp_dir, start_new_session=True, check=False)
            out.seek(0)
            result = {"output": out.read(), "returncode": done.returncode}
        if poll:
            with self.lock:
                self.poll_seconds.append(time.monotonic() - t0)
        return result


def _spawn_all(registry, env, count, seconds):
    sessions = []
    for i in range(count):
        command = f"sleep {seconds}; printf 'line-{i}\\n'; printf 'tail-{i}'; exit {i % 7}"
        session = registry.spawn_via_env(env, command, task_id="t1", backend="fake")
        session.notify_on_complete |= i % 2 == 0
        if i == 7:
            session.watch_patterns = ["line-7"]
        sessions.append(session)
    return sessions


def _wait_all(sessions, timeout):
    deadline = time.monotonic() + timeout
    for session in sessions:
        assert session._completion_event.wait(max(0.0, deadline - time.monotonic())), session.id


def _drain(q):
    items = []
    while True:
        try:
            items.append(q.get_nowait())
        except queue.Empty:
            return items


def test_push_replaces_probes_and_resumes_from_last_offset_on_loss(registry, tmp_path, monkeypatch):
    from tests.waiting import wait_until
    from tools.process_registry_env_log import LogDelta

    opened = threading.Event()
    closed = threading.Event()
    consumed = threading.Event()
    pending = queue.SimpleQueue()

    class Watch:
        def read(self):
            while not pending.empty():
                reply = pending.get()
                if reply is None:
                    raise EOFError
                yield reply
                consumed.set()

        def close(self):
            closed.set()

    class Device(ShellDevice):
        def open_process_watch(self, files, offset, wake):
            self.wake = wake
            self.offset = offset
            opened.set()
            return Watch()

    env = Device(tmp_path)
    monkeypatch.setattr(pr, "ENV_POLL_INTERVAL_SECONDS", 0.05)
    session = registry.spawn_via_env(env, "printf 'héllo'; exit 6", backend="fake")
    assert opened.wait(2)
    assert env.offset == 0
    pending.put(LogDelta(3, 0, None, "hé"))
    env.wake()
    assert consumed.wait(2)
    assert not session._completion_event.wait(0.2)
    assert session.output_buffer == "hé"
    def wrapper_exited():
        import os
        try:
            os.kill(session.pid, 0)
        except ProcessLookupError:
            return True
        return False

    wait_until(wrapper_exited, timeout=5, what="shell wrapper exit before watch loss")
    assert env.polls == 0
    pending.put(None)
    env.wake()
    assert closed.wait(2)
    _wait_all([session], 5)
    assert env.polls == 1
    assert (session.output_buffer, session.env_offset, session.exit_code) == ("héllo", 6, 6)


def test_sixty_processes_on_one_backend_cost_one_exec_per_tick_and_no_thread_each(registry, tmp_path, monkeypatch):
    env = ShellDevice(tmp_path)
    started = []
    original_start = threading.Thread.start

    def counting_start(thread):
        started.append(thread.name)
        return original_start(thread)

    monkeypatch.setattr(threading.Thread, "start", counting_start)
    join_group = registry._join_env_group

    def join_at_base_cadence(session, env, files):
        session.notify_on_complete = True
        join_group(session, env, files)

    monkeypatch.setattr(registry, "_join_env_group", join_at_base_cadence)
    t0 = time.monotonic()
    sessions = _spawn_all(registry, env, COUNT, 1.5)
    spawned = time.monotonic()
    _wait_all(sessions, 150)
    elapsed = time.monotonic() - t0
    assert time.monotonic() - spawned < 10, time.monotonic() - spawned
    ticks = elapsed / pr.ENV_POLL_INTERVAL_SECONDS
    poller_threads = [n for n in started if n.startswith("proc-poll")]
    assert len(poller_threads) <= 8, poller_threads[:10]
    assert env.polls <= ticks + 4, (env.polls, ticks)
    assert sorted(env.poll_seconds)[len(env.poll_seconds) // 2] < 0.5, sorted(env.poll_seconds)
    assert all(s.exit_code == i % 7 for i, s in enumerate(sessions))
    assert all(s.output_buffer == f"line-{i}\ntail-{i}" for i, s in enumerate(sessions))


def test_group_polling_keeps_output_exit_codes_notifications_and_watch_hits(registry, tmp_path):
    env = ShellDevice(tmp_path)
    sessions = _spawn_all(registry, env, 12, 0.6)
    _wait_all(sessions, 60)
    for i, session in enumerate(sessions):
        assert session.exit_code == i % 7, (i, session.exit_code)
        assert session.output_buffer == f"line-{i}\ntail-{i}", (i, session.output_buffer)
        assert session.completion_reason == "exited"
    events = _drain(registry.completion_queue)
    completions = sorted(e["session_id"] for e in events if e.get("type") == "completion")
    assert completions == sorted(s.id for i, s in enumerate(sessions) if i % 2 == 0)
    assert any(e.get("type") == "watch_match" and e["session_id"] == sessions[7].id for e in events), events


def test_backends_with_different_group_keys_are_never_polled_together(registry, tmp_path):
    first = ShellDevice(tmp_path / "a", key="a")
    second = ShellDevice(tmp_path / "b", key="b")
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    seen = []
    for env in (first, second):
        real = env.execute

        def execute(command, _real=real, _env=env, **kw):
            if "nohup" not in command:
                seen.append((_env.key, command))
            return _real(command, **kw)
        env.execute = execute
    sessions = [registry.spawn_via_env(env, f"sleep 0.4; echo {env.key}", task_id="t1", backend="fake")
                for env in (first, second) for _ in range(3)]
    _wait_all(sessions, 30)
    assert {key for key, _ in seen} == {first.key, second.key}
    for key, command in seen:
        other = second if key == first.key else first
        assert f"{other.temp_dir}/" not in command
    assert [s.output_buffer for s in sessions] == ["a\n"] * 3 + ["b\n"] * 3


def test_a_kill_settles_a_grouped_process_and_its_siblings_keep_running(registry, tmp_path):
    env = ShellDevice(tmp_path)
    sessions = [registry.spawn_via_env(env, "sleep 30", task_id="t1", backend="fake") for _ in range(3)]
    time.sleep(0.5)
    result = registry.kill_process(sessions[0].id)
    assert result.get("status") in ("killed", "already_exited"), result
    assert sessions[0].exited
    assert not sessions[1].exited and not sessions[2].exited
    for session in sessions[1:]:
        registry.kill_process(session.id)
    _wait_all(sessions, 30)


def test_a_waiter_wakes_a_backed_off_group_at_once(registry, tmp_path, monkeypatch):
    monkeypatch.setattr(pr, "ENV_POLL_MAX_INTERVAL_SECONDS", 30)
    env = ShellDevice(tmp_path)
    flag = tmp_path / "go"
    session = registry.spawn_via_env(
        env, f"while [ ! -e {shlex.quote(str(flag))} ]; do sleep 0.05; done; echo done", task_id="t1", backend="fake")
    sibling = registry.spawn_via_env(env, "sleep 30", task_id="t1", backend="fake")
    time.sleep(3)
    assert session._poll_backed_off
    flag.touch()
    time.sleep(0.3)
    t0 = time.monotonic()
    assert session._completion_event.wait(10)
    assert time.monotonic() - t0 < 1.5
    registry.kill_process(sibling.id)

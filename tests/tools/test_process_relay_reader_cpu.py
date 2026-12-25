"""The next gateway reads the processes a carrier relays to it. One thread per relayed process polled its files ten
times a second (61 threads in the t174 roll, 44 s of CPU over the carry); one reader now serves every relayed
process, checks each carrier lock once a second and reads a file only when it grew."""
import fcntl
import os
import threading
import time

import pytest

from tools import process_registry_relay as relay
from tools.process_registry import ProcessRegistry, ProcessSession

N = 60


def _relayed(tmp_path, n):
    directory = tmp_path / "relay"
    directory.mkdir()
    lock = tmp_path / ".turn-carry.lock"
    fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)
    registry = ProcessRegistry()
    registry._write_checkpoint = lambda: None
    shown = []
    registry.on_output = lambda session, chunk: shown.append((session.id, chunk))
    sessions = []
    for i in range(n):
        session = ProcessSession(id=f"proc_{i:03d}", command="sleep 600", task_id="t", session_key="k")
        (directory / f"{session.id}.out").touch()
        assert registry._reattach_relay_session(session, {"dir": str(directory), "lock": str(lock)})
        sessions.append(session)
    return registry, sessions, directory, fd, shown


def _reader_cpu():
    from gateway.cpu_sampler import _thread_clock
    return sum(_thread_clock(t.native_id) or 0.0 for t in threading.enumerate() if t.name.startswith("proc-relay"))


@pytest.mark.platforms("linux")
def test_sixty_relayed_processes_are_read_by_one_cheap_reader(tmp_path):
    _registry, sessions, directory, fd, shown = _relayed(tmp_path, N)
    try:
        time.sleep(0.5)
        readers = [t for t in threading.enumerate() if t.name.startswith("proc-relay")]
        before, started = _reader_cpu(), time.monotonic()
        time.sleep(3.0)
        used, spent = _reader_cpu() - before, time.monotonic() - started
        print(f"relayed={N} reader_threads={len(readers)} reader_cpu={used / spent:.4f} core")
        assert len(readers) <= 2, len(readers)
        assert used / spent <= 0.02, used / spent
        with open(directory / "proc_007.out", "a") as fh:
            fh.write("hello from the carrier\n")
        deadline = time.monotonic() + 5
        while not shown and time.monotonic() < deadline:
            time.sleep(0.02)
        assert shown == [("proc_007", "hello from the carrier\n")]
        (directory / "proc_007.exit").write_text('{"exit_code": 0, "completion_reason": "exited"}')
        assert sessions[7]._completion_event.wait(5) and sessions[7].exit_code == 0
        assert not (directory / "proc_007.out").exists()
        assert not any(s._completion_event.is_set() for i, s in enumerate(sessions) if i != 7)
    finally:
        os.close(fd)
    assert all(s._completion_event.wait(10) for s in sessions)
    assert sorted({s.completion_reason for i, s in enumerate(sessions) if i != 7}) == ["lost"]


@pytest.mark.platforms("linux")
def test_output_written_just_before_the_exit_is_read_before_the_exit_is_reported(tmp_path):
    _registry, sessions, directory, fd, shown = _relayed(tmp_path, 3)
    try:
        with open(directory / "proc_001.out", "a") as fh:
            fh.write("last words\u00e9")
        (directory / "proc_001.exit").write_text('{"exit_code": 3, "completion_reason": "exited"}')
        assert sessions[1]._completion_event.wait(5)
        assert sessions[1].exit_code == 3 and ("proc_001", "last words\u00e9") in shown
    finally:
        os.close(fd)
        for s in sessions:
            s._completion_event.wait(10)
    assert relay.RELAY_KIND == "carry"

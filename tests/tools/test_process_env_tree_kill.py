"""A sandbox background process (spawn_via_env) is stopped with its descendants. The recorded PID is the
wrapper subshell and the command runs in a child of it under nohup, so killing the PID alone left the command
running while the registry reported it killed."""

import os
import subprocess
import tempfile
import time

import pytest

from tools.process_registry import ProcessRegistry


class _ShellEnv:
    """A non-local backend stand-in that runs each command in a fresh bash, as a sandbox does."""

    def __init__(self, tmp):
        self.tmp = str(tmp)

    def get_temp_dir(self):
        return self.tmp

    def execute(self, command, cwd="", timeout=10, **_kwargs):
        with tempfile.TemporaryFile(mode="w+") as out:
            code = subprocess.run(["bash", "-c", command], check=False, cwd=cwd or self.tmp, stdout=out, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL, timeout=timeout, start_new_session=True).returncode
            out.seek(0)
            return {"output": out.read(), "returncode": code}


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split()[2] != "Z"
    except OSError:
        return True


@pytest.mark.skipif(not os.path.exists("/proc"), reason="needs /proc")
def test_kill_stops_the_command_not_only_the_wrapper(tmp_path):
    registry = ProcessRegistry()
    env = _ShellEnv(tmp_path)
    marker = tmp_path / "cmd.pid"
    session = registry.spawn_via_env(env, f"echo $$ > {marker}; exec sleep 60", cwd=str(tmp_path))
    deadline = time.time() + 10
    while not marker.exists() and time.time() < deadline:
        time.sleep(0.05)
    command_pid = int(marker.read_text())
    try:
        assert _alive(command_pid)
        registry.kill_process(session.id)
        deadline = time.time() + 10
        while _alive(command_pid) and time.time() < deadline:
            time.sleep(0.05)
        assert not _alive(command_pid)
    finally:
        try:
            os.kill(command_pid, 9)
        except ProcessLookupError:
            pass

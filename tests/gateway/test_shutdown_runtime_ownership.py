"""Exit-state persistence is not the end of canonical writer lifetime."""
import asyncio
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize('change', [None, {'pid': -1}, {'pidns': '202'}, {'start_time': 1001},
                                    {'pidns': None}, {'start_time': None}, 'partial'])
def test_exit_only_removes_own_pid_record(tmp_path, monkeypatch, change):
    """A late atexit may see the next pod's same numeric PID on the shared volume."""
    from gateway import status

    path = tmp_path / 'gateway.pid'
    monkeypatch.setattr(status, '_get_pid_path', lambda: path)
    monkeypatch.setattr('process_identity.pid_namespace_id', lambda: '101')
    monkeypatch.setattr(status, '_get_process_start_time', lambda pid: 1000)
    status.write_pid_file()
    if change == 'partial':
        path.write_text('{')  # successor has created the file but not finished writing
    elif change:
        path.write_text(json.dumps({**json.loads(path.read_text()), **change}))
    status.remove_pid_file()
    assert path.exists() == (change is not None)


@pytest.mark.platforms("linux")
@pytest.mark.parametrize('timed_out', [False, True])
def test_exit_state_keeps_runtime_reserved_until_final_cleanup(tmp_path, monkeypatch, timed_out):
    from gateway import run
    from gateway.run_shutdown import GatewayShutdownMixin
    from gateway.status import acquire_gateway_runtime_lock, release_gateway_runtime_lock, write_pid_file, remove_pid_file

    home = tmp_path / 'runtime'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.setattr(run, '_hermes_home', home)
    states = []
    runner = SimpleNamespace(
        _restart_requested=False, _exit_reason=None, _restart_command_source=None,
        _restart_via_service=False, _restart_detached=False, _draining=True,
        _update_runtime_status=lambda *args: states.append(args),
    )
    ctx = SimpleNamespace(timed_out=timed_out, active_agents={}, elapsed=lambda: 0)
    probe = '''
from gateway.status import acquire_gateway_runtime_lock, release_gateway_runtime_lock
claimed = acquire_gateway_runtime_lock()
print('CLAIMED', claimed)
if claimed:
    release_gateway_runtime_lock()
'''

    def contender():
        result = subprocess.run(
            [sys.executable, '-c', probe], cwd=os.getcwd(), env=os.environ.copy(),
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15, check=False
        )
        assert result.returncode == 0, result.stderr
        return result.stdout.strip()

    assert acquire_gateway_runtime_lock()
    write_pid_file()
    try:
        assert contender() == 'CLAIMED False'
        # Async since main's launchd-budgeted status flush; ownership semantics are unchanged.
        asyncio.run(GatewayShutdownMixin._stop_persist_exit_state(runner, ctx))
        assert contender() == 'CLAIMED False', 'exit-state phase released ownership before writer drain'
        assert (home / 'gateway.pid').exists()
        assert (home / '.clean_shutdown').exists() is not timed_out
        assert states == [('stopped', None)]
    finally:
        remove_pid_file()
        release_gateway_runtime_lock()
    assert contender() == 'CLAIMED True'

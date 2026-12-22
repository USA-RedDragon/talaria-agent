import os
import sys

import pytest


def test_pid_file_moves_without_moving_the_ownership_lock(tmp_path, monkeypatch):
    from gateway import status

    home, scratch = tmp_path / "home", tmp_path / "scratch"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_SCRATCH_ROOT", str(scratch))
    monkeypatch.setattr(status, "_build_pid_record", lambda: {"pid": os.getpid()})
    status.write_pid_file()
    assert not (home / "gateway.pid").exists()
    assert status._read_pid_record() == {"pid": os.getpid()}
    assert (scratch / "gateway.pid").is_file()
    assert status._get_gateway_lock_path() == home / "gateway.lock"
    assert status._get_gateway_lock_path(home / "gateway.pid") == home / "gateway.lock"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX socket only")
def test_gateway_control_socket_is_discovered_in_scratch(tmp_path, monkeypatch):
    import socket

    from gateway import control_socket
    from hermes_cli import gateway_runtime_discovery

    home, scratch = tmp_path / "home", tmp_path / "scratch"
    home.mkdir(mode=0o700)
    scratch.mkdir(mode=0o700)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_SCRATCH_ROOT", str(scratch))
    monkeypatch.setattr(control_socket, "_MAX_UNIX_PATH", 1000)
    path, pointer = control_socket.resolve_server_socket_path(home)
    assert pointer is None
    assert path == scratch / "gateway.sock"
    if len(os.fsencode(path)) > 100:
        monkeypatch.chdir(scratch)
        addr = path.name
    else:
        addr = str(path)
    with socket.socket(socket.AF_UNIX) as sock:
        sock.bind(addr)
        path.chmod(0o600)
        assert control_socket.resolve_client_socket_path(home) == path
        assert gateway_runtime_discovery._socket_path(home) == path
    assert not list(home.iterdir())


def test_long_scratch_paths_never_fall_back_outside_mount(tmp_path, monkeypatch):
    import errno

    from gateway import control_socket

    home = tmp_path / "home"
    root = tmp_path / ("a" * 100)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_SCRATCH_ROOT", str(root))
    with pytest.raises(OSError, match="HERMES_SCRATCH_ROOT") as exc:
        control_socket.resolve_server_socket_path(home / "profiles" / "custom")
    assert exc.value.errno == errno.ENAMETOOLONG
    assert not root.exists()


def test_spawn_ledger_starts_in_empty_scratch(tmp_path, monkeypatch):
    import json

    from hermes_cli import process_identity

    home, scratch = tmp_path / "home", tmp_path / "scratch"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_SCRATCH_ROOT", str(scratch))
    assert process_identity.register_self("scratch-test", project_root=tmp_path)
    records = json.loads((scratch / "spawn-ledger.json").read_text())
    assert records[0]["pid"] == os.getpid()
    assert (scratch / "spawn-ledger.json.lock").is_file()
    assert not list(home.iterdir())

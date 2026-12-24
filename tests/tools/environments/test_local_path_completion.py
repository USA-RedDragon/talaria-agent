"""Terminal-subshell PATH completion in ``tools/environments/local.py``.

A backend started by a non-interactive SSH session, systemd or a GUI launcher
inherits a PATH without ``~/.local/bin`` (only the login shell adds it), so CLIs
installed there were ``command not found`` from the terminal tool (#111778).
"""

import json
import os

import pytest

from tools.environments import local as local_mod
from tools.environments.local import _append_missing_sane_path_entries, _make_run_env

pytestmark = pytest.mark.platforms("posix")  # POSIX PATH completion only


def test_existing_user_local_bin_appended_after_inherited_entries(monkeypatch, tmp_path):
    local_bin = tmp_path / ".local" / "bin"
    local_bin.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setattr(local_mod, "_git_bash_bin_dirs", list)
    monkeypatch.setattr(local_mod, "_managed_runtime_path_entries", lambda lookup=None: [])
    monkeypatch.setattr(local_mod, "_resolve_hermes_bin_dir", lambda: None)

    entries = _make_run_env({})["PATH"].split(os.pathsep)

    assert entries[:2] == ["/usr/bin", "/bin"]
    assert entries.count(str(local_bin)) == 1
    # Already on PATH: position kept, no duplicate appended.
    already = _append_missing_sane_path_entries(f"{local_bin}:/usr/bin").split(":")
    assert already[0] == str(local_bin) and already.count(str(local_bin)) == 1


def test_missing_user_local_bin_not_appended(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(local_mod, "_managed_runtime_path_entries", list)

    assert ".local" not in _append_missing_sane_path_entries("/usr/bin:/bin")


def test_terminal_path_passes_share_one_pm_read_per_command(monkeypatch, tmp_path):
    from pm import lock, paths

    store = tmp_path / "store"
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    reads = []
    original_read = lock._read

    lockfile = paths.lockfile_path().resolve()

    def record_facts_read(path, **kwargs):
        if path in (store / "facts.json", lockfile):
            reads.append(path)
        return original_read(path, **kwargs)

    monkeypatch.setattr(lock, "_read", record_facts_read)
    _make_run_env({})
    _make_run_env({})

    # The npm dependency chain and user-facing PATH ordering share one view.
    assert reads == [lockfile, store / "facts.json"] * 2


def test_each_terminal_command_reads_current_pm_pins_and_facts(monkeypatch, tmp_path):
    from pm import current_target, get_package, paths

    store = tmp_path / "store"
    lockfile = tmp_path / "lock.json"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    monkeypatch.setattr(paths, "lockfile_path", lambda: lockfile)
    monkeypatch.setattr(local_mod, "_resolve_hermes_bin_dir", lambda: None)
    target = current_target()
    version = "1.2.3"
    binary = get_package("node").binary(store / "node", target)
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    binary.chmod(0o755)

    def publish(path, row):
        next_path = path.with_suffix(".new")
        next_path.write_text(json.dumps({"schema": 1, "packages": {"node": row}}), encoding="utf-8")
        next_path.replace(path)

    def pin(digest):
        publish(lockfile, {"version": version, "artifacts": {
            target: {"url": "https://invalid.test/node", "sha256": digest},
        }})

    pin("a" * 64)
    user_bin = str(tmp_path / "user-bin")
    env = local_mod.LocalEnvironment(cwd=str(tmp_path), env={"PATH": user_bin}, persistent=False)
    try:
        def command_path():
            # Inspect the live spawn environment, not the login snapshot's exported PATH.
            proc = env._run_bash('printf "%s\\n" "$PATH"', login=False)
            result = env._wait_for_process(proc, timeout=10)
            assert result["returncode"] == 0
            return result["output"].strip().split(os.pathsep)

        node_bin = str(binary.parent)
        assert node_bin not in command_path()
        publish(store / "facts.json", {"entry": "node", "version": version, "target": target,
                                       "artifacts": ["a" * 64], "env": {"PATH": [node_bin]}})
        assert command_path() == [user_bin, *local_mod._SANE_PATH.split(os.pathsep), node_bin]

        pin("b" * 64)  # A same-version re-pin must not keep the old store entry on PATH.
        assert node_bin not in command_path()
        pin("a" * 64)
        assert node_bin in command_path()
        binary.unlink()  # The recorded facts still exist; the binary liveness check must run.
        assert node_bin not in command_path()
    finally:
        env.cleanup()

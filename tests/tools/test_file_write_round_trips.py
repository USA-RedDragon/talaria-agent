"""write_file and patch on a shell backend (a device, a container): the written file's hash comes back from the
write itself, and a patch whose hash matched is not read back again."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tools.environments.local import _find_bash
from tools.file_operations import ShellFileOperations


class Env:
    def __init__(self, cwd: str, alter=None):
        self.cwd = cwd
        self.commands: list[str] = []
        self.alter = alter
        self.uses_host_filesystem = False

    def execute(self, command, **kwargs):
        self.commands.append(command)
        stdin = kwargs.get("stdin_data")
        if self.alter is not None:
            command, stdin = self.alter(command, stdin)
        p = subprocess.run([_find_bash(), "-c", command], capture_output=True, text=True, input=stdin, cwd=self.cwd,
                           check=False)
        return {"output": p.stdout, "returncode": p.returncode}


@pytest.fixture(autouse=True)
def shell_path(monkeypatch):
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "0")


def ops_for(env) -> ShellFileOperations:
    ops = ShellFileOperations(env)
    ops._lsp_handles_extension = MagicMock(return_value=False)
    return ops


def test_new_file_takes_a_probe_and_the_write(tmp_path: Path):
    env = Env(str(tmp_path))
    res = ops_for(env).write_file(str(tmp_path / "d" / "new.txt"), "hello\n")
    assert res.error is None and res.verified is True and res.bytes_written == 6
    assert (tmp_path / "d" / "new.txt").read_text() == "hello\n"
    assert len(env.commands) == 2


def test_overwrite_takes_a_probe_and_the_write(tmp_path: Path):
    (tmp_path / "f.txt").write_text("old\n")
    env = Env(str(tmp_path))
    res = ops_for(env).write_file(str(tmp_path / "f.txt"), "new\n")
    assert res.error is None and res.verified is True
    assert (tmp_path / "f.txt").read_text() == "new\n"
    assert len(env.commands) == 2


def test_patch_takes_the_read_and_the_write(tmp_path: Path):
    (tmp_path / "f.txt").write_text("a\nhello2\nb\n")
    env = Env(str(tmp_path))
    res = ops_for(env).patch_replace(str(tmp_path / "f.txt"), "hello2", "hello3")
    assert res.success and res.error is None
    assert (tmp_path / "f.txt").read_text() == "a\nhello3\nb\n"
    assert len(env.commands) == 2


def test_patch_keeps_crlf_and_bom(tmp_path: Path):
    (tmp_path / "w.txt").write_bytes(b"\xef\xbb\xbfone\r\ntwo\r\n")
    env = Env(str(tmp_path))
    res = ops_for(env).patch_replace(str(tmp_path / "w.txt"), "two", "three\nfour")
    assert res.success and res.error is None
    assert (tmp_path / "w.txt").read_bytes() == b"\xef\xbb\xbfone\r\nthree\r\nfour\r\n"
    assert len(env.commands) == 2


def test_patch_of_an_empty_match_file_keeps_lf(tmp_path: Path):
    (tmp_path / "e.txt").write_bytes(b"x")
    env = Env(str(tmp_path))
    res = ops_for(env).patch_replace(str(tmp_path / "e.txt"), "x", "y\nz")
    assert res.success and (tmp_path / "e.txt").read_bytes() == b"y\nz"


def test_a_write_that_did_not_land_is_an_error(tmp_path: Path):
    def corrupt(command, stdin):
        return command, ("tampered\n" if stdin is not None else stdin)
    env = Env(str(tmp_path), alter=corrupt)
    res = ops_for(env).write_file(str(tmp_path / "f.txt"), "hello\n")
    assert res.error and "Post-write verification failed" in res.error


def test_no_hash_in_the_reply_falls_back_to_a_separate_hash(tmp_path: Path):
    def no_hash(command, stdin):
        if stdin is not None:
            command = command.split("; __hermes_wh=")[0]
        return command, stdin
    env = Env(str(tmp_path), alter=no_hash)
    ops = ops_for(env)
    res = ops.write_file(str(tmp_path / "f.txt"), "hello\n")
    assert res.verified is True and len(env.commands) == 3
    (tmp_path / "g.txt").write_text("x\ny\n")
    env.commands.clear()
    res = ops.patch_replace(str(tmp_path / "g.txt"), "y", "z")
    assert res.success and (tmp_path / "g.txt").read_text() == "x\nz\n"
    assert len(env.commands) == 3


def test_no_sha256sum_leaves_the_write_unverified(tmp_path: Path):
    def no_tool(command, stdin):
        return command.replace("$(sha256sum ", "$(sha256sum-missing-tool ").replace("sha256sum '", "sha256sum-missing-tool '"), stdin
    env = Env(str(tmp_path), alter=no_tool)
    res = ops_for(env).write_file(str(tmp_path / "f.txt"), "hello\n")
    assert res.error is None and res.verified is None
    assert (tmp_path / "f.txt").read_text() == "hello\n"
    assert len(env.commands) == 2


def test_the_write_reports_the_new_top(tmp_path: Path):
    env = Env(str(tmp_path))
    ops = ops_for(env)
    assert ops.reports_new_top()
    res = ops.write_file(str(tmp_path / "a" / "b" / "c.txt"), "x")
    assert res._new_top == str(tmp_path / "a")
    res = ops.write_file(str(tmp_path / "a" / "b" / "d.txt"), "x")
    assert res._new_top == str(tmp_path / "a" / "b" / "d.txt")
    res = ops.write_file(str(tmp_path / "a" / "b" / "d.txt"), "y")
    assert res._new_top == ""


def test_the_new_top_matches_the_separate_probe(tmp_path: Path):
    from tools import created_paths as cp

    def run(script):
        p = subprocess.run([_find_bash(), "-c", script], capture_output=True, text=True, check=False)
        return p.returncode, p.stdout
    (tmp_path / "exists").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "nowhere")
    ops = ops_for(Env(str(tmp_path)))
    for rel in ("n1/x.txt", "n2/a/b/c.txt", "exists/f.txt", "exists/g/h.txt", "top.txt", "link"):
        target = str(tmp_path / rel)
        expected = (cp.missing_tops(run, [target]) or {}).get(target, "")
        assert ops.write_file(target, "z")._new_top == expected, rel


def test_write_file_tool_records_created_paths_with_two_execs(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace

    from agent.subagent_lifecycle import bind_subagent_parent
    from tools import created_paths as cp
    from tools import file_tools

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    env = Env(str(tmp_path))
    ops = ops_for(env)
    monkeypatch.setattr(file_tools, "_get_file_ops", lambda task_id="default": ops)
    seen = []
    monkeypatch.setattr(cp, "record", lambda agent, items, tool, *a, **k: seen.append((tool, items)))
    target = tmp_path / "proj" / "deep" / "f.txt"
    with bind_subagent_parent(SimpleNamespace(session_id="chat-w")):
        out = file_tools.write_file_tool(str(target), "hello\n", task_id="w")
    assert '"bytes_written": 6' in out
    assert len(env.commands) == 2
    assert seen == [("write_file", [{"path": str(tmp_path / "proj"), "dir": True, "size": 6, "exact": True}])]

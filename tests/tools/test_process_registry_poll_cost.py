"""A sandbox log poll tick does not re-run the user-command rewriters over its own read command.

Every 2 s, for every background process on a non-local backend, the poller's ``execute()`` sent
its ~850-character read command through the sudo rewriter (a quote-aware shell scan plus a
``shlex.split`` per command word) and the compound-background rewriter (a second scan); neither
can change it. The read command is Hermes's own shell, so it skips the background rewrite, and
the sudo scan returns at once for text that cannot spell a ``sudo`` word. What a user command
gets is unchanged.
"""

import random
import re
import time
from unittest.mock import patch

import pytest

import tools.terminal_tool_sudo as sudo_mod
from tools.process_registry import ProcessRegistry, ProcessSession
from tools.process_registry_env_log import log_delta_command


@pytest.fixture()
def registry(monkeypatch):
    monkeypatch.setattr("hermes_cli.process_identity._update_supervised_pgids", lambda verb, pgids: None)
    return ProcessRegistry()


def test_poll_ticks_skip_the_compound_background_rewrite(registry):
    session = ProcessSession(id="proc_cost", command="sleep 9", task_id="t1", started_at=time.time())
    replies = iter([{"output": "5 0 run\nhello"}, {"output": "5 5 run\n"}, {"output": "5 5 exit:0\n"}])
    calls = []

    class FakeEnv:
        def execute(self, command, **kwargs):
            calls.append(kwargs)
            return next(replies)

    with patch("tools.process_registry.time.sleep", return_value=None), \
            patch.object(registry, "_move_to_finished"):
        registry._env_poller_loop(session, FakeEnv(), "/tmp/bg.log", "/tmp/bg.pid", "/tmp/bg.exit")
    assert len(calls) == 3
    assert all(kw.get("rewrite_compound_background") is False for kw in calls), calls


def test_sudo_rewrite_does_not_scan_the_read_command(monkeypatch):
    scans = []
    real_scan = sudo_mod._scan_shell
    monkeypatch.setattr(sudo_mod, "_scan_shell", lambda *a, **k: scans.append(1) or real_scan(*a, **k))
    command = log_delta_command("'/x/bg.log'", 1234, "'/x/bg.pid'", "'/x/bg.exit'")
    assert sudo_mod._transform_sudo_command(command) == (command, None)
    assert scans == []


_WORDS = ["sudo", "su\"do\"", "s\\udo", "'su'do", "s''udo", "/usr/bin/sudo", "pseudo", "sudoku", "Sudo",
          "env", "-u", "root", "FOO=1", "-n", "ls", "echo", "&&", "||", ";", "|", "&", "\n", "(", ")",
          "{", "}", "#", "'a b'", "\"x\"", "$HOME", "s", "u", "do", "\\"]


@pytest.mark.parametrize("seed", range(4))
def test_sudo_scan_matches_the_full_scan(seed, monkeypatch):
    rng = random.Random(seed)
    commands = [" ".join(rng.choice(_WORDS) for _ in range(rng.randint(1, 10))) for _ in range(3000)]
    commands += [w + x for w in _WORDS for x in ("", " -S ls", "; sudo -n true")]
    fast = [(sudo_mod._scan_real_sudo(c), sudo_mod._scan_real_sudo(c, askpass=True)) for c in commands]
    monkeypatch.setattr(sudo_mod, "_MAYBE_SUDO_WORD", re.compile(""))
    full = [(sudo_mod._scan_real_sudo(c), sudo_mod._scan_real_sudo(c, askpass=True)) for c in commands]
    assert fast == full
    assert any(r[0][1] for r in full), "the corpus must contain real sudo words"

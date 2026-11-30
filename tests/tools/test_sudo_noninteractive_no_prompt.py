"""``sudo -n`` never reads a password, so the terminal tool never asks for one when every sudo of the
command passes -n. Before, a hub chat's ``sudo -n ...`` held the call for the 120 s password prompt
that the hub could not show, and only then ran."""
import pytest

from tools import terminal_tool_sudo as S


@pytest.mark.parametrize(("command", "expected"), [
    ("sudo -n true", True),
    ("sudo -n timeout 5 tcpdump -i eth0 -c 3 2>&1 | head -5; echo done", True),
    ("sudo -u root -n ls", True),
    ("sudo -nu root ls", True),
    ("sudo --non-interactive ls", True),
    ("env FOO=1 sudo -n ls", True),
    ("sudo -n a && sudo -n b", True),
    ("sudo true", False),
    ("sudo -u -n ls", False),
    ("sudo ls -n", False),
    ("sudo -- -n", False),
    ("sudo -n a && sudo b", False),
    ("echo sudo -n", False),
    ("ls -n", False),
])
def test_all_sudo_noninteractive(command, expected):
    assert S._all_sudo_noninteractive(command) is expected


def _prompting(monkeypatch):
    asked = []
    monkeypatch.delenv("SUDO_PASSWORD", raising=False)
    monkeypatch.setattr("agent.secret_scope.get_secret", lambda name: None, raising=False)
    monkeypatch.setattr(S, "_get_cached_sudo_password", lambda: "")
    monkeypatch.setattr(S, "_no_sudo_user", lambda: False)
    monkeypatch.setattr("tools.terminal_tool._get_sudo_password_callback", lambda: (lambda: "pw"))
    monkeypatch.setattr(S, "_prompt_for_sudo_password", lambda timeout_seconds=45, command="": asked.append(command) or "")
    return asked


def test_sudo_n_runs_unchanged_without_asking(monkeypatch):
    asked = _prompting(monkeypatch)
    command = "sudo -n timeout 5 tcpdump -c 3"
    assert S._transform_sudo_command(command, sudo_nopasswd_check=lambda: False) == (command, None)
    assert asked == []


def test_plain_sudo_still_asks(monkeypatch):
    asked = _prompting(monkeypatch)
    S._transform_sudo_command("sudo true", sudo_nopasswd_check=lambda: False)
    assert asked == ["sudo true"]

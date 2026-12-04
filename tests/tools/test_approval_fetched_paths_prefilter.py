"""A review reads every terminal command of the chat for what it cloned, unpacked or downloaded; a command that runs
none of the programs that can fetch anything is skipped before it is parsed.

On a 1300-message chat that parse was half of a review's CPU (about 13 ms of 26 ms per reviewed tool call), and
almost no command in a chat clones or downloads anything."""
import pytest

from tools import approval_automode as A


@pytest.mark.parametrize("command", [
    "cd ~/x && echo y; ls -la",
    "kubectl -n hermes get pods -o wide | grep gateway",
    "python3 -c 'print(1)'",
])
def test_a_command_that_cannot_fetch_is_not_parsed(monkeypatch, command):
    def no_parse(_command):
        raise AssertionError("parsed")
    monkeypatch.setattr(A, "_segments", no_parse)
    sources, downloads = {}, set()
    assert A._fetched_paths(command, "/home/u", sources, downloads) == []
    assert sources == {} and downloads == set()


@pytest.mark.parametrize("command,expected", [
    ("cd /home/u/src && git clone https://github.com/a/b.git", ["/home/u/src/b"]),
    ("curl -sL -o /home/u/f.tgz https://example.com/f.tgz", ["/home/u/f.tgz"]),
    ("cd /home/u && /usr/bin/wget https://example.com/x.tar.gz", ["/home/u/x.tar.gz"]),
    ("gh repo clone a/b /home/u/b", ["/home/u/b"]),
    ("cd /home/u/w && tar xzf /home/u/x.tgz -C out", ["/home/u/w/out", "/home/u/w/out"]),
])
def test_a_command_that_can_fetch_is_still_read(command, expected):
    assert A._fetched_paths(command, "/home/u", {}, set()) == expected

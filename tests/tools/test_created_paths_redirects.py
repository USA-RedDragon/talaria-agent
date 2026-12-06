"""Every file a command's own redirects or ``tee`` name is a candidate it may create."""

from __future__ import annotations

import pytest

from tools.created_paths import command_candidates


@pytest.mark.parametrize("cmd,want", [
    (">/h/a cmd", ["/h/a"]),
    ("2>/h/b cmd x", ["/h/b"]),
    ("2> /h/b cmd x", ["/h/b"]),
    ("cmd |& tee /h/c", ["/h/c"]),
    ("( cmd ) 2> /h/k", ["/h/k"]),
    ("(cd /h/w && make > out.txt 2>err.txt)", ["/h/w/out.txt", "/h/w/err.txt"]),
    ("cmd >|/h/n", ["/h/n"]),
    ("tee /h/o < x", ["/h/o"]),
    ("cmd | tee -a /h/p /h/q >/dev/null", ["/h/p", "/h/q", ]),
    ("cmd 2>&1 | tee --append /h/s | tail", ["/h/s"]),
    ("cmd | sudo tee /h/r", ["/h/r"]),
    ("cd /h/w && cargo t 2>err.log | tail -3 > out.txt", ["/h/w/err.log", "/h/w/out.txt"]),
    ("python3 -c 'print(1)' 2>/h/i | tail > /h/j", ["/h/i", "/h/j"]),
    ("cmd &>/h/m; cmd &>>/h/m2; cmd 2>>/h/l", ["/h/m", "/h/m2", "/h/l"]),
])
def test_redirect_and_tee_targets(cmd, want):
    got = [p for kind, p in command_candidates(cmd, None)["paths"] if kind == "abs"]
    assert sorted(set(got)) == sorted(set(want)), got


@pytest.mark.parametrize("cmd", ["cmd 2>&1", "cmd >&2", "cmd 2>/dev/null | tee /dev/stderr", "tee", "cmd | tee -"])
def test_no_file_targets(cmd):
    assert command_candidates(cmd, None)["paths"] == []

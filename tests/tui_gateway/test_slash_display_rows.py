"""A slash command's line and its output are stored as one display-only row, so a reload shows them."""

from __future__ import annotations

import importlib
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture()
def server():
    with patch.dict("sys.modules", {"hermes_cli.env_loader": MagicMock(), "hermes_cli.banner": MagicMock()}):
        return importlib.import_module("tui_gateway.server")


def _run(server, monkeypatch, result, command="/compress", sessions=None):
    rows = []
    monkeypatch.setattr(server, "_slash_exec_run", lambda rid, params: result)
    monkeypatch.setitem(server._sessions, "s1", {"session_key": "k"}) if sessions is None else None
    fake = MagicMock()
    fake.append_display_only.side_effect = lambda *a: rows.append(a) or 1
    monkeypatch.setattr(server, "_store_display_row", lambda session, write: write(fake, "k"))
    out = server._methods["slash.exec"]("r", {"session_id": "s1", "command": command})
    return out, rows


def test_a_command_and_its_output_become_one_authorship_hermes_row(server, monkeypatch):
    result = {"jsonrpc": "2.0", "id": "r", "result": {"output": "Compressed 40 messages"}}
    out, rows = _run(server, monkeypatch, result)
    assert out is result
    assert rows == [("k", "/compress", "slash_command", {"output": "Compressed 40 messages"}, "slash_command")]


def test_a_goal_notice_is_the_output(server, monkeypatch):
    result = {"result": {"type": "send", "notice": "Goal set", "message": "prompt"}}
    _out, rows = _run(server, monkeypatch, result, "/goal ship it")
    assert rows[0][1:4] == ("/goal ship it", "slash_command", {"output": "Goal set"})


@pytest.mark.parametrize("result", [{"error": {"code": 4004, "message": "nope"}}, {"result": {"type": "send", "message": "p"}}])
def test_an_error_or_a_bare_prompt_leaves_no_row(server, monkeypatch, result):
    _out, rows = _run(server, monkeypatch, result)
    assert rows == []

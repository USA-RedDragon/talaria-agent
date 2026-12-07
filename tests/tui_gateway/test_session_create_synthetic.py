"""``session.create {synthetic: true}``: a test, e2e or agent-driven chat is marked in its row's model_config,
the structural marker the companion's discovery reads to leave such chats out."""

from __future__ import annotations

import pytest

from tui_gateway import server


@pytest.fixture
def created(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "_completion_cwd", lambda *a, **k: str(tmp_path))
    known = set(server._sessions)
    made = []

    def create(**params):
        resp = server.handle_request({"id": "1", "method": "session.create",
                                      "params": {"source": "desktop", **params}})
        made.append(resp["result"]["session_id"])
        return server._sessions[resp["result"]["session_id"]]

    try:
        yield create
    finally:
        with server._sessions_lock:
            for sid in [s for s in server._sessions if s not in known]:
                server._sessions.pop(sid, None)


def test_synthetic_create_marks_the_row(created):
    assert server._workdir_row_model_config(created(synthetic=True))[1].get("synthetic") is True


def test_ordinary_create_has_no_marker(created):
    assert "synthetic" not in server._workdir_row_model_config(created())[1]

"""A local viewer's ``status.update`` says in a field whether the line is a warning, so a viewer never
guesses it from the words: ``level: "warn"`` for a warning or diagnostic, none for ordinary progress."""
from __future__ import annotations

from tests.gateway.test_local_viewer_compaction_status import _local_turn


def test_warning_and_diagnostic_status_carry_level_warn_and_progress_does_not():
    from gateway.warning_notifications import DiagnosticText

    published = []
    turn = _local_turn(published)
    turn._status_callback_sync("warn", "⚠ This profile sets DEEPINFRA_API_KEY, but the plugin is missing")
    turn._status_callback_sync("lifecycle", DiagnosticText("⚠ Rate limited; retrying in 5s"))
    turn._status_callback_sync("lifecycle", "Working on it")

    levels = [payload.get("level") for _kind, payload in published]
    assert levels == ["warn", "warn", None]


def test_tui_gateway_status_update_carries_level(monkeypatch):
    from gateway.warning_notifications import DiagnosticText
    from tui_gateway import server

    frames = []
    monkeypatch.setattr(server, "_emit", lambda kind, sid, payload=None: frames.append((kind, payload)))
    monkeypatch.setattr(server, "_agent_presentation_enabled", lambda *a, **k: True)
    server._agent_status_update("s", "warn", "⚠ careful")
    server._agent_status_update("s", "lifecycle", DiagnosticText("⚠ fallback"))
    server._agent_status_update("s", "lifecycle", "Working")
    assert [p.get("level") for _k, p in frames] == ["warn", "warn", None]

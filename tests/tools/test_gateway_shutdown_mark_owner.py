"""A retiring gateway marks only its own process's running subagents, not a successor's that shares its pid."""

from tools import delegate_tool_resumable as R


def test_note_gateway_shutdown_names_this_process_by_pid_and_start_time(monkeypatch):
    calls = []

    class Ledger:
        def mark_subagents_gateway_shutdown(self, **kwargs):
            calls.append(kwargs)
            return 0

    monkeypatch.setattr(R, "_profile_dbs", lambda: ["db"])
    monkeypatch.setattr(R, "_write", lambda db, fn: fn(Ledger()))
    monkeypatch.setattr(R, "_owner_identity", lambda: {"owner_pid": 301, "owner_started_at": 196458631})
    R.note_gateway_shutdown()
    assert calls == [{"owner_pid": 301, "owner_started_at": 196458631}]

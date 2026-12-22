from pathlib import Path
from unittest.mock import MagicMock, call

from persistence.core.errors import StoreUnavailable


def test_startup_repair_latches_a_store_refusal_and_continues(monkeypatch, tmp_path: Path, caplog):
    import hermes_cli.config
    import hermes_constants
    from hermes_cli.cli_auto_maintenance import _run_state_db_auto_maintenance

    monkeypatch.setattr(hermes_cli.config, "load_config", lambda: {"sessions": {}})
    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: tmp_path)
    session_db = MagicMock()
    session_db.get_meta.return_value = None
    session_db.prune_empty_ghost_sessions.side_effect = StoreUnavailable("cannot open store")
    session_db.finalize_orphaned_compression_sessions.return_value = 1

    _run_state_db_auto_maintenance(session_db)

    assert session_db.set_meta.call_args_list == [
        call("ghost_session_prune_v1", "1"),
        call("orphaned_compression_finalize_v1", "1"),
    ]
    assert "Ghost session prune skipped: cannot open store" in caplog.text

def test_explicit_auto_prune_false_is_respected(monkeypatch, tmp_path: Path):
    """Migration guard: an install that explicitly opted out keeps its choice."""
    import cli
    import hermes_cli.config
    import hermes_constants

    session_db = MagicMock()
    session_db.get_meta.return_value = "already-done"
    monkeypatch.setattr(
        hermes_cli.config,
        "load_config",
        lambda: {"sessions": {"auto_prune": False, "retention_days": 90}},
    )
    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: tmp_path)

    cli._run_state_db_auto_maintenance(session_db)

    session_db.maybe_auto_prune_and_vacuum.assert_not_called()


def test_cli_auto_maintenance_forwards_vacuum_interval(monkeypatch, tmp_path: Path):
    import cli
    import hermes_cli.config
    import hermes_constants

    session_db = MagicMock()
    session_db.get_meta.return_value = "already-done"
    monkeypatch.setattr(
        hermes_cli.config,
        "load_config",
        lambda: {
            "sessions": {
                "auto_prune": True,
                "retention_days": 90,
                "vacuum_after_prune": True,
                "min_interval_hours": 24,
                "min_vacuum_interval_days": 17,
            }
        },
    )
    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: tmp_path)

    cli._run_state_db_auto_maintenance(session_db)

    session_db.maybe_auto_prune_and_vacuum.assert_called_once_with(
        retention_days=90,
        min_interval_hours=24,
        min_vacuum_interval_days=17,
        vacuum=True,
        sessions_dir=tmp_path / "sessions",
    )

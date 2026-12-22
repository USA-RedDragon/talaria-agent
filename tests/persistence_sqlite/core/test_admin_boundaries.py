from pathlib import Path

import persistence_assembly as assembly


def test_storage_observer_reports_both_paths_and_detaches(tmp_path):
    calls = []
    with assembly.open_persistence(assembly.profile_scope(home=tmp_path), eager=True) as db:
        from persistence.conversation.sessions import NewSession

        assembly.set_storage_observer(calls.append)
        try:
            db.sessions.create(NewSession(session_id='observed', source='cli'))
            assert db.sessions.get('observed') is not None
        finally:
            assembly.set_storage_observer(None)
        assert {'write', 'read'} <= set(calls)
        calls.clear()
        db.sessions.get('observed')
        assert not calls


def test_preflight_routes_to_physical_admin(monkeypatch, tmp_path):
    from hermes_cli.backup_sqlite import preflight_state_db

    class Admin:
        def preflight_backup(self):
            return {'path': 'snapshot'}

    def open_admin(path: Path):
        assert path == tmp_path / 'state.db'
        return Admin()

    monkeypatch.setattr(assembly, 'open_store_admin', open_admin)
    assert preflight_state_db(tmp_path) == {'path': 'snapshot'}


def test_secondary_database_copy_fails_closed(tmp_path):
    assert not assembly.copy_local_database(tmp_path / 'absent.db', tmp_path / 'out.db')
    assert not (tmp_path / 'out.db').exists()

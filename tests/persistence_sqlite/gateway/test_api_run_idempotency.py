"""Run reservation and transaction behavior on the standalone default ledger."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier

import pytest

from gateway.platforms.api_server_run_idempotency import open_run_idempotency_store
from persistence.core.errors import PermanentStoreError


def test_failed_reservation_rolls_back_and_reports_a_persistence_error(tmp_path):
    with closing(open_run_idempotency_store(str(tmp_path / 'runs_idempotency.db'))) as store:
        assert store.reserve('scope', 'first', 'fp', 'run', {'status': 'queued'})[0] == 'created'
        with pytest.raises(PermanentStoreError):
            store.reserve('scope', 'next', 'fp', 'run', {'status': 'queued'})
        assert store.reserve('scope', 'next', 'fp', 'another_run', {'status': 'queued'})[0] == 'created'


def test_two_handles_can_only_reserve_one_run_for_a_key(tmp_path):
    path = str(tmp_path / 'runs_idempotency.db')
    barrier = Barrier(2)

    def reserve(store, run_id):
        barrier.wait(timeout=5)
        return store.reserve('scope', 'shared', 'fp', run_id, {'status': 'queued'})

    with closing(open_run_idempotency_store(path)) as first, closing(open_run_idempotency_store(path)) as second:
        with ThreadPoolExecutor(2) as pool:
            futures = [pool.submit(reserve, store, name) for store, name in ((first, 'a'), (second, 'b'))]
            results = [future.result(timeout=10) for future in futures]
        assert {outcome for outcome, _ in results} == {'created', 'reused'}
        assert results[0][1] == results[1][1]
        assert results[0][1]['run_id'] in {'a', 'b'}


def test_default_ledger_opens_and_upgrades_the_original_schema(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    path = tmp_path / 'runs_idempotency.db'
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute('''
            CREATE TABLE run_idempotency (
                scope TEXT NOT NULL, idempotency_key TEXT NOT NULL, fingerprint TEXT NOT NULL,
                run_id TEXT NOT NULL, status_json TEXT NOT NULL, created_at REAL NOT NULL,
                updated_at REAL NOT NULL, PRIMARY KEY (scope, idempotency_key)
            )''')
        conn.execute('INSERT INTO run_idempotency VALUES (?, ?, ?, ?, ?, ?, ?)',
                     ('tenant', 'legacy-key', 'fp', 'legacy-run', '{"status":"running"}', 1, 2))

    with closing(open_run_idempotency_store()) as store:
        assert store.durable
        assert store.lookup('tenant', 'legacy-key', 'fp') == ('reused', {
            'run_id': 'legacy-run', 'status': {'status': 'running'},
            'owner_pid': 0, 'owner_started': 0, 'updated_at': 2.0,
        })
        assert store.extend_retention('tenant', 'legacy-run', 300)

    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute('SELECT retention_until FROM run_idempotency').fetchone() == (300,)


def test_unopenable_ledger_path_falls_back_to_process_memory(tmp_path):
    path = tmp_path / 'missing-parent' / 'runs_idempotency.db'
    with closing(open_run_idempotency_store(str(path))) as store:
        assert not store.durable
        assert store.reserve('scope', 'key', 'fp', 'run', {'status': 'queued'})[0] == 'created'
        assert store.lookup('scope', 'key', 'fp')[0] == 'reused'
    assert not path.exists()

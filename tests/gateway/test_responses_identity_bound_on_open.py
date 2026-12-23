"""A reopened Responses store enforces its settled-identity bound before serving a request."""
import sqlite3
from contextlib import closing

from gateway.platforms.api_server_response_store import ResponseStore


def test_reopen_prunes_settled_identities_to_the_bound(tmp_path):
    path = str(tmp_path / 'response_store.db')
    with closing(ResponseStore(db_path=path, max_size=10, max_identities=10)) as store:
        for index in range(4):
            key = f'idem:scope:k{index}'
            assert store.bind_request_key(key, 'fp')
            store.put(key, {'fingerprint': 'fp', 'response': {'id': f'resp_{index}'}})
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute('SELECT COUNT(*) FROM response_keys WHERE settled_at IS NOT NULL').fetchone()[0] == 4
    with closing(ResponseStore(db_path=path, max_size=10, max_identities=1)), closing(sqlite3.connect(path)) as conn:
        kept = [row[0] for row in conn.execute('SELECT request_key FROM response_keys')]
        assert kept == ['idem:scope:k3'], kept

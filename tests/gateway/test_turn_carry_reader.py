import fcntl
import json
import sqlite3
from contextlib import closing

from gateway import turn_carry
from persistence.sqlite.authority._runtime import CARRY_KEY


def test_carrier_pid_requires_a_live_lock_even_when_the_record_remains(tmp_path):
    home = tmp_path / 'profile'
    home.mkdir()
    lock_path = turn_carry.lock_path(home)
    with lock_path.open('wb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert turn_carry.live_carrier_pid(home) is None
        assert list(home.iterdir()) == [lock_path]
        with closing(sqlite3.connect(home / 'state.db')) as db:
            db.execute('CREATE TABLE state_meta (key TEXT PRIMARY KEY, value TEXT)')
            db.execute('INSERT INTO state_meta VALUES (?, ?)', (CARRY_KEY, json.dumps({'pid': 4_000_000})))
            db.commit()
        assert turn_carry.live_carrier_pid(home) == 4_000_000
    assert lock_path.exists()
    assert turn_carry.live_carrier_pid(home) is None

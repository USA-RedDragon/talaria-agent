import json
import sqlite3
import time
from contextlib import closing

import pytest

from persistence.sqlite.authority._runtime import CARRY_KEY
from persistence_assembly import open_turn_carry_reader


def _write_record(conn, record):
    conn.execute("CREATE TABLE state_meta (key TEXT PRIMARY KEY, value TEXT)")
    conn.execute("INSERT INTO state_meta VALUES (?, ?)", (CARRY_KEY, record))
    conn.commit()


def test_turn_carry_reader_does_not_create_missing_home(tmp_path):
    home = tmp_path / "missing"
    assert open_turn_carry_reader(home).carrier_pid(timeout_s=0.05) is None
    assert not home.exists()


@pytest.mark.parametrize(("record", "pid"), [
    (json.dumps({"pid": 321}), 321),
    (json.dumps({"pid": True}), None),
    (json.dumps({"pid": "321"}), None),
    (json.dumps([321]), None),
    ("invalid json", None),
])
def test_turn_carry_reader_only_needs_metadata(tmp_path, record, pid):
    home = tmp_path / "profile"
    home.mkdir()
    db = home / "state.db"
    with closing(sqlite3.connect(db)) as conn:
        _write_record(conn, record)
    before = db.read_bytes()
    assert open_turn_carry_reader(home).carrier_pid(timeout_s=0.05) == pid
    assert list(home.iterdir()) == [db]
    assert db.read_bytes() == before


def test_turn_carry_reader_honors_contention_timeout(tmp_path):
    with closing(sqlite3.connect(tmp_path / "state.db")) as conn:
        _write_record(conn, json.dumps({"pid": 321}))
        conn.execute("BEGIN EXCLUSIVE")
        start = time.monotonic()
        reader = open_turn_carry_reader(tmp_path)
        assert reader.carrier_pid(timeout_s=0.1) is None
        elapsed = time.monotonic() - start
        assert 0.07 <= elapsed < 1.0
        conn.rollback()
        assert reader.carrier_pid(timeout_s=0.1) == 321

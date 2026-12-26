"""``get_compression_chain`` and ``get_compression_tip`` read the whole chain in one statement on one reader, with the
same answers as the hop-by-hop walk of ``_CHAIN_STEP_SQL``: on random lineages with forks, stale siblings, cycles
and the chain cap."""

import json
import random
import time

import pytest

from persistence.sqlite.conversation._store import compression
from persistence.sqlite.conversation._store.compression import (
    _CHAIN_STEP_SQL,
    _walk_compression_chain,
    get_compression_chain,
    get_compression_tip,
)
from persistence.sqlite.conversation._store.sessions import create_session


@pytest.fixture
def store(backend, scope_a):
    return backend.open(scope_a)


@pytest.fixture
def db(store):
    return store.holder()


def _hop_by_hop(db, session_id):
    with db._read_ctx() as conn:
        return _walk_compression_chain(session_id, lambda current: conn.execute(_CHAIN_STEP_SQL, (current,)).fetchone())


def _read_per_hop(db, session_id):
    def step(current):
        with db._read_ctx() as conn:
            return conn.execute(_CHAIN_STEP_SQL, (current,)).fetchone()
    return _walk_compression_chain(session_id, step)


def _random_lineage(db, rng, n):
    ids = [f"s{i}" for i in range(n)]
    for i, sid in enumerate(ids):
        parent = rng.choice(ids[max(0, i - 6):i]) if i and rng.random() < 0.85 else None
        create_session(db, sid, rng.choice(("cli", "cli", "tool", "telegram")), parent_session_id=parent)
        marker = rng.choice((None, None, None, "_branched_from", "_delegate_from", "_reset_from"))
        config = {"model": "m", **({marker: parent or "x"} if marker else {})}
        db._conn.execute(
            "UPDATE sessions SET model_config=?, end_reason=?, ended_at=?, started_at=?, last_activity_at=?, "
            "session_key=? WHERE id=?",
            (json.dumps(config), rng.choice(("compression", "compression", None, "ws_orphan_reap", "new_session")),
             rng.choice((None, 100.0 + i)), float(rng.randrange(50)), rng.choice((None, float(rng.randrange(80)))),
             rng.choice((None, "k1", "k2")), sid))
    for _ in range(n // 25):
        a, b = rng.sample(ids, 2)
        db._conn.execute("UPDATE sessions SET parent_session_id=?, end_reason='compression' WHERE id=?", (b, a))
    return ids


def test_chain_and_tip_match_the_hop_by_hop_walk(db):
    rng = random.Random(281)
    ids = _random_lineage(db, rng, 300)
    for sid in [*ids, "ghost", ""]:
        expect = _hop_by_hop(db, sid) if sid else []
        assert get_compression_chain(db, sid) == expect
        assert get_compression_tip(db, sid) == (expect[-1] if expect else sid)


def test_the_cap_stops_the_chain_where_the_walk_stops(db, monkeypatch):
    create_session(db, "c0", "cli")
    for i in range(1, 15):
        db._conn.execute("UPDATE sessions SET end_reason='compression', ended_at=? WHERE id=?", (float(i), f"c{i - 1}"))
        create_session(db, f"c{i}", "cli", parent_session_id=f"c{i - 1}")
    monkeypatch.setattr(compression, "_CHAIN_CAP", 5)
    assert get_compression_chain(db, "c0") == _hop_by_hop(db, "c0") == [f"c{i}" for i in range(6)]
    assert get_compression_tip(db, "c3") == _hop_by_hop(db, "c3")[-1] == "c8"


def _deep(db, chats=60, depth=40):
    roots = []
    for c in range(chats):
        cur = f"r{c}"
        create_session(db, cur, "cli")
        roots.append(cur)
        for d in range(depth if c % 4 == 0 else c % 4):
            db._conn.execute("UPDATE sessions SET end_reason='compression', ended_at=? WHERE id=?", (float(d), cur))
            create_session(db, f"r{c}-{d}", "cli", parent_session_id=cur)
            cur = f"r{c}-{d}"
        for k in range(5):
            create_session(db, f"r{c}-sa{k}", "cli", parent_session_id=cur)
            db._conn.execute("UPDATE sessions SET model_config=? WHERE id=?",
                             (json.dumps({"_delegate_from": cur, "pad": "x" * 2000}), f"r{c}-sa{k}"))
    return roots


def test_a_deep_tip_is_one_read(db, monkeypatch):
    roots = _deep(db, chats=4)
    reads = []
    real = type(db)._read_ctx

    def counted(self, *a, **kw):
        reads.append(1)
        return real(self, *a, **kw)

    monkeypatch.setattr(type(db), "_read_ctx", counted)
    assert get_compression_tip(db, roots[0]) == "r0-39"
    assert len(reads) == 1


def test_four_hundred_tips_cost_less_than_the_walk(db):
    roots = _deep(db)
    expect = [_hop_by_hop(db, r)[-1] for r in roots]
    assert [get_compression_tip(db, r) for r in roots] == expect
    best_new, best_old = float("inf"), float("inf")
    for _ in range(3):
        start = time.thread_time()
        for _ in range(7):
            for r in roots:
                get_compression_tip(db, r)
        best_new = min(best_new, time.thread_time() - start)
        start = time.thread_time()
        for _ in range(7):
            for r in roots:
                _read_per_hop(db, r)
        best_old = min(best_old, time.thread_time() - start)
    assert best_new < 0.7 * best_old

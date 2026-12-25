import sqlite3

from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession


def _store_with_chat(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession('chat', 'cli'))
    for text in ('one', 'two', 'three'):
        store.messages.append('chat', NewMessage('assistant', text))
    return store


def _archived_count_calls(monkeypatch):
    from persistence.sqlite.conversation import usage
    from persistence.sqlite.conversation._store import usage as store_usage

    calls = []
    real = store_usage.prompt_cache_generation

    def count(conn, sid):
        calls.append(sid)
        return real(conn, sid)

    monkeypatch.setattr(usage, 'prompt_cache_generation', count)
    return calls


def test_clock_reads_reuse_the_generation_until_an_archive(backend, scope_a, monkeypatch):
    store = _store_with_chat(backend, scope_a)
    store.usage.prompt_cache_generation('chat')
    calls = _archived_count_calls(monkeypatch)
    raw = []
    holder = store.holder()
    original = holder._read_one

    def read_one(sql, params=()):
        if 'compacted = 1' in sql:
            raw.append(sql)
        return original(sql, params)

    monkeypatch.setattr(holder, '_read_one', read_one)
    for _ in range(5):
        record = store.usage.prompt_cache_clock('chat')
        assert record is not None and record.generation == 0
    assert raw == [] and calls == []

    store.messages.compact('chat', [NewMessage('assistant', 'summary')])
    assert store.usage.prompt_cache_clock('chat').generation == 3
    assert store.usage.prompt_cache_generation('chat') == 3
    assert calls == ['chat']

    with sqlite3.connect(holder.db_path) as writer:
        writer.execute("UPDATE messages SET active=0, compacted=1 WHERE session_id='chat' AND active=1")
    assert store.usage.prompt_cache_clock('chat').generation == 4
    assert store.usage.prompt_cache_generation('chat') == 4


def test_clock_and_generation_match_the_raw_count(backend, scope_a):
    from persistence.sqlite.conversation._store.usage import _ARCHIVED_ROWS_SQL

    store = _store_with_chat(backend, scope_a)
    assert store.usage.prompt_cache_clock('missing') is None
    for round_ in range(3):
        store.messages.compact('chat', [NewMessage('assistant', f'summary {round_}')])
        store.messages.append('chat', NewMessage('assistant', f'after {round_}'))
        with sqlite3.connect(store.holder().db_path) as conn:
            expected = conn.execute(_ARCHIVED_ROWS_SQL, ('chat',)).fetchone()[0]
        assert expected > 0
        assert store.usage.prompt_cache_clock('chat').generation == expected
        assert store.usage.prompt_cache_generation('chat') == expected

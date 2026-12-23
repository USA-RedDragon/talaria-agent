import sqlite3

import pytest

from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession


@pytest.mark.parametrize('single', [False, True])
def test_prompt_generation_skips_unrelated_counts_and_observes_archives(backend, scope_a, monkeypatch, single):
    from persistence.sqlite.conversation import usage

    store = backend.open(scope_a)
    holder = store.holder()
    if single:
        monkeypatch.setattr(holder, '_wal_active', False)
    for sid in ('chat', 'lane'):
        store.sessions.create(NewSession(sid, 'cli'))
        store.messages.append(sid, NewMessage('assistant', sid))
    calls = []
    real = usage.prompt_cache_generation

    def count(conn, sid):
        calls.append(sid)
        return real(conn, sid)

    monkeypatch.setattr(usage, 'prompt_cache_generation', count)
    generation = store.usage.prompt_cache_generation
    assert generation('chat') == 0
    for _ in range(3):
        store.messages.append('lane', NewMessage('assistant', 'step'))
        assert generation('chat') == 0
    assert calls == ['chat']
    store.messages.compact('chat', [NewMessage('assistant', 'summary')])
    assert generation('chat') == 1
    assert generation('lane') == 0
    with sqlite3.connect(holder.db_path) as writer:
        writer.execute("UPDATE messages SET active=0, compacted=1 WHERE session_id='lane'")
    assert generation('lane') == 4
    assert generation('chat') == 1


def test_prompt_generation_never_leaks_a_pinned_snapshot(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession('chat', 'cli'))
    store.messages.append('chat', NewMessage('assistant', 'answer'))
    holder = store.holder()
    with holder.transcript_read_snapshot() as check:
        assert check.pinned
        assert store.usage.prompt_cache_generation('chat') == 0
        with sqlite3.connect(holder.db_path) as writer:
            writer.execute("UPDATE messages SET active=0, compacted=1 WHERE session_id='chat'")
        assert store.usage.prompt_cache_generation('chat') == 0
    assert store.usage.prompt_cache_generation('chat') == 1

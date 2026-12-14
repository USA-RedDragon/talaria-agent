"""A cold tail-window ``session.resume`` of a huge chat builds only the rows the window returns.

The window used to be cut from the whole history: every resume of a 30,002-row chat rebuilt all of it
(``from_openai_message`` per row, on workers that hold the GIL against every running turn: 1.5 s of CPU per cold
resume) to answer ~1,200 rows. With tail params the store now reads the newest rows by id within the window's
budget (plus one turn of margin the projection's sequential passes need), the count comes from a COUNT, and the
locked part of the attach reads nothing the loop must wait for.

Real store, authority, local session and ``session.resume`` through the dispatcher.
"""
import asyncio
import json
import time

import pytest

from persistence.conversation.messages import ConversationMessage, NewMessage
from tests.fixtures.storage_seed import _as_typed
from tests.gateway.test_resume_tail_window import ROWS, _grow, _resume
from tests.gateway.test_session_stored_reads_bounds import _session

pytestmark = pytest.mark.usefixtures("authority_cwd_in_tmp")

WINDOW = dict(tail_rows=1500, tail_bytes=512 * 1024)


def _cold():
    from gateway import session_local_recovery as recovery
    with recovery._history_cache_lock:
        recovery._history_cache.clear()


def _count_builds(monkeypatch):
    calls = []
    real = ConversationMessage.from_openai_message.__func__

    def counted(cls, message):
        calls.append(1)
        return real(cls, message)
    monkeypatch.setattr(ConversationMessage, 'from_openai_message', classmethod(counted))
    return calls


def _append(db, target, rows):
    db.messages.append_batch(target, [NewMessage.from_live(_as_typed(row)) for row in rows])


@pytest.mark.asyncio
async def test_a_cold_tail_resume_of_a_30k_row_chat_builds_only_the_window(tmp_path, monkeypatch):
    with _session(tmp_path, monkeypatch) as (db, _authority, owner, ref, target):
        _grow(db, target, ROWS)
        await _resume(owner, ref, **WINDOW)  # imports and the first projection are not the read's cost
        _cold()
        calls = _count_builds(monkeypatch)
        cpu = time.process_time()
        reply = await _resume(owner, ref, **WINDOW)
        cpu = time.process_time() - cpu
        rows = reply['messages']
        assert 0 < len(rows) <= WINDOW['tail_rows']
        assert reply['message_count'] == ROWS
        assert reply['messages_windowed'] is True
        # The window, and the one turn of margin the projection reads before it: never the 30k rows.
        assert len(calls) <= WINDOW['tail_rows'] + 16, len(calls)
        assert cpu < 0.5, cpu  # measured 0.07-0.2 s here; the whole history cost 1.4 s
        await owner.close()


@pytest.mark.asyncio
async def test_the_tail_read_answers_what_the_whole_read_windowed(tmp_path, monkeypatch):
    from gateway.session_local_recovery import tail_window
    with _session(tmp_path, monkeypatch) as (db, _authority, owner, ref, target):
        _grow(db, target, 3000)
        # Tool rows and a todo result inside the chat, so the pairing and the plan come out of the window too.
        for n in range(40):
            _append(db, target, [
                {'role': 'user', 'content': f'T{n}'},
                {'role': 'assistant', 'content': '', 'tool_calls': [
                    {'id': f'c{n}', 'type': 'function', 'function': {'name': 'terminal', 'arguments': '{}'}}]},
                {'role': 'tool', 'tool_call_id': f'c{n}', 'content': f'out{n}'},
                {'role': 'assistant', 'content': f'done{n}'}])
        for bounds in (dict(tail_rows=1500, tail_bytes=512 * 1024), dict(tail_rows=37, tail_bytes=4096 * 8),
                       dict(tail_rows=20000, tail_bytes=8 * 1024 * 1024)):
            _cold()
            whole = await _resume(owner, ref)
            expected, windowed = tail_window(whole['messages'], bounds['tail_rows'], bounds['tail_bytes'])
            _cold()
            reply = await _resume(owner, ref, **bounds)
            assert json.dumps(reply['messages'], sort_keys=True) == json.dumps(expected, sort_keys=True), bounds
            assert reply.get('messages_windowed', False) == windowed
            assert reply['message_count'] == whole['message_count']
            assert reply['todo_state'] == whole['todo_state']
        await owner.close()


@pytest.mark.asyncio
async def test_the_attach_holds_the_loop_only_briefly_on_a_30k_row_chat(tmp_path, monkeypatch):
    with _session(tmp_path, monkeypatch) as (db, _authority, owner, ref, target):
        _grow(db, target, ROWS)
        lags, running = [], True

        async def ticker():
            last = time.perf_counter()
            while running:
                await asyncio.sleep(0.002)
                now = time.perf_counter()
                lags.append(now - last - 0.002)
                last = now
        _cold()
        tick = asyncio.ensure_future(ticker())
        await asyncio.gather(*(_resume(owner, ref, **WINDOW) for _ in range(3)))
        running = False
        await tick
        assert max(lags) < 0.12, max(lags)
        await owner.close()


@pytest.mark.asyncio
async def test_a_compacted_chat_still_resumes_whole_and_windows_as_before(tmp_path, monkeypatch):
    from gateway.session_local_recovery import tail_window
    from tests.gateway.test_session_stored_reads import _compact_carrying_tail, _summary
    with _session(tmp_path, monkeypatch) as (db, _authority, owner, ref, target):
        _grow(db, target, 600)
        _compact_carrying_tail(db, target, _summary('## Goal\nship', 2), tail_rows=1)
        _grow(db, target, 300, start=700)
        whole = await _resume(owner, ref)
        expected, windowed = tail_window(whole['messages'], 200, 64 * 1024)
        reply = await _resume(owner, ref, tail_rows=200, tail_bytes=64 * 1024)
        assert reply['messages'] == expected
        assert reply.get('messages_windowed', False) == windowed
        await owner.close()


@pytest.mark.asyncio
async def test_rows_that_land_after_the_tail_read_are_in_the_answer(tmp_path, monkeypatch):
    import gateway.session_local_recovery as recovery
    with _session(tmp_path, monkeypatch) as (db, authority, owner, ref, target):
        _grow(db, target, 5000)
        real = recovery._read_tail
        landed = []

        def read_then_write(*args, **kwargs):
            out = real(*args, **kwargs)
            if not landed:
                landed.append(1)
                _grow(authority.persistence, target, 4, start=5000)
            return out
        monkeypatch.setattr(recovery, '_read_tail', read_then_write)
        _cold()
        reply = await _resume(owner, ref, **WINDOW)
        assert reply['messages'][-1]['content'].startswith('R5003 ')
        assert reply['message_count'] == 5004
        await owner.close()

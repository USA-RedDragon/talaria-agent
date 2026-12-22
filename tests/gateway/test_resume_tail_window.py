"""``session.resume`` of a huge chat answers a bounded tail window, not the whole transcript.

A 30,002-row chat resumed by three viewers answered 12.8 MB each: ``json.dumps`` and websocket deflate of
that frame ran on the gateway loop for seconds. A viewer that sends ``tail_rows`` / ``tail_bytes`` gets the
newest display rows within both bounds, the first of them flagged ``archived_truncated`` (the marker the hub
pages earlier rows from, by ``row_id``, with ``session.transcript`` newest first); everything else the page
needs (``message_count``, ``todo_state``, pending inputs, prompts) is the whole chat's. A resume without the
bounds answers the whole transcript as before.

Real store, authority, local session and ``session.resume`` / ``session.transcript`` through the dispatcher.
"""
import asyncio
import json
import time

import pytest

from persistence.conversation.messages import NewMessage
from tests.fixtures.storage_seed import _as_typed
from tests.gateway.test_session_stored_reads import _call
from tests.gateway.test_session_stored_reads_bounds import _session

pytestmark = pytest.mark.usefixtures("authority_cwd_in_tmp")

ROWS = 30_002


def _grow(db, target, rows, *, start=0, text=120):
    """*rows* alternating user/assistant rows, numbered from *start*, appended in batches."""
    for lo in range(start, start + rows, 1000):
        batch = []
        for n in range(lo, min(lo + 1000, start + rows)):
            role = 'user' if n % 2 == 0 else 'assistant'
            batch.append(NewMessage.from_live(_as_typed({'role': role, 'content': f'R{n} ' + 'x' * text})))
        db.messages.append_batch(target, batch)


async def _resume(owner, ref, **params):
    reply = await _call(owner, 'session.resume', session_id=ref.session_id, **params)
    assert 'result' in reply, reply
    return reply['result']


def _size(rows):
    return len(json.dumps(rows, default=str))


@pytest.mark.asyncio
async def test_a_resume_with_a_tail_window_answers_only_the_newest_rows(tmp_path, monkeypatch):
    with _session(tmp_path, monkeypatch) as (db, _authority, owner, ref, target):
        _grow(db, target, ROWS)
        whole = await _resume(owner, ref)
        assert len(whole['messages']) == ROWS  # no bounds asked: the whole transcript, as before
        window = await _resume(owner, ref, tail_rows=1000, tail_bytes=256 * 1024)
        rows = window['messages']
        assert 0 < len(rows) <= 1000
        assert _size(rows) <= 256 * 1024 + 4096
        assert window['message_count'] == ROWS  # the chat's, not the window's
        assert rows[-1]['content'] == whole['messages'][-1]['content']
        assert rows[0].get('archived_truncated') is True and isinstance(rows[0]['row_id'], int)
        assert rows[0]['role'] in ('user', 'assistant')  # never opens on a tool result without its call
        ids = [row['row_id'] for row in rows]
        assert ids == sorted(ids) and len(set(ids)) == len(ids)
        assert [row['content'] for row in rows] == [row['content'] for row in whole['messages'][-len(rows):]]
        assert 'todo_state' in window and window['pending'] == whole['pending']
        await owner.close()


@pytest.mark.asyncio
async def test_a_chat_inside_the_window_answers_whole_and_unmarked(tmp_path, monkeypatch):
    with _session(tmp_path, monkeypatch) as (db, _authority, owner, ref, target):
        _grow(db, target, 40)
        window = await _resume(owner, ref, tail_rows=1000, tail_bytes=256 * 1024)
        assert len(window['messages']) == 40
        assert not any(row.get('archived_truncated') for row in window['messages'])
        await owner.close()


@pytest.mark.asyncio
async def test_the_window_bytes_bind_before_its_rows(tmp_path, monkeypatch):
    with _session(tmp_path, monkeypatch) as (db, _authority, owner, ref, target):
        _grow(db, target, 600, text=2000)
        window = await _resume(owner, ref, tail_rows=5000, tail_bytes=64 * 1024)
        assert 10 < len(window['messages']) < 60
        assert _size(window['messages']) <= 64 * 1024 + 4096
        await owner.close()


@pytest.mark.asyncio
async def test_earlier_rows_page_after_the_window_without_a_skip_or_a_repeat_while_rows_land(tmp_path, monkeypatch):
    """The hub's walk: ``session.transcript`` newest first, from the newest row to the window's first row, then
    the rows before it a page at a time; rows appended meanwhile are not earlier rows."""
    with _session(tmp_path, monkeypatch) as (db, _authority, owner, ref, target):
        _grow(db, target, 6000)
        window = await _resume(owner, ref, tail_rows=500, tail_bytes=256 * 1024)
        first = window['messages'][0]['row_id']
        seen, cursor, walking, landed = [], None, True, 0
        while True:
            reply = await _call(owner, 'session.transcript', session_id=ref.session_id, limit=300, order='latest',
                                **({'cursor': cursor} if cursor else {}))
            result = reply['result']
            rows = [row for row in result['rows'] if row['row_kind'] == 'message']
            if walking:
                at = next((i for i, row in enumerate(rows) if row['row_id'] == first), None)
                if at is not None:
                    rows, walking = rows[:at], False
                else:
                    rows = []
            seen.extend(row['row_id'] for row in rows)
            _grow(db, target, 10, start=6000 + landed)  # rows land between pages
            landed += 10
            cursor = result['next_cursor']
            if cursor is None:
                break
        shown = [row['row_id'] for row in window['messages']]
        everything = sorted([*seen, *shown])
        assert len(everything) == len(set(everything)) == 6000
        assert all(row_id < first for row_id in seen)
        await owner.close()


@pytest.mark.asyncio
async def test_three_simultaneous_resumes_of_a_huge_chat_keep_the_loop_responsive(tmp_path, monkeypatch):
    with _session(tmp_path, monkeypatch) as (db, _authority, owner, ref, target):
        _grow(db, target, ROWS)
        await _resume(owner, ref, tail_rows=1000, tail_bytes=256 * 1024)  # warm the history read
        lags, running = [], True

        async def ticker():
            last = time.perf_counter()
            while running:
                await asyncio.sleep(0.005)
                now = time.perf_counter()
                lags.append(now - last - 0.005)
                last = now
        tick = asyncio.ensure_future(ticker())
        replies = await asyncio.gather(*(_resume(owner, ref, tail_rows=1000, tail_bytes=256 * 1024)
                                         for _ in range(3)))
        # What the gateway does with each reply: encode it.
        sizes = [len(json.dumps(reply, default=str)) for reply in replies]
        running = False
        await tick
        assert max(sizes) < 600 * 1024, sizes
        assert max(lags) < 0.25, max(lags)
        await owner.close()


@pytest.mark.asyncio
async def test_runtime_describe_lists_the_window_for_clients_that_ask_first(tmp_path, monkeypatch):
    with _session(tmp_path, monkeypatch) as (_db, _authority, owner, _ref, _target):
        reply = await _call(owner, 'runtime.describe')
        assert 'resume-tail-window-v1' in reply['result']['capabilities'], reply
        assert 'resume-for-input-v1' in reply['result']['capabilities'], reply
        await owner.close()


@pytest.mark.asyncio
async def test_the_attach_reads_its_session_row_and_admissions_off_the_loop(tmp_path, monkeypatch):
    """A stall report (2026-12-14, three resumes in flight) had the loop in ``get_session`` called from the
    attach's locked part, waiting on a busy reader pool. A quiet store's reads there are made on a worker."""
    import threading
    import traceback

    with _session(tmp_path, monkeypatch) as (db, authority, owner, ref, target):
        _grow(db, target, 50)
        db = authority.persistence
        loop_thread, hits, calls = threading.current_thread(), [], []

        def spy(real):
            def read(*args, **kwargs):
                calls.append(1)
                if threading.current_thread() is loop_thread:
                    stack = [frame.name for frame in traceback.extract_stack()]
                    if '_handle' in stack or '_pending_rows' in stack:
                        hits.append(stack[-6:])
                return real(*args, **kwargs)
            return read
        monkeypatch.setattr(db.sessions, 'get', spy(db.sessions.get))
        monkeypatch.setattr(db.admissions, 'list', spy(db.admissions.list))
        await _resume(owner, ref, tail_rows=1000, tail_bytes=256 * 1024)
        assert calls and not hits, (len(calls), hits)
        await owner.close()

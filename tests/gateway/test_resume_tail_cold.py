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

BOUND = 0.03  # the longest loop step measures 5-6 ms warm; a read or build on the loop is 100 ms and up
WINDOW = dict(tail_rows=1500, tail_bytes=512 * 1024)


class _LoopSteps:
    """The longest single step the event loop ran, in the loop thread's own CPU time.

    A wall-clock ticker also counts the test process being descheduled (a loaded CI box, ``nice``, parallel
    workers), which no code change can remove. The loop thread's CPU time inside each callback is what the
    code holds the loop for, so a real on-loop read or build shows and a starved scheduler does not.
    """

    def __init__(self, monkeypatch):
        self.longest = 0.0
        steps = self
        real = asyncio.events.Handle._run

        def timed(handle):
            start = time.thread_time()
            try:
                return real(handle)
            finally:
                steps.longest = max(steps.longest, time.thread_time() - start)
        monkeypatch.setattr(asyncio.events.Handle, '_run', timed)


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
        await _resume(owner, ref, **WINDOW)  # the first resume imports and compiles modules once per process
        steps = _LoopSteps(monkeypatch)
        _cold()
        await asyncio.gather(*(_resume(owner, ref, **WINDOW) for _ in range(3)))
        assert steps.longest < BOUND, steps.longest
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


# ---- compacted chats with a compression lineage -------------------------------------------------------------

def _rotate(db, parent, child, retained):
    """A rotated compression: *child* takes over from *parent* with the summary and *retained* (role, text) rows."""
    from persistence.conversation.lineage import CompressionChild
    rows = [{'role': 'user', 'content': '[CONTEXT COMPACTION] ## Goal\nship ' + child},
            *({'role': role, 'content': text} for role, text in retained)]
    assert db.coordination.try_acquire_compression_lock(session_id=parent, holder='fixture')
    try:
        db.lineage.publish_compression_child(parent, CompressionChild(session_id=child, source='gui'),
                                             [NewMessage.from_live(_as_typed(m)) for m in rows],
                                             compression_lock_holder='fixture')
    finally:
        db.coordination.release_compression_lock(session_id=parent, holder='fixture')
    return child


def _lineage(db, root, live, text=120):
    """A chat compacted twice (root -> c1 -> c2) whose tip holds *live* rows: the archived rows are older and
    smaller than the live transcript, which alone passes the resume byte budget."""
    _grow(db, root, 3000, text=text)
    c1 = _rotate(db, root, 'cold-c1', [('user', 'carried 1'), ('assistant', 'carried answer 1')])
    _grow(db, c1, 2000, start=5000, text=text)
    c2 = _rotate(db, c1, 'cold-c2', [('user', 'carried 2'), ('assistant', 'carried answer 2')])
    _grow(db, c2, live, start=10000, text=text)
    return c2


@pytest.mark.asyncio
async def test_a_cold_tail_resume_of_a_compacted_30k_row_lineage_builds_only_the_window(tmp_path, monkeypatch):
    with _session(tmp_path, monkeypatch) as (db, _authority, owner, ref, target):
        _lineage(db, target, 25_000)
        await _resume(owner, ref, **WINDOW)  # imports and the first projection are not the read's cost
        _cold()
        calls = _count_builds(monkeypatch)
        steps = _LoopSteps(monkeypatch)
        cpu = time.process_time()
        replies = await asyncio.gather(*(_resume(owner, ref, **WINDOW) for _ in range(3)))
        cpu = time.process_time() - cpu
        for reply in replies:
            assert 0 < len(reply['messages']) <= WINDOW['tail_rows']
            assert reply['messages_windowed'] is True and reply['message_count'] == 25_003
            assert reply['messages'][0].get('archived_truncated') is True
        assert len(calls) <= WINDOW['tail_rows'] + 16, len(calls)  # one shared read: never the 30k rows
        assert cpu < 0.3, cpu  # measured 0.08 s here; the whole lineage read cost 0.44 s and 25,003 builds
        assert steps.longest < BOUND, steps.longest
        await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('bounds', [dict(tail_rows=1500, tail_bytes=512 * 1024), dict(tail_rows=40, tail_bytes=8192),
                                    dict(tail_rows=9000, tail_bytes=8 * 1024 * 1024)])
async def test_the_lineage_tail_read_answers_what_the_whole_read_windowed(tmp_path, monkeypatch, bounds):
    from gateway import session_local_recovery as recovery
    from gateway.session_local_recovery import tail_window
    monkeypatch.setattr(recovery, 'RESUME_HISTORY_BYTES', 400 * 1024)  # the live rows alone pass it
    with _session(tmp_path, monkeypatch) as (db, _authority, owner, ref, target):
        _lineage(db, target, 6000)
        whole = await _resume(owner, ref)
        expected, windowed = tail_window(whole['messages'], bounds['tail_rows'], bounds['tail_bytes'])
        _cold()
        calls = _count_builds(monkeypatch)
        reply = await _resume(owner, ref, **bounds)
        assert json.dumps(reply['messages'], sort_keys=True) == json.dumps(expected, sort_keys=True), bounds
        assert reply.get('messages_windowed', False) == windowed
        assert reply['message_count'] == whole['message_count'] and reply['todo_state'] == whole['todo_state']
        if windowed and bounds['tail_rows'] < 1000:
            assert len(calls) < 100, len(calls)
        await owner.close()


@pytest.mark.asyncio
async def test_a_lineage_whose_archive_fits_the_budget_is_read_whole(tmp_path, monkeypatch):
    """Archived rows the budget keeps sit next to the live ones: the whole read answers, as before."""
    from gateway.session_local_recovery import tail_window
    with _session(tmp_path, monkeypatch) as (db, _authority, owner, ref, target):
        _grow(db, target, 300)
        c1 = _rotate(db, target, 'cold-c1', [('user', 'carried'), ('assistant', 'carried answer')])
        _grow(db, c1, 400, start=1000)
        whole = await _resume(owner, ref)
        assert any(row.get('archived') for row in whole['messages'])
        expected, windowed = tail_window(whole['messages'], 200, 32 * 1024)
        _cold()
        reply = await _resume(owner, ref, tail_rows=200, tail_bytes=32 * 1024)
        assert reply['messages'] == expected and reply.get('messages_windowed', False) == windowed
        await owner.close()


@pytest.mark.asyncio
async def test_earlier_rows_page_across_the_compaction_boundary_without_a_skip_or_a_repeat(tmp_path, monkeypatch):
    """The hub's walk after a lineage tail resume: ``session.transcript`` newest first down to the window's first
    row, then every row before it (the live rows, the summary, the archived rows of both parents), once each."""
    from gateway import session_local_recovery as recovery
    monkeypatch.setattr(recovery, 'RESUME_HISTORY_BYTES', 400 * 1024)
    with _session(tmp_path, monkeypatch) as (db, _authority, owner, ref, target):
        tip = _lineage(db, target, 4000)
        window = await _resume(owner, ref, tail_rows=500, tail_bytes=256 * 1024)
        first = window['messages'][0]['row_id']
        shown = [row['row_id'] for row in window['messages']]
        seen, cursor, walking = [], None, True
        while True:
            reply = await _call_transcript(owner, ref, cursor)
            result = reply['result']
            rows = [row for row in result['rows'] if row['row_kind'] in ('message', 'compaction')]
            if walking:
                at = next((i for i, row in enumerate(rows) if row['row_id'] == first), None)
                rows, walking = (rows[:at], False) if at is not None else ([], True)
            seen.extend(row['row_id'] for row in rows)
            cursor = result['next_cursor']
            if cursor is None:
                break
        assert not walking and len(seen) == len(set(seen)) and not set(seen) & set(shown)
        assert all(row_id < first for row_id in seen)
        live = {row['_row_id'] for row in (await _live_ids(db, tip))}
        assert live <= set(seen) | set(shown)  # every live row is in the window or an earlier page
        assert any(row_id < min(live) for row_id in seen)  # the archived rows of the parents come too
        await owner.close()


async def _call_transcript(owner, ref, cursor):
    from tests.gateway.test_session_stored_reads import _call
    reply = await _call(owner, 'session.transcript', session_id=ref.session_id, limit=300, order='latest',
                        **({'cursor': cursor} if cursor else {}))
    assert 'result' in reply, reply
    return reply


async def _live_ids(db, tip):
    from persistence.conversation.messages import ConversationRequest
    return [row.as_openai_message() for row in db.messages.read_conversation(
        tip, ConversationRequest(include_row_ids=True))]

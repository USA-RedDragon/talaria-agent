"""A resume of a long chat reads only the newest display slots it can show, and shows what the whole read shows.

A chat compacted in place keeps every archived row: tens of thousands of them, tens of MB, all decoded,
deduped and projected by a resume that keeps a few MB of the newest (on a worker that holds the GIL against
every running turn: 1 to 8 s resumes on a busy gateway). The read now walks the store's display slots newest
first and stops at the byte budget; the reply must be byte-for-byte the one the whole read gave.

Real store, authority, local session, compaction, rewind and ``AuthorityConnection.resume``.
"""
import random
import threading

import pytest

from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptView
from tests.fixtures.storage_read import transcript_rows
from tests.gateway.test_resume_display_history import SUMMARY, _local_session, _resume

pytestmark = pytest.mark.usefixtures("authority_cwd_in_tmp")


def _turn(rng, n, size):
    """One user turn: a prompt, then tool calls with results, then a reply (ids unique per *n*)."""
    rows = [{'role': 'user', 'content': f'Q{n} ' + 'q' * rng.randrange(size)}]
    for call in range(rng.randrange(3)):
        rows.append({'role': 'assistant', 'content': '', 'tool_calls': [
            {'id': f'c{n}_{call}', 'type': 'function', 'function': {'name': 'terminal', 'arguments': '{"x": 1}'}}]})
        rows.append({'role': 'tool', 'tool_call_id': f'c{n}_{call}', 'content': f'T{n}.{call} ' + 't' * rng.randrange(size)})
    rows.append({'role': 'assistant', 'content': f'A{n} ' + 'a' * rng.randrange(size)})
    return rows


def _grow(db, physical, rng, turns, size):
    """A chat of *turns* turns with in-place compactions (carried tails), undone turns and merged prompts."""
    for n in range(turns):
        db.messages.append_batch(physical, [NewMessage.from_live(m) for m in _turn(rng, n, size)])
        roll = rng.random()
        live = transcript_rows(db, physical)
        if roll < 0.15 and len(live) > 4:
            tail = [{k: m[k] for k in ('role', 'content') if m.get(k) is not None} for m in live[-2:]
                    if m['role'] in ('user', 'assistant') and not m.get('tool_calls')]
            db.messages.compact(physical, [NewMessage.from_live(m) for m in [
                {'role': 'user', 'content': SUMMARY + f' {n}'}, *tail]], carried_tail_count=len(tail))
        elif roll < 0.22:
            target = next((m for m in reversed(live) if m['role'] == 'user'), None)
            if target is not None:
                for m in live:
                    if m['id'] >= target['id']:
                        db.messages.deactivate_message(physical, m['id'])
        elif roll < 0.27 and len(live) > 6:
            users = [m for m in live if m['role'] == 'user'][-2:]
            if len(users) == 2:
                db.messages.compact(physical, [NewMessage.from_live(m) for m in [
                    {'role': 'user', 'content': users[0]['content'] + '\n\n' + users[1]['content'],
                     'display_metadata': {'model_only': True}},
                    {'role': 'assistant', 'content': SUMMARY + f' merged {n}'},
                    {'role': 'user', 'content': f'after merge {n}'}]], carried_tail_count=1)


def _whole(monkeypatch):
    """Make ``read_display_window`` the whole display read, as the resume read it before."""
    from persistence.conversation.messages import DisplayWindow
    from persistence.sqlite.conversation.messages import SQLiteMessageRepository

    def whole(self, session_id, *, newest_bytes):
        return DisplayWindow(messages=self.read_conversation(session_id, ConversationRequest(
            view=TranscriptView.DISPLAY, include_lineage=True, include_row_ids=True)), exact_from=None)
    monkeypatch.setattr(SQLiteMessageRepository, 'read_display_window', whole)


@pytest.mark.asyncio
@pytest.mark.parametrize('seed', range(12))
async def test_the_windowed_resume_shows_what_the_whole_read_shows(tmp_path, monkeypatch, seed):
    from gateway import session_local_recovery as recovery
    rng = random.Random(seed)
    budget = rng.choice([6_000, 20_000, 60_000])
    monkeypatch.setattr(recovery, 'RESUME_HISTORY_BYTES', budget)
    authority, actor, ref, physical = await _local_session(tmp_path, monkeypatch)
    _grow(authority.persistence, physical, rng, turns=rng.randrange(30, 90), size=rng.choice([200, 1500, 4000]))
    from gateway import rpc_latency
    recovery._history_cache.clear()
    with rpc_latency.observe('session.resume', {'session_id': ref.session_id}):
        windowed = await _resume(authority, actor, ref, display_projection=True)
        stages = rpc_latency.current_stages()
    # Most seeds' archives outgrow the budget: those must be answered from the window alone.
    assert 'wide' not in stages or not windowed['messages'][0].get('archived_truncated'), stages
    with monkeypatch.context() as whole:
        _whole(whole)
        recovery._history_cache.clear()
        expected = await _resume(authority, actor, ref, display_projection=True)
    assert windowed['messages'] == expected['messages']
    assert windowed['display_messages'] == expected['display_messages']


@pytest.mark.asyncio
async def test_a_long_archive_is_read_only_as_far_as_the_budget_reaches(tmp_path, monkeypatch):
    """Before: every archived row was decoded and projected to keep the newest few MB of them."""
    from gateway import rpc_latency
    from gateway import session_local_recovery as recovery
    from persistence.sqlite.conversation._store import display_window, messages as store_messages
    monkeypatch.setattr(recovery, 'RESUME_HISTORY_BYTES', 50_000)
    authority, actor, ref, physical = await _local_session(tmp_path, monkeypatch)
    db = authority.persistence
    rng = random.Random(7)
    for generation in range(8):
        db.messages.append_batch(physical, [NewMessage.from_live(m) for n in range(40)
                                            for m in _turn(rng, generation * 100 + n, 1500)])
        db.messages.compact(physical, [NewMessage.from_live({'role': 'user', 'content': SUMMARY + f' {generation}'})])
    db.messages.append_batch(physical, [NewMessage.from_live(m) for n in range(5) for m in _turn(rng, 9000 + n, 300)])
    archived = len(db.messages.read_conversation(physical, ConversationRequest(
        view=TranscriptView.DISPLAY, include_lineage=True)))
    projected = []
    real = store_messages._rows_to_conversation

    def spy(holder, rows, **kwargs):
        projected.append(len(rows))
        return real(holder, rows, **kwargs)
    monkeypatch.setattr(store_messages, '_rows_to_conversation', spy)
    monkeypatch.setattr(display_window, '_rows_to_conversation', spy)
    recovery._history_cache.clear()
    with rpc_latency.observe('session.resume', {'session_id': ref.session_id}):
        reply = await _resume(authority, actor, ref)
        stages = rpc_latency.current_stages()
    assert reply['messages'][0].get('archived_truncated') and reply['messages'][-1]['content'].startswith('A9004')
    assert 'wide' not in stages, stages  # the window held what the budget keeps: no whole read after it
    assert max(projected) < archived // 4, (projected, archived)


@pytest.mark.asyncio
async def test_display_projection_runs_off_the_loop_thread(tmp_path, monkeypatch):
    """Main's TUI projection of every row of a long chat took ~300 ms of the loop on a resume."""
    from gateway import session_controls
    authority, actor, ref, physical = await _local_session(tmp_path, monkeypatch)
    rng = random.Random(3)
    authority.persistence.messages.append_batch(
        physical, [NewMessage.from_live(m) for n in range(10) for m in _turn(rng, n, 200)])
    loop_thread, threads = threading.get_ident(), []
    real = session_controls.display_projection

    def spy(*args, **kwargs):
        threads.append(threading.get_ident())
        return real(*args, **kwargs)
    monkeypatch.setattr(session_controls, 'display_projection', spy)
    reply = await _resume(authority, actor, ref, display_projection=True)
    assert reply['display_messages'] and threads, 'the projection did not run'
    assert loop_thread not in threads, 'display_projection ran on the loop thread'

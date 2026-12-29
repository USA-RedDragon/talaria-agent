import hashlib

import pytest

from persistence.conversation.messages import NewMessage
from tests.gateway.test_poll_reads import rpc
from tests.gateway.test_session_stored_reads import _append, _call, _compact_carrying_tail, _summary
from tests.gateway.test_session_stored_reads_bounds import _session

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures('authority_cwd_in_tmp')]


def key(row):
    identity = f"{row['role']}\0{row.get('text', '')}\0{row['row_id']}"
    return {'row_id': row['row_id'], 'hash': hashlib.sha256(identity.encode()).hexdigest()[:12]}


async def seek(owner, ref, **query):
    return await rpc(owner, 'session.transcript', ref.session_id, order='latest', seek=query)


async def test_seek_verifies_projected_key_before_reading_the_first_unread_window(tmp_path, monkeypatch):
    with _session(tmp_path, monkeypatch) as (db, _, owner, ref, target):
        try:
            _append(db, target, 'assistant', 'old 🌍')
            _append(db, target, 'assistant', 'hidden', display_kind='hidden')
            _append(db, target, 'user', 'second question')
            _append(db, target, 'assistant', 'new')
            rows = (await rpc(owner, 'session.transcript', ref.session_id))['rows']
            assert len(rows) == 3
            result = await seek(owner, ref, keys=[key(rows[0])], before=1, after=1)
            assert result['matched'] == 0 and result['next'] == key(rows[-1])
            assert result['rows'] == rows[1:] and result['has_before'] and not result['has_after']
            latest = await seek(owner, ref, keys=[key(rows[-1])])
            assert latest['revision'] == result['revision'] and latest['revision']
            assert latest['matched'] == 0 and not latest['rows'] and latest['next'] is None
            assert 'transcript-seek-v1' in (await rpc(owner, 'runtime.describe', None))['capabilities']
        finally:
            await owner.close()


async def test_history_uses_verified_anchor_or_its_nearest_surviving_predecessor(tmp_path, monkeypatch):
    with _session(tmp_path, monkeypatch) as (db, _, owner, ref, target):
        try:
            for i in range(5):
                _append(db, target, 'user', str(i), display_kind='hidden' if i == 2 else None)
            rows = (await rpc(owner, 'session.transcript', ref.session_id))['rows']
            anchor = key(rows[1])
            hit = await seek(owner, ref, anchor=anchor, before=1, after=1)
            assert hit['matched'] == 0 and hit['next'] == anchor and hit['rows'] == rows[:3]
            assert not hit['has_before'] and hit['has_after']
            for missing in ({**anchor, 'hash': 'changed'}, {**anchor, 'row_id': anchor['row_id'] + 1}):
                miss = await seek(owner, ref, anchor=missing, before=0, after=0)
                assert miss['matched'] == -1 and miss['next'] == anchor and miss['rows'] == rows[1:2]
                assert miss['has_before'] and miss['has_after']
        finally:
            await owner.close()


async def test_deep_compaction_uses_verified_trail_and_seeks_past_tool_runs(tmp_path, monkeypatch):
    from persistence.sqlite.conversation._store import stored_reads

    with _session(tmp_path, monkeypatch) as (db, _, owner, ref, target):
        try:
            for i in range(3):
                _append(db, target, 'user', f'question {i}')
                _append(db, target, 'assistant', f'answer {i}')
            old = (await rpc(owner, 'session.transcript', ref.session_id))['rows']
            _compact_carrying_tail(db, target, _summary('## Goal\ncontinue', 4))
            current = (await rpc(owner, 'session.transcript', ref.session_id))['rows']
            assert current[-1]['row_id'] != old[-1]['row_id'] and current[-3]['row_kind'] == 'compaction'
            db.messages.append_batch(target, [NewMessage(role='assistant', content='', tool_calls=(
                {'id': f'call{i}', 'type': 'function', 'function': {'name': 'terminal', 'arguments': '{}'}},
            )) for i in range(60)])
            _append(db, target, 'assistant', 'answer 3')
            db.messages.append_batch(target, [NewMessage(role='assistant', content=f'new {i}') for i in range(20010)])
            original, reads = stored_reads.transcript_segment_page, []

            def counted(*args, **kwargs):
                result = original(*args, **kwargs)
                reads.append(len(result[0]))
                return result

            monkeypatch.setattr(stored_reads, 'transcript_segment_page', counted)
            result = await seek(owner, ref, keys=[key(old[-1]), key(old[3]), key(old[1])], before=2, after=0)
            assert result['matched'] == 1 and result['next'] == key(current[-1])
            assert result['rows'] == current[-3:] and result['has_before'] and result['has_after']
            assert sum(reads) < 250
            reads.clear()
            missing = await seek(owner, ref, keys=[key(old[-1])])
            assert missing['matched'] == -1 and missing['next'] == key(old[1])
            after = await seek(owner, ref, keys=[key(current[-1])])
            assert after['next']['row_id'] == current[-1]['row_id'] + 61
            assert len(reads) < 10
        finally:
            await owner.close()


@pytest.mark.parametrize('mode', ['pooled', 'fallback'])
async def test_growth_between_verification_and_unread_uses_one_revision(tmp_path, monkeypatch, mode):
    from tests.gateway.test_session_transcript_snapshot import _read_path
    from persistence.sqlite.conversation._store import stored_reads

    with _session(tmp_path, monkeypatch) as (db, _, owner, ref, target):
        try:
            _read_path(monkeypatch, db, mode)
            _append(db, target, 'assistant', 'seen')
            marker = key((await rpc(owner, 'session.transcript', ref.session_id))['rows'][0])
            query = dict(keys=[marker], before=1, after=1)
            start = await seek(owner, ref, **query)
            original, writes = stored_reads.transcript_reply_slot, []

            def racing(*args, **kwargs):
                if not writes:
                    _append(db, target, 'assistant', 'grew')
                    writes.append(True)
                return original(*args, **kwargs)

            monkeypatch.setattr(stored_reads, 'transcript_reply_slot', racing)
            during = await seek(owner, ref, **query)
            end = await seek(owner, ref, **query)
            assert writes and start['revision'] != end['revision']
            assert start['next'] is None and end['next'] == key(end['rows'][-1])
            assert [r['text'] for r in end['rows']] == ['seen', 'grew']
            assert during == (start if mode == 'pooled' else end)
        finally:
            await owner.close()


async def test_baseline_compares_milliseconds_and_rejects_ambiguous_requests(tmp_path, monkeypatch):
    with _session(tmp_path, monkeypatch) as (db, _, owner, ref, target):
        try:
            for ts in (100.2509, 100.2511):
                _append(db, target, 'assistant', str(ts), timestamp=ts)
            rows = (await rpc(owner, 'session.transcript', ref.session_id))['rows']
            result = await seek(owner, ref, since_ms=100250)
            assert result['matched'] == -1 and result['next'] == key(rows[1]) and result['rows'] == []
            assert (await seek(owner, ref, since_ms=100251))['next'] is None
            for invalid in (None, {}, {'keys': []}, {'keys': [key(rows[0])] * 18}, {'since_ms': True},
                            {'anchor': key(rows[0]), 'since_ms': 0}, {'before': 501, 'since_ms': 0},
                            {'since_ms': 0, 'extra': 2}, {'keys': [{'row_id': False, 'hash': 'no'}]}):
                reply = await _call(owner, 'session.transcript', session_id=ref.session_id, order='latest', seek=invalid)
                assert reply['error']['data']['reason'] == 'invalid_params'
        finally:
            await owner.close()


async def test_rotated_history_resolves_keys_in_the_display_lineage(tmp_path, monkeypatch):
    from gateway.session_authority import initialize_session_authority
    from tests.gateway.test_session_stored_reads import _legacy_owner, _native

    store, _, runner = _legacy_owner(tmp_path, monkeypatch)
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='owner')
    native = _native(authority, tmp_path, 'native')
    try:
        rows = (await rpc(native, 'session.transcript', 'old-tui'))['rows']
        result = await rpc(native, 'session.transcript', 'old-tui', order='latest',
                           seek={'keys': [key(rows[1])], 'before': 3, 'after': 1})
        assert result['matched'] == 0 and result['next'] == key(rows[-1]) and result['rows'] == rows
    finally:
        await native.close()
        store.close_all_db_handles()


async def test_seek_respects_the_parent_child_boundary(tmp_path, monkeypatch):
    from tests.gateway.test_session_subagent_transcript_scope import _seed_child

    with _session(tmp_path, monkeypatch) as (db, _, owner, ref, target):
        try:
            _append(db, target, 'assistant', 'parent')
            _seed_child(db, target, 'brief')
            _append(db, 'child', 'assistant', 'child reply')
            result = await rpc(owner, 'session.transcript', ref.session_id, subagent_id='sa-0-scoped',
                               order='latest', seek={'since_ms': 0, 'before': 2})
            assert [r['text'] for r in result['rows']] == ['brief', 'child reply']
            assert result['next'] == key(result['rows'][-1])
            unavailable = await rpc(owner, 'session.transcript', ref.session_id, subagent_id='foreign',
                                    order='latest', seek={'since_ms': 0, 'before': 2})
            assert not unavailable['available'] and not unavailable['rows'] and unavailable['revision']
            assert unavailable['matched'] == -1 and unavailable['next'] is None
            assert not unavailable['has_before'] and not unavailable['has_after']
        finally:
            await owner.close()


async def test_large_history_anchor_leaves_room_for_progress(tmp_path, monkeypatch):
    from gateway import session_stored_reads as pages

    monkeypatch.setattr(pages, 'PAGE_BYTES', 4096)
    with _session(tmp_path, monkeypatch) as (db, _, owner, ref, target):
        try:
            for i in range(3):
                _append(db, target, 'assistant', str(i) * 3500)
            newest = (await rpc(owner, 'session.transcript', ref.session_id, order='latest'))['rows'][-1]
            result = await seek(owner, ref, anchor=key(newest), before=2, after=0)
            assert len(result['rows']) == 2 and result['rows'][-1] == newest
            assert pages._size(result['rows']) <= 2 * pages.PAGE_BYTES
            assert result['has_before'] and not result['has_after']
        finally:
            await owner.close()


async def test_rotation_after_authorization_does_not_return_the_retired_tip(tmp_path, monkeypatch):
    from gateway import session_stored_reads
    from gateway.session_authority import initialize_session_authority
    from tests.gateway.test_session_stored_reads import _legacy_owner, _native
    from tests.gateway.test_session_transcript_poll import _rotate

    store, db, runner = _legacy_owner(tmp_path, monkeypatch)
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='owner')
    native = _native(authority, tmp_path, 'native')
    try:
        rows = (await rpc(native, 'session.transcript', 'old-tui'))['rows']
        original = session_stored_reads._readable_target
        targets = []

        async def rotate(*args):
            target = await original(*args)
            if not targets:
                _rotate(db, 'tui-tip', 'tui-tip-2', {'role': 'assistant', 'content': 'new tip'})
            targets.append(target)
            return target

        monkeypatch.setattr(session_stored_reads, '_readable_target', rotate)
        result = await rpc(native, 'session.transcript', 'old-tui', order='latest',
                           seek={'keys': [key(rows[-1])], 'before': 0, 'after': 0})
        assert result['matched'] == 0 and [r['text'] for r in result['rows']] == ['new tip']
    finally:
        await native.close()
        store.close_all_db_handles()

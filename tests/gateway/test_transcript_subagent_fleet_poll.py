import time
from types import SimpleNamespace

import pytest

from tests.fixtures.legacy_seed import append_message, create_session, end_session
from tests.gateway.test_poll_reads import rpc
from tests.gateway.test_session_list_deep_limit import _native
from tests.gateway.test_session_list_scale import _statements

ACTIVE = 100
IDLE = 20


@pytest.fixture(autouse=True)
def _clean_registry():
    from tools import delegate_tool_registry as registry
    with registry._active_subagents_lock:
        saved = dict(registry._active_subagents)
        registry._active_subagents.clear()
    yield registry
    with registry._active_subagents_lock:
        registry._active_subagents.clear()
        registry._active_subagents.update(saved)


def _fleet(db, registry):
    for n in range(ACTIVE):
        sid = f'live{n:03d}'
        create_session(db, sid, source='subagent', parent_session_id='chat0000',
                       model_config={'_subagent_id': f'sa-{n}', '_delegate_from': 'chat0000'})
        for step in range(30):
            append_message(db, sid, 'user' if step % 2 else 'assistant', f'{sid} step {step} ' + 'x' * 200)
        registry._active_subagents[f'sa-{n}'] = {
            'subagent_id': f'sa-{n}', 'parent_id': None, 'depth': 0, 'goal': f'goal {n}', 'context': f'context {n}',
            'status': 'running', 'owner_agent_session_id': 'chat0000',
            'agent': SimpleNamespace(session_id=sid, _session_db=db)}
    for n in range(IDLE):
        sid = f'done{n:03d}'
        create_session(db, sid, source='subagent', parent_session_id='chat0000',
                       model_config={'_subagent_id': f'sa-idle-{n}', '_delegate_from': 'chat0000',
                                     '_delegate_goal': f'goal {n}', '_delegate_context': f'context {n}'})
        for step in range(30):
            append_message(db, sid, 'user' if step % 2 else 'assistant', f'{sid} step {step} ' + 'x' * 200)
        end_session(db, sid, 'completed')
    return [f'sa-{n}' for n in range(ACTIVE)] + [f'sa-idle-{n}' for n in range(IDLE)]


async def _poll(client, subagent_id, cursor):
    options = {'subagent_id': subagent_id, 'limit': 200, 'order': 'oldest', 'tool_details': 8192}
    if cursor:
        options['cursor'] = cursor
    return await rpc(client, 'session.transcript', 'chat0000', **options)


@pytest.fixture
def serialized(monkeypatch):
    import gateway.session_controls as controls
    rows = []
    original = controls.display_projection

    def counted(messages, *args, **kwargs):
        projected = original(messages, *args, **kwargs)
        rows.append(len(projected))
        return projected
    monkeypatch.setattr(controls, 'display_projection', counted)
    return rows


@pytest.mark.asyncio
async def test_hub_fleet_poll_reads_only_what_changed(tmp_path, monkeypatch, _clean_registry, serialized):
    from gateway import session_ancillary

    checked = []
    original = session_ancillary._owned_by_lineage

    def counted(*args):
        checked.append(1)
        return original(*args)

    monkeypatch.setattr(session_ancillary, '_owned_by_lineage', counted)
    store, client = await _native(tmp_path, monkeypatch, 1)
    db = store.persistence
    try:
        await rpc(client, 'session.resume', 'chat0000')
        ids = _fleet(db, _clean_registry)
        cursors = {}
        for subagent_id in ids:
            page = await _poll(client, subagent_id, None)
            assert len(page['rows']) == 30 and page['available'], subagent_id
            cursors[subagent_id] = page['next_cursor']
        checked.clear()
        per_poll, cpu = {'idle': [], 'active': []}, {'idle': 0.0, 'active': 0.0}
        scans = 0
        create_session(db, 'noise000', source='cli')
        with _statements(monkeypatch) as statements:
            for round_ in range(3):
                for n in range(ACTIVE):
                    append_message(db, f'live{n:03d}', 'assistant', f'round {round_} live{n:03d}')
                for subagent_id in ids:
                    kind = 'idle' if subagent_id.startswith('sa-idle') else 'active'
                    if kind == 'idle':
                        append_message(db, 'noise000', 'user', f'noise {round_} {subagent_id}')
                        statements.clear()
                    serialized.clear()
                    started = time.process_time()
                    page = await _poll(client, subagent_id, cursors[subagent_id])
                    cpu[kind] += time.process_time() - started
                    cursors[subagent_id] = page['next_cursor']
                    sql = len(statements)
                    scans += sum("WHERE source = 'subagent' AND json_extract" in sql for sql in statements)
                    statements.clear()
                    per_poll[kind].append((sql, sum(serialized)))
                    assert not page['reset']
                    assert [row['text'] for row in page['rows']] == (
                        [] if kind == 'idle' else [f'round {round_} live{int(subagent_id[3:]):03d}'])
        polls = {kind: len(values) for kind, values in per_poll.items()}
        print(f"fleet poll: idle {cpu['idle'] / polls['idle'] * 1000:.2f} ms/poll"
              f" active {cpu['active'] / polls['active'] * 1000:.2f} ms/poll"
              f" idle sql max {max(s for s, _ in per_poll['idle'])}"
              f" active sql max {max(s for s, _ in per_poll['active'])}"
              f" active rows max {max(r for _, r in per_poll['active'])}")
        assert len(checked) <= polls['active']
        assert scans == 0
        assert max(sql for sql, _ in per_poll['idle']) <= 2
        assert max(sql for sql, _ in per_poll['active']) <= 16
        assert all(rows == 0 for _, rows in per_poll['idle'])
        assert all(rows <= 1 for _, rows in per_poll['active'])
    finally:
        await client.close()
        store.close_all_db_handles()

async def _rows(client, subagent_id):
    page, rows = await _poll(client, subagent_id, None), []
    while True:
        rows += [row['text'] for row in page['rows']]
        if not page['next_cursor'] or not page['rows']:
            return page, rows
        page = await _poll(client, subagent_id, page['next_cursor'])


@pytest.mark.asyncio
@pytest.mark.parametrize('race_site', ['pane', 'child_reads'])
async def test_a_pane_never_publishes_a_parent_removed_from_its_child_lineage(tmp_path, monkeypatch, _clean_registry,
                                                                           race_site):
    from gateway import session_transcript_subagent as subagent
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    from tests.fixtures.storage_holder import raw_holder

    store, client = await _native(tmp_path, monkeypatch, 1)
    db = store.persistence
    try:
        await rpc(client, 'session.resume')
        config = {'_subagent_id': 'moving', '_delegate_from': 'chat0000'}
        create_session(db, 'child-root', source='subagent', parent_session_id='chat0000', model_config=config)
        append_message(db, 'child-root', 'assistant', 'old lineage')
        db.lineage.publish_compression_child('child-root', CompressionChild(
            session_id='child-tip', source='subagent', model_config=(
                config if race_site == 'pane' else {'_delegate_from': 'chat0000'})),
            [NewMessage(role='assistant', content='tip only')], require_compression_lease=False)
        _clean_registry._active_subagents['moving'] = {
            'subagent_id': 'moving', 'owner_agent_session_id': 'chat0000',
            'agent': SimpleNamespace(session_id='child-tip', _session_db=db)}
        method = '_pane' if race_site == 'pane' else '_child_reads'
        original = getattr(subagent, method)
        changed = []

        def race(*args):
            got = original(*args)
            lineage = got[3] if race_site == 'pane' else got[0]
            if not changed and 'child-tip' in lineage:
                assert 'child-root' in lineage
                raw_holder(db)._execute_write(lambda conn: conn.execute(
                    "UPDATE sessions SET model_config = NULL WHERE id = 'child-tip'"))
                changed.append(True)
            return got

        monkeypatch.setattr(subagent, method, race)
        for _ in range(2):
            page = await _poll(client, 'moving', None)
            assert [row['text'] for row in page['rows']] == ['tip only']
        assert changed == [True]
    finally:
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_cached_pane_follows_child_add_finish_delete_rename_and_appends(tmp_path, monkeypatch, _clean_registry):
    from tests.fixtures.storage_holder import raw_holder
    store, client = await _native(tmp_path, monkeypatch, 1)
    db = store.persistence
    write = raw_holder(db)._execute_write
    try:
        await rpc(client, 'session.resume', 'chat0000')
        _fleet(db, _clean_registry)
        page = await _poll(client, 'sa-idle-2', None)
        assert page['available'] and len(page['rows']) == 30 and page['goal'] == 'goal 2'
        idle_cursor = page['next_cursor']
        live_cursor = (await _poll(client, 'sa-5', None))['next_cursor']

        assert not (await _poll(client, 'sa-new', None))['available']
        create_session(db, 'new000', source='subagent', parent_session_id='chat0000',
                       model_config={'_subagent_id': 'sa-new', '_delegate_from': 'chat0000', '_delegate_goal': 'NEW'})
        append_message(db, 'new000', 'user', 'brief for new')
        end_session(db, 'new000', 'completed')
        page = await _poll(client, 'sa-new', None)
        assert page['available'] and page['goal'] == 'NEW' and [r['text'] for r in page['rows']] == ['brief for new']

        append_message(db, 'done002', 'assistant', 'late reply')
        page = await _poll(client, 'sa-idle-2', idle_cursor)
        assert [r['text'] for r in page['rows']] == ['late reply']
        idle_cursor = page['next_cursor']
        assert (await _poll(client, 'sa-idle-2', idle_cursor))['rows'] == []

        write(lambda conn: conn.execute(
            "UPDATE sessions SET title = 'renamed', model_config = json_set(model_config, '$._delegate_goal', 'RENAMED')"
            " WHERE id = 'done002'"))
        assert (await _poll(client, 'sa-idle-2', idle_cursor))['goal'] == 'RENAMED'

        with _clean_registry._active_subagents_lock:
            _clean_registry._active_subagents.pop('sa-5')
        end_session(db, 'live005', 'completed')
        page = await _poll(client, 'sa-5', live_cursor)
        assert page['available'] and not page['running'] and page['child_session_id'] == 'live005'

        write(lambda conn: conn.execute(
            "UPDATE messages SET active = 0, compacted = 1 WHERE session_id = 'done002' AND id IN"
            " (SELECT id FROM messages WHERE session_id = 'done002' ORDER BY id LIMIT 5)"))
        _, compacted = await _rows(client, 'sa-idle-2')
        _, fresh = await _rows(client, 'sa-idle-2')
        assert compacted == fresh

        write(lambda conn: conn.execute("DELETE FROM messages WHERE session_id = 'done002'"))
        page, rows = await _rows(client, 'sa-idle-2')
        assert rows == []

        write(lambda conn: conn.execute("DELETE FROM sessions WHERE id = 'done002'"))
        assert not (await _poll(client, 'sa-idle-2', idle_cursor))['available']
        create_session(db, 'done002b', source='subagent', parent_session_id='chat0000',
                       model_config={'_subagent_id': 'sa-idle-2', '_delegate_from': 'chat0000', '_delegate_goal': 'AGAIN'})
        page = await _poll(client, 'sa-idle-2', None)
        assert page['available'] and page['child_session_id'] == 'done002b' and page['goal'] == 'AGAIN'
    finally:
        await client.close()
        store.close_all_db_handles()


def _uncached(db, subagent_id):
    from persistence.sqlite._schema_ddl import _sql_json_extract
    from tests.fixtures.storage_holder import raw_holder
    rows = raw_holder(db)._read_all(
        "SELECT id FROM sessions WHERE source = 'subagent' AND "
        f"{_sql_json_extract('model_config', '$._subagent_id')} = ? ORDER BY started_at DESC, id DESC", (subagent_id,))
    return tuple(row['id'] for row in rows)


@pytest.mark.asyncio
async def test_subagent_session_ids_match_an_uncached_scan_across_changes(tmp_path, monkeypatch):
    from tests.fixtures.storage_holder import raw_holder
    store, client = await _native(tmp_path, monkeypatch, 1)
    db = store.persistence
    try:
        def child(sid, subagent_id, parent='chat0000'):
            create_session(db, sid, source='subagent', parent_session_id=parent,
                           model_config={'_subagent_id': subagent_id, '_delegate_from': 'chat0000'})

        def check(*subagent_ids):
            for subagent_id in subagent_ids:
                assert db.sessions.subagent_session_ids(subagent_id, '_subagent_id') == _uncached(db, subagent_id)

        for n in range(5):
            child(f'c{n}', f'sa-{n}')
        check('sa-0', 'sa-3', 'sa-missing')
        child('c0b', 'sa-0', parent='c0')
        check('sa-0', 'sa-missing')
        child('cm', 'sa-missing')
        check('sa-missing', 'sa-0')
        delete = raw_holder(db)._execute_write
        delete(lambda conn: conn.execute("DELETE FROM sessions WHERE id = 'cm'"))
        check('sa-missing')
        child('cn', 'sa-missing')
        check('sa-missing')
        delete(lambda conn: conn.execute("DELETE FROM sessions WHERE id = 'c3'"))
        check('sa-3', 'sa-0')
        delete(lambda conn: conn.execute("DELETE FROM sessions WHERE id = 'cn'"))
        child('cr', 'sa-3')
        check('sa-3', 'sa-missing')
    finally:
        await client.close()
        store.close_all_db_handles()

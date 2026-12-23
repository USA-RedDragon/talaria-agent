"""The admission-start editor MCP re-check is best-effort, bounded and runs only for an authorized head.

The drain re-checks an editor session's held MCP servers before it claims the FIFO head
(``refreeze_editor_mcp``). Nothing that check raises may pause or kill the drain, every held
server is re-listed under one shared bound, and a head the drain refuses never reaches it.
"""
import asyncio
import json
import time
from types import SimpleNamespace

import pytest

from gateway.config import Platform
from persistence.core.errors import AuthorityRefusal
from tests.gateway.test_session_authority_cancel_settlement import REF, _authority, _submit
from tests.waiting import async_wait_until


def _local_authority(tmp_path, monkeypatch):
    from gateway import session_local_recovery
    db, authority = _authority(tmp_path, monkeypatch, platform=Platform.LOCAL)
    async def restore(_authority, _sid, _live):
        return None

    monkeypatch.setattr(session_local_recovery, 'restore_for_claim', restore)
    return db, authority


@pytest.mark.asyncio
@pytest.mark.parametrize('error', [AuthorityRefusal('session_busy'), OSError('editor server crashed')],
                         ids=['runtime-store-error', 'other-exception'])
async def test_a_failing_editor_mcp_probe_does_not_stop_the_admission(tmp_path, monkeypatch, error):
    from gateway import session_finite, session_local_mcp, session_policy
    db, authority = _local_authority(tmp_path, monkeypatch)
    # An editor session whose borrowed servers the probe re-checks; the probe itself fails.
    data = {'scope': 'editor-session:probe', 'schemas': {}, 'names': {'0': 'editor_probe_0'}}
    authority._local_editor_mcp = {data['scope']: [{'name': 'probe'}]}
    monkeypatch.setattr(authority.persistence.bindings, 'receipt', lambda sid: SimpleNamespace(policy='frozen'))
    monkeypatch.setattr(session_policy, 'restore_policy',
                        lambda saved: SimpleNamespace(editor_mcp_json=json.dumps(data), cwd=str(tmp_path)))

    def failing_probe(*args, **kwargs):
        raise error
    monkeypatch.setattr(session_local_mcp, '_borrowed', failing_probe)
    executed = []

    async def execute(authority, ref, row):
        executed.append(row['request_id'])
        return 'done'
    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)
    with db:
        await _submit(authority, 'work')
        await async_wait_until(lambda: executed, timeout=10, what='the head to run past the failed probe')
    assert executed == ['work']


@pytest.mark.asyncio
async def test_a_refused_head_triggers_no_editor_mcp_probe(tmp_path, monkeypatch):
    from gateway import session_local_mcp
    db, authority = _local_authority(tmp_path, monkeypatch)
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    probed = []

    async def refreeze(authority, ref, live):
        probed.append(ref.session_id)
    monkeypatch.setattr(session_local_mcp, 'refreeze_editor_mcp', refreeze)
    live = authority.sessions['s']
    with db:
        await _submit(authority, 'refused')
        # The submitter no longer owns the session's source: check_local_input refuses the head.
        live.source = SimpleNamespace(platform=Platform.LOCAL, user_id='someone-else')
        with pytest.raises(AuthorityRefusal, match='permission_denied'):
            await authority._claim_next(REF, live)
        assert probed == []
        live.source = SimpleNamespace(platform=Platform.LOCAL, user_id='human')
        row, _ = await authority._claim_next(REF, live)
    assert row and probed == ['s'], 'an authorized head is still re-checked'


@pytest.mark.asyncio
@pytest.mark.parametrize('outcome', ['start', 'revoked', 'cancelled'])
async def test_every_list_changes_but_only_the_reauthorized_head_starts(tmp_path, monkeypatch, outcome):
    import sys
    from gateway import session_local_mcp, session_operator
    from gateway.session_authorities import owner_scope
    from gateway.session_local import create_local_session
    from gateway.session_policy import policy_for_source
    from tests.gateway.test_session_subagent_finished_roster import _two_chats

    # Persist the list count across rediscovery (which starts a fresh server).
    counter = tmp_path / 'lists'
    counter.write_text('0')
    peer = '''import json, sys
from pathlib import Path
count = Path(sys.argv[1])
for line in sys.stdin:
    r = json.loads(line)
    if 'id' not in r: continue
    if r['method'] == 'initialize':
        result = {'protocolVersion': r['params']['protocolVersion'], 'capabilities': {'tools': {}},
                  'serverInfo': {'name': 'changing', 'version': '1'}}
    elif r['method'] == 'tools/list':
        count.write_text(str(int(count.read_text()) + 1))
        result = {'tools': [{'name': 'echo', 'description': 'version-' + count.read_text(),
                             'inputSchema': {'type': 'object', 'properties': {}}}]}
    else: result = {}
    print(json.dumps({'jsonrpc': '2.0', 'id': r['id'], 'result': result}), flush=True)
'''
    spec = {'name': 'changing', 'command': sys.executable, 'args': ['-c', peer, str(counter)], 'env': []}
    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, *_):
        with owner_scope(authority):
            ref = create_local_session(authority, connection.actor, dict(
                request_id='editor', source='acp', cwd=str(tmp_path), model='default-a', toolsets=[],
                editor={'mcp_servers': [spec], 'edit_approval_policy': 'ask'}))
        sid = ref.session_id
        live = authority.sessions[sid]
        admissions = authority.persistence.admissions
        head, _ = admissions.admit(
            epoch=authority.epoch, principal_id=connection.actor.subject, session_id=sid,
            request_id='head', payload={'text': 'mine'})
        follower, _ = admissions.admit(
            epoch=authority.epoch, principal_id='someone-else', session_id=sid,
            request_id='follower', payload={'text': 'not mine'})
        checked, probes = [], []
        check = session_operator.check_local_input
        refreeze = session_local_mcp.refreeze_editor_mcp

        async def refresh(authority, ref, live):
            probes.append(ref.session_id)
            await refreeze(authority, ref, live)
            if outcome == 'cancelled':
                admissions.cancel(epoch=authority.epoch, admission_id=head.admission_id)

        def authorize(authority, ref, row):
            check(authority, ref, row)
            checked.append(policy_for_source(authority.runner, live.source).editor_mcp_json)
            if outcome == 'revoked' and len(checked) == 2:
                raise AuthorityRefusal('permission_denied')

        monkeypatch.setattr(session_local_mcp, 'refreeze_editor_mcp', refresh)
        monkeypatch.setattr(session_operator, 'check_local_input', authorize)
        if outcome == 'revoked':
            with pytest.raises(AuthorityRefusal, match='permission_denied'):
                await authority._claim_next(ref, live)
            assert admissions.get(admission_id=head.admission_id).status == 'queued'
        elif outcome == 'cancelled':
            row, _ = await authority._claim_next(ref, live)
            assert row is False and len(checked) == 1
            with pytest.raises(AuthorityRefusal, match='permission_denied'):
                await authority._claim_next(ref, live)  # the follower needs its own authorization
        else:
            row, _ = await authority._claim_next(ref, live)
            assert row and row['admission_id'] == head.admission_id
        assert admissions.get(admission_id=follower.admission_id).status == 'queued'
        assert probes == [sid]
        if outcome != 'cancelled':
            assert len(checked) == 2 and checked[0] != checked[1]
            assert 'version-' + counter.read_text() in checked[1]


@pytest.fixture
def mcp_loop():
    from tools import mcp_tool_loop
    mcp_tool_loop._ensure_mcp_loop()
    yield
    mcp_tool_loop._stop_mcp_loop()


def test_held_servers_are_relisted_together_under_one_bound(monkeypatch, mcp_loop):
    """Two held servers that never answer cost one bound, not one each: each list only gets past
    its rendezvous while the other's is in flight too."""
    from gateway import session_local_mcp
    from tools import mcp_tool
    from tools.mcp_tool_scope import _server_key
    bound = 2
    monkeypatch.setattr(session_local_mcp, '_RELIST_TIMEOUT', bound)
    scope, names = 'editor-session:slow', {0: 'editor_a', 1: 'editor_b'}
    started, met = [asyncio.Event(), asyncio.Event()], []

    def server(i):
        async def list_tools():
            started[i].set()
            await started[1 - i].wait()
            met.append(i)
            await asyncio.Event().wait()  # never answers
        return SimpleNamespace(name=names[i], _rpc_lock=asyncio.Lock(), _tools=[],
                               session=SimpleNamespace(list_tools=list_tools))
    for i, name in names.items():
        monkeypatch.setitem(mcp_tool._servers, _server_key(name, scope), server(i))
    began = time.monotonic()
    assert session_local_mcp._live_tools_changed(scope, names) is False  # unanswered counts as unchanged
    elapsed = time.monotonic() - began
    assert sorted(met) == [0, 1], 'the re-lists ran one after another'
    assert elapsed < 2 * bound, elapsed

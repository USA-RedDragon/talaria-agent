"""A scheduled run's chat receives its steps before the worker returns."""
import asyncio
from types import SimpleNamespace

import pytest

from tests.gateway.fixtures.storage_handles import close_storage_handles


@pytest.mark.asyncio
async def test_cron_streams_on_its_own_running_claim(tmp_path, monkeypatch):
    from cron import jobs, scheduler
    from gateway import session_cron
    from gateway.session_authority import admission_row
    from gateway.session_contract import SessionRef
    from tests.fakes.cron_owner import admit_fire, cron_owner
    import run_agent

    owner = cron_owner(tmp_path, monkeypatch)
    monkeypatch.setattr(jobs, 'get_job', lambda jid: {'id': jid, 'prompt': 'check'})
    sid, _ = await admit_fire(owner, 'job', running=True)
    ref = SessionRef(owner.profile_id, sid)
    live = owner.sessions[sid]
    row = admission_row(owner.persistence.admissions.claim(epoch=owner.epoch, session_id=sid))
    owner._stamp_claim(ref, live, row)
    policy = owner.runner.adapters[live.source.platform].policies[sid]
    frames = []
    live.event_stream.observers.add(lambda f: frames.append(f['params']))
    agent = SimpleNamespace(session_id=sid, close=lambda: None)
    monkeypatch.setattr(run_agent, 'AIAgent', lambda **kw: agent)
    monkeypatch.setattr(scheduler, '_resolve_cron_agent_setup', lambda *a: scheduler._CronAgentSetup(runtime={}))
    reached, release = asyncio.Event(), asyncio.Event()
    loop = asyncio.get_running_loop()

    def run(*args, **kwargs):
        for name, values, options in [
            ('stream_delta_callback', ('Checking now.',), {}),
            ('tool_start_callback', ('c', 'terminal', {}), {}),
            ('tool_complete_callback', ('c', 'terminal', {}, 'done'), {}),
            ('tool_progress_callback', ('subagent.start',), {'subagent_id': 'sa-child'}),
            ('interim_assistant_callback', ('Checked.',), {}),
        ]:
            if callback := getattr(agent, name, None):
                callback(*values, **options)
        loop.call_soon_threadsafe(reached.set)
        asyncio.run_coroutine_threadsafe(release.wait(), loop).result(timeout=10)
        return {'final_response': 'ok'}

    agent.run_conversation = run
    task = asyncio.create_task(session_cron.execute(owner, ref, row, policy))
    try:
        await asyncio.wait_for(reached.wait(), 8)
        assert not task.done()
        seen = {f['type']: f['payload'] for f in frames if f['session_id'] == sid
                and f.get('admission_id') == row['admission_id']}
        assert seen['message.delta']['text'] == 'Checking now.'
        assert seen['tool.start']['tool_id'] == seen['tool.complete']['tool_id'] == 'c'
        assert seen['tool.complete']['result'] == 'done'
        assert seen['subagent.start']['subagent_id'] == 'sa-child'
        assert seen['message.interim']['text'] == 'Checked.'
        assert {f['type'] for f in live.event_stream.turn_for(row['generation'])} >= seen.keys()
    finally:
        release.set()
        await task
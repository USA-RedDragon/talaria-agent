"""The hub's Scheduled form talks to the dashboard as the backend operator."""
import pytest
from fastapi import HTTPException

from hermes_cli.web_models import CronJobCreate, CronJobUpdate
from hermes_cli.web_routers import cron
from tests.hermes_cli.test_web_server_cron_profiles import isolated_profiles


@pytest.mark.asyncio
@pytest.mark.parametrize('preview', [False, True])
async def test_hub_saves_its_paused_draft_then_resumes(isolated_profiles, preview):
    profile = 'worker_alpha'
    job = await cron.create_cron_job(CronJobCreate(
        name='Talaria draft', prompt='Draft', schedule='every 1h', deliver='local',
        paused=True, paused_reason='Talaria draft: not saved yet'), profile)
    jid = job['id']

    async def put(**fields):
        return await cron.update_cron_job(jid, CronJobUpdate(updates=fields), profile)

    assert not job['enabled']
    if preview:
        claimed = await put(talaria_owner='alice')
        assert claimed['talaria_owner'] == 'alice'
        with pytest.raises(HTTPException, match='owner'):
            await put(talaria_owner='bob')
    saved = await put(name='Daily report', prompt='Report', schedule='every 1d', deliver='local',
                      talaria_owner='alice', talaria_results='hub', paused_reason=None)
    assert not saved['enabled']
    await cron.resume_cron_job(jid, profile)
    stored = await cron.get_cron_job(jid, profile)
    assert stored['enabled'] and stored['paused_reason'] is None
    assert stored['talaria_owner'] == 'alice' and stored['talaria_results'] == 'hub'
    assert (await put(talaria_results='topic', deliver='local'))['talaria_results'] == 'topic'
    for bad in ({'talaria_owner': 'bob'}, {'talaria_owner': ''}, {'talaria_results': 'origin'},
                {'talaria_results': []}, {'paused_reason': 'forged'}, {'paused_reason': None}):
        with pytest.raises(HTTPException) as exc:
            await put(**bad)
        assert exc.value.status_code == 400
    assert (await cron.get_cron_job(jid, profile))['talaria_owner'] == 'alice'

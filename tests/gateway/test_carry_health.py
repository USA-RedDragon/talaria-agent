import asyncio
import threading
import time
from contextlib import asynccontextmanager

import httpx
import pytest

from gateway.run_api import start_gateway_api, stop_gateway_api
from tests.gateway.test_session_subagent_finished_roster import _child, _two_chats


@asynccontextmanager
async def _listener(runner):
    runner.session_runtime_descriptor['state'] = 'ready'
    handle = await start_gateway_api(runner)
    try:
        async with httpx.AsyncClient(base_url=handle.api_origin, trust_env=False) as client:
            assert (await client.get('/api/health')).status_code == 200
            yield client
    finally:
        await stop_gateway_api(handle)


@pytest.mark.asyncio
@pytest.mark.parametrize('method', ['subagent.list', 'process.list'])
async def test_health_during_finished_page_and_live_listing(tmp_path, monkeypatch, method):
    from gateway import session_finished_subagents
    from tools import process_registry_results

    async with _two_chats(tmp_path, monkeypatch) as (conn, authority, ref, _, sid, _):
        _child(authority.persistence, 'old', sid, 'sa-old', 'finished')
        module, name = ((session_finished_subagents, '_row') if method == 'subagent.list'
                        else (process_registry_results, 'retained_page'))
        read = getattr(module, name)
        started, release = threading.Event(), threading.Event()
        checking = asyncio.Event()
        controls = authority.sessions[ref.session_id].controls
        background = controls.has_background

        def slow_page(*args, **kwargs):
            started.set()
            release.wait(3)
            return read(*args, **kwargs)

        def check(*args):
            checking.set()
            return background(*args)

        monkeypatch.setattr(module, name, slow_page)
        monkeypatch.setattr(controls, 'has_background', check)
        async with _listener(authority.runner) as client:
            page = asyncio.create_task(conn.dispatch({'id': 1, 'method': method, 'params': {'session_id': ref.session_id}}))
            try:
                assert await asyncio.to_thread(started.wait, 5)
                start = time.monotonic()
                listing = asyncio.create_task(conn.dispatch({'id': 2, 'method': 'session.list', 'params': {}}))
                await asyncio.wait_for(checking.wait(), 5)
                assert (await client.get('/api/health')).status_code == 200
                elapsed = time.monotonic() - start
            finally:
                release.set()
                result = await page
            assert 'result' in result and 'result' in await listing
            assert elapsed < 1

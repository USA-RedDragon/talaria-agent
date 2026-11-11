"""session/load of a session another surface is running a turn in, from another folder.

The workspace move is idle-only on the owner, so the editor attaches as a viewer of the running turn
and the session moves to the editor's folder at the editor's next prompt."""
import asyncio
import json
import threading

import pytest

from tests.acp_adapter.test_gateway_sessions import editor, viewer
from tests.waiting import async_wait_until


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_load_of_a_running_session_attaches_and_moves_at_the_next_prompt(daemon, tmp_path, model_peer):
    started, folder = tmp_path / 'started-here', tmp_path / 'editor-folder'
    started.mkdir()
    folder.mkdir()
    model_peer.blocked, model_peer.release = threading.Event(), threading.Event()
    async with viewer(daemon) as ws:
        created = await ws.rpc('session.create', request_id='running-elsewhere', source='tui', cwd=str(started))
        sid = created['session_id']
        accepted = await ws.rpc('prompt.submit', session_id=sid, input_id='held-turn', text='BLOCK_FIFO hold')
        await async_wait_until(model_peer.blocked.is_set, timeout=25, what='turn inside the model call')
        try:
            async with editor(daemon, tmp_path) as acp:
                init = await acp.rpc('initialize', protocolVersion=1, clientCapabilities={})
                assert 'result' in init, init
                loaded = await acp.rpc('session/load', cwd=str(folder), sessionId=sid, mcpServers=[])
                assert 'result' in loaded, loaded
                assert f'stays in {started}' in json.dumps(acp.frames)
                assert (await ws.rpc('session.info', session_id=sid))['cwd'] == str(started)
                model_peer.release.set()

                async def settled():
                    receipt = await ws.rpc('prompt.receipt', session_id=sid, admission_id=accepted['admission_id'])
                    return receipt['status'] == 'terminal'
                for _ in range(300):
                    if await settled():
                        break
                    await asyncio.sleep(.1)
                assert await settled()
                await async_wait_until(lambda: 'LOCAL_ACK_MESSAGING_WARM' in json.dumps(acp.frames), timeout=10,
                                       what='the running turn streamed to the editor')
                reply = await acp.rpc('session/prompt', sessionId=sid,
                                      prompt=[{'type': 'text', 'text': 'WS_SHARED after the move'}])
                assert reply.get('result', {}).get('stopReason') == 'end_turn', reply
                assert (await ws.rpc('session.info', session_id=sid))['cwd'] == str(folder)
        finally:
            model_peer.release.set()

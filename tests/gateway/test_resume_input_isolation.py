"""Input resumes share idle capacity without increasing the gateway's worker budget."""
import asyncio

import pytest

from gateway import session_resume_budget as budget


@pytest.mark.asyncio
async def test_a_blocked_input_cannot_strand_idle_capacity_or_starve_viewers():
    entered, release = asyncio.Queue(), asyncio.Event()
    tasks = []

    async def run(n):
        async with budget.resume_slot(for_input=n != 4) as priority:
            entered.put_nowait((n, priority))
            await release.wait()

    try:
        for n in range(8):
            tasks.append(asyncio.create_task(run(n)))
        async with asyncio.timeout(1):
            assert [await entered.get() for _ in range(4)] == [(n, True) for n in range(4)]
        assert entered.empty()
        tasks[1].cancel()
        assert await asyncio.wait_for(entered.get(), 1) == (4, False)
        assert entered.empty()
        release.set()
        await asyncio.gather(*(task for i, task in enumerate(tasks) if i != 1))
        assert [entered.get_nowait() for _ in range(3)] == [(n, True) for n in range(5, 8)]
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    assert asyncio.get_running_loop() not in budget._bursts


@pytest.mark.asyncio
async def test_promotion_in_shared_fifo_keeps_position_and_uses_input_projection():
    release, entered = asyncio.Event(), asyncio.Queue()
    frame = {"method": "session.resume", "id": "target", "params": {"session_id": "chat"}}

    async def request(n, req=None):
        async with budget.resume_slot(req, for_input=req is None) as priority:
            entered.put_nowait((n, priority))
            await release.wait()

    tasks = [asyncio.create_task(request(n)) for n in range(4)]
    try:
        async with asyncio.timeout(1):
            assert [await entered.get() for _ in range(4)] == [(n, True) for n in range(4)]
            tasks.append(asyncio.create_task(request(4, frame)))
            tasks.append(asyncio.create_task(request(5)))
            asyncio.get_running_loop().call_soon(budget.promote_resume, [frame], "target")
            tasks[0].cancel()
            assert await entered.get() == (4, True)
            assert entered.empty()
            release.set()
            await asyncio.gather(*tasks[1:])
            assert entered.get_nowait() == (5, True)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    assert asyncio.get_running_loop() not in budget._bursts

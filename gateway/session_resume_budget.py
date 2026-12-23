"""Admission control for simultaneous session.resume RPCs on the gateway loop."""
import asyncio
from asyncio import timeout
from contextlib import AsyncExitStack, asynccontextmanager


class _Burst:
    """At most three viewer resumes run at once; input-bearing resumes take their own slot."""

    def __init__(self):
        self.slots = asyncio.Semaphore(3)
        self.input_slot = asyncio.Semaphore(1)
        self.waiting = {}
        self.requests = 0


_bursts = {}


def promote_resume(frames, request_id):
    """Shorten only the queue wait of the named resume on this socket's chat lane."""
    if type(request_id) not in (int, str):
        return
    for frame in frames:
        if frame.get('method') == 'session.resume' and frame.get('id') == request_id:
            frame['params'] = {**frame['params'], 'for_input': True}
            burst = _bursts.get(asyncio.get_running_loop())
            if burst is not None and (deadline := burst.waiting.pop(id(frame), None)) is not None:
                deadline.reschedule(0)
            return


async def _wait_for_viewer(burst, held, request):
    try:
        async with timeout(None) as deadline:
            if request is not None:
                burst.waiting[id(request)] = deadline
            await held.enter_async_context(burst.slots)
    except TimeoutError:
        await held.aclose()
        return False
    finally:
        if request is not None:
            burst.waiting.pop(id(request), None)
    return True


@asynccontextmanager
async def resume_slot(request=None, *, for_input=False):
    """Pace a backlog before submitting more work, never hold a worker or delay a completed reply."""
    loop = asyncio.get_running_loop()
    burst = _bursts.get(loop)
    if burst is None:
        burst = _bursts[loop] = _Burst()
    burst.requests += 1
    try:
        async with AsyncExitStack() as held:
            if for_input or not await _wait_for_viewer(burst, held, request):
                for_input = True
                await held.enter_async_context(burst.input_slot)
            yield for_input
    finally:
        burst.requests -= 1
        if not burst.requests:
            del _bursts[loop]

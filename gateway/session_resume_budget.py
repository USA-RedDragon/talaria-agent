"""Admission control for simultaneous session.resume RPCs on the gateway loop."""
import asyncio
from asyncio import timeout
from contextlib import AsyncExitStack, asynccontextmanager


class _Burst:
    """Four resumes total. Viewers leave one slot for input; inputs can use all idle slots."""

    def __init__(self):
        self.viewers = asyncio.Semaphore(3)
        self.slots = asyncio.Semaphore(4)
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
            await held.enter_async_context(burst.viewers)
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
            # Only three viewers can enter the shared FIFO, even during a restart burst.
            # A promoted viewer already in that FIFO keeps its position.
            for_input = for_input or not await _wait_for_viewer(burst, held, request)
            async with burst.slots:
                if not for_input and request is not None and (request.get('params') or {}).get('for_input') is True:
                    # Promotion raced with viewer admission or arrived while waiting for a shared slot.
                    await held.aclose()
                    for_input = True
                yield for_input
    finally:
        burst.requests -= 1
        if not burst.requests:
            del _bursts[loop]

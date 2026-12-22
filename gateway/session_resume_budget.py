"""Admission control for simultaneous session.resume RPCs on the gateway loop."""
import asyncio
from asyncio import timeout
from contextlib import AsyncExitStack, asynccontextmanager
import time


class _Burst:
    """Charge overlapping work once. Never charge other RPCs while all resumes are parked."""

    def __init__(self):
        self.slots = asyncio.Semaphore(3)
        self.input_slot = asyncio.Semaphore(1)
        self.waiting = {}
        self.next_input = 0.0
        self.requests = self.active = 0
        self.next_start = time.monotonic()

    def begin(self):
        if not self.active:
            self.cpu = time.process_time()
            self.next_start = max(self.next_start, time.monotonic())
        self.active += 1

    def finish(self):
        now = time.process_time()
        self.next_start += (now - self.cpu) / .14
        self.cpu = now
        self.active -= 1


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
            delay = burst.next_start - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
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
                queued = burst.input_slot.locked()
                await held.enter_async_context(burst.input_slot)
                delay = burst.next_input - time.monotonic()
                if queued and delay > 0:
                    await asyncio.sleep(delay)
                start, cpu = time.monotonic(), time.process_time()
            burst.begin()
            try:
                yield for_input
            finally:
                burst.finish()
                if for_input:
                    burst.next_input = start + (time.process_time() - cpu) / .14
    finally:
        burst.requests -= 1
        if not burst.requests:
            del _bursts[loop]

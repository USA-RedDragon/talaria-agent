"""Admission control for simultaneous session.resume RPCs on the gateway loop."""
import asyncio
from contextlib import asynccontextmanager
import time


class _Burst:
    """Charge overlapping work once. Never charge other RPCs while all resumes are parked."""

    def __init__(self):
        self.slots = asyncio.Semaphore(3)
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


@asynccontextmanager
async def resume_slot():
    """Pace a backlog before submitting more work, never hold a worker or delay a completed reply."""
    loop = asyncio.get_running_loop()
    burst = _bursts.get(loop)
    if burst is None:
        burst = _bursts[loop] = _Burst()
    burst.requests += 1
    try:
        async with burst.slots:
            delay = burst.next_start - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            burst.begin()
            try:
                yield
            finally:
                burst.finish()
    finally:
        burst.requests -= 1
        if not burst.requests:
            del _bursts[loop]

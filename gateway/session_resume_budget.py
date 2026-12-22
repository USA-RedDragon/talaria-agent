"""Admission control for simultaneous session.resume RPCs on the gateway loop."""
import asyncio
from contextlib import asynccontextmanager
import time


class _Burst:
    """Charge overlapping work once. Never charge other RPCs while all resumes are parked."""

    def __init__(self):
        self.slots = asyncio.Semaphore(3)
        self.input_slot = asyncio.Semaphore(1)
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


@asynccontextmanager
async def resume_slot(*, for_input=False):
    """Pace a backlog before submitting more work, never hold a worker or delay a completed reply."""
    loop = asyncio.get_running_loop()
    burst = _bursts.get(loop)
    if burst is None:
        burst = _bursts[loop] = _Burst()
    burst.requests += 1
    try:
        async with burst.input_slot if for_input else burst.slots:
            delay = (burst.next_input if for_input else burst.next_start) - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            if for_input:
                start, cpu = time.monotonic(), time.process_time()
            burst.begin()
            try:
                yield
            finally:
                burst.finish()
                if for_input:
                    burst.next_input = start + (time.process_time() - cpu) / .14
    finally:
        burst.requests -= 1
        if not burst.requests:
            del _bursts[loop]

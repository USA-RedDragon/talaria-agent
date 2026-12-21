import asyncio
import threading
from contextlib import asynccontextmanager


@asynccontextmanager
async def held_lock(lock):
    held, release = threading.Event(), threading.Event()

    def hold():
        with lock:
            held.set()
            release.wait(0.7)

    worker = threading.Thread(target=hold)
    worker.start()
    try:
        assert await asyncio.to_thread(held.wait, 3)
        yield release
    finally:
        release.set()
        await asyncio.to_thread(worker.join, 3)
        assert not worker.is_alive()


async def heartbeat_during(work):
    loop = asyncio.get_running_loop()
    start = loop.time()
    await asyncio.sleep(0.05)
    elapsed = loop.time() - start
    assert elapsed < 0.25, f'event loop heartbeat took {elapsed:.3f} s'
    assert not work.done(), 'operation did not wait on the held lock'

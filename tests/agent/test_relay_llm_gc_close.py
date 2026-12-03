"""A dropped LLM stream is closed by the cleanup worker, never by the garbage collector inline.

The collector runs ``__del__`` on whatever thread allocates, under whatever locks it holds; a
provider stream's close can wait on the network.
"""

import gc
import threading
import time

from agent import relay_llm
from agent.gc_cleanup import wait_for_gc_cleanups

BLOCK_S = 5.0


class _SlowClosingStream:
    def __init__(self, entered: threading.Event, release: threading.Event):
        self.entered, self.release = entered, release
        self.closed_on: list[str] = []

    def __iter__(self):
        return self

    def __next__(self):
        raise StopIteration

    def close(self):
        self.closed_on.append(threading.current_thread().name)
        self.entered.set()
        self.release.wait(BLOCK_S)


def test_a_collected_stream_is_closed_off_the_collecting_thread():
    entered, release = threading.Event(), threading.Event()
    raw = _SlowClosingStream(entered, release)
    managed = relay_llm.stream({"model": "m", "messages": [], "stream": True}, lambda _request: raw,
                               session_id="", name="p", model_name="m", finalizer=dict)
    managed.cycle = managed  # only the cyclic collector frees it
    del managed
    try:
        t0 = time.monotonic()
        gc.collect()
        took = time.monotonic() - t0
        assert took < 1.0, f"gc.collect() closed the provider stream inline ({took:.3f}s)"
        assert entered.wait(BLOCK_S), "the dropped stream was never closed"
        assert raw.closed_on and raw.closed_on[0] != threading.current_thread().name
    finally:
        release.set()
    assert wait_for_gc_cleanups(timeout=BLOCK_S)

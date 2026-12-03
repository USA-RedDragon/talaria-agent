"""Cleanup of garbage-collected objects, on one worker thread.

The garbage collector runs a finalizer on whatever thread happens to allocate when it collects,
while that thread holds whatever locks it holds: the process registry's, a session's, the event
loop itself. A cleanup that talks to a container, a remote host, a device or a provider can take
seconds, and a device round trip even needs the gateway's event loop. So a ``__del__`` that has
real work to do only calls ``submit`` with it, and this worker runs it. The queued callable keeps
its object alive until the worker is done with it; the object's ``__del__`` does not run a second
time (PEP 442).
"""

from __future__ import annotations

import atexit
import logging
import queue
import threading
from typing import Callable

logger = logging.getLogger(__name__)

# SimpleQueue.put is reentrant: safe from a finalizer that interrupts another put on this thread.
_queue: queue.SimpleQueue = queue.SimpleQueue()
_start_lock = threading.Lock()
_worker: threading.Thread | None = None

AT_EXIT_DRAIN_S = 5.0


def _run() -> None:
    while True:
        work = _queue.get()
        if isinstance(work, threading.Event):
            work.set()
            continue
        try:
            work()
        except BaseException:  # a cleanup's failure never ends the worker
            logger.debug("cleanup after garbage collection failed", exc_info=True)
        del work  # release the object before waiting for the next one


def ensure_worker() -> None:
    """Start the worker. Call it from constructors, never from a finalizer (a thread start waits)."""
    global _worker
    if _worker is not None and _worker.is_alive():
        return
    with _start_lock:
        if _worker is not None and _worker.is_alive():
            return
        worker = threading.Thread(target=_run, name="gc-cleanup", daemon=True)
        worker.start()
        _worker = worker


def submit(work: Callable[[], object]) -> None:
    """Queue ``work`` for the worker. Never blocks: this runs inside ``__del__``."""
    _queue.put(work)


def wait_for_gc_cleanups(timeout: float = 10.0) -> bool:
    """Wait until everything queued so far has run; False on timeout."""
    if _worker is None or not _worker.is_alive():
        return _queue.empty()
    done = threading.Event()
    _queue.put(done)
    return done.wait(timeout)


atexit.register(wait_for_gc_cleanups, AT_EXIT_DRAIN_S)

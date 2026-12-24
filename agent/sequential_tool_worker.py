"""Private daemon handoff for a lane's successive sequential tools."""

from __future__ import annotations

import contextvars
import logging
import os
import sys
import threading
import weakref
from concurrent.futures import Future

from gateway.turn_thread_reset import reset_reused_thread_state
from tools.interrupt import clear_current_thread_interrupt
from tools.thread_context import propagate_context_to_thread

logger = logging.getLogger(__name__)
_IDLE_SECONDS = 30.0
_idle = threading.local()


class _IdleSlot:
    """Dropping the caller's thread-local slot also stops its parked daemon."""

    def __init__(self, worker):
        self.worker = worker
        self.retire = weakref.finalize(self, worker.close)
        self.retire.atexit = False


class _Worker:
    """One caller, one outstanding job. Never enqueue work behind a busy tool."""

    def __init__(self, scope):
        self.scope = scope
        self.changed = threading.Condition()
        self.closed = False
        self.item = None

    def offer(self, item):
        with self.changed:
            if self.closed:
                return False
            self.item = item
            self.changed.notify()
            return True

    def close(self):
        if self.scope[0] != os.getpid():  # a forked child cannot touch the inherited condition
            return
        with self.changed:
            self.closed = True
            self.changed.notify()

    def execute(self, fn):
        # Discard late signals before the new call registers for interrupt fanout.
        clear_current_thread_interrupt()
        try:
            return fn()
        finally:
            # Reset before publishing success: an immediate next call must never
            # see stale TLS, or land on a worker whose cleanup failed.
            try:
                reset_reused_thread_state()
                # A persistent async tool loop can have callbacks queued with the
                # preceding context. Don't drive that loop for another call.
                local = getattr(sys.modules.get("model_tools"), "_worker_thread_local", None)
                if getattr(local, "loop", None) is not None:
                    self.close()
            except Exception:
                self.close()
                logger.warning("tool worker reset failed; retiring thread", exc_info=True)

    def run(self):
        while True:
            with self.changed:
                # Expiry and handoff are mutually exclusive, even at the deadline.
                self.changed.wait_for(lambda: self.closed or self.item is not None, _IDLE_SECONDS)
                if self.item is None:
                    self.closed = True
                    return
                future, fn = self.item
                self.item = None
            if not future.set_running_or_notify_cancel():
                return
            try:
                result = self.execute(fn)
            except BaseException as exc:  # health: allow BLE001 -- propagate worker failures via the future
                self.close()
                future.set_exception(exc)
                del future
                return
            finally:
                del fn
            future.set_result(result)
            del future, result


def submit(agent, task_id, fn):
    """Claim only this caller's idle worker; nested/overlapping calls start independently.

    The per-agent tracker lock is an identity token that doesn't retain the agent.
    Starting a ThreadPoolExecutor worker here would hold CPython's process-wide
    submission lock across Thread.start(), blocking unrelated event-loop submits.
    """
    scope = (
        os.getpid(), agent._tool_worker_threads_lock, getattr(agent, "session_id", None),
        getattr(agent, "_current_turn_id", None), task_id,
    )
    item = (Future(), propagate_context_to_thread(fn))
    slot = _idle.__dict__.pop("slot", None)
    if slot is not None:
        slot.retire.detach()
        worker = slot.worker
        if worker.scope == scope and worker.offer(item):
            return worker, item[0]
        worker.close()
    worker = _Worker(scope)
    worker.offer(item)
    # Don't pin the first caller's context for the daemon's lifetime.
    from agent.memory_provider import spawn_context_thread
    empty = contextvars.Context()
    thread = empty.run(spawn_context_thread, worker.run, name="tool-call_0", daemon=True)
    empty.run(thread.start)
    return worker, item[0]


def release(worker, *, reuse):
    if reuse and not hasattr(_idle, "slot"):
        _idle.slot = _IdleSlot(worker)
    else:
        worker.close()
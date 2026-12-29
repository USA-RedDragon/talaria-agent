from __future__ import annotations

from collections import OrderedDict
from contextlib import ExitStack
from contextvars import Context, copy_context
import heapq
from itertools import count
import logging
import math
import os
import selectors
import socket
import threading
import time
from typing import Callable, Literal


logger = logging.getLogger(__name__)
Work = Literal["heartbeat", "lease", "liveness", "provider_activity"]
_LIMITS: dict[Work, int] = {
    "heartbeat": 4,
    "lease": 8,
    "liveness": 4,
    "provider_activity": 4,
}
_SELECT_MAX_SECONDS = 86400.0


class LaneHandle:
    __slots__ = (
        "_cancelled",
        "_context",
        "_fn",
        "_interval",
        "_join",
        "_pending",
        "_queue",
        "_runner",
        "_scheduler",
    )

    def __init__(
        self,
        scheduler: LaneEvents,
        fn: Callable[[], object],
        interval: float,
        queue: _ReadyQueue,
    ):
        self._scheduler = scheduler
        self._fn = fn
        self._context = copy_context()
        self._interval = interval
        self._queue = queue
        self._cancelled = False
        self._pending = False
        self._runner = None
        self._join = None

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def cancel(self, wait: float | None = None) -> None:
        self._scheduler._cancel(self, wait)


class _ReadyQueue:
    def __init__(self, kind: Work, limit: int, lock):
        self.kind = kind
        self.limit = limit
        self.workers: list[threading.Thread] = []
        self.working = 0
        self.ready: OrderedDict[LaneHandle, None] = OrderedDict()
        self.cond = threading.Condition(lock)
        self.retry_at = 0.0


class LaneEvents:
    def __init__(self):
        self._pid = os.getpid()
        self._lock = threading.Lock()
        self._queues = {
            kind: _ReadyQueue(kind, limit, self._lock)
            for kind, limit in _LIMITS.items()
        }
        self._deadlines: list[tuple[float, int, LaneHandle]] = []
        self._tombstones = 0
        self._sequence = count()
        self._closed = False
        self._signalled = False
        with ExitStack() as pending:
            self._reader, self._writer = socket.socketpair()
            pending.callback(self._reader.close)
            pending.callback(self._writer.close)
            self._selector = pending.enter_context(selectors.DefaultSelector())
            self._reader.setblocking(False)
            self._writer.setblocking(False)
            self._selector.register(self._reader, selectors.EVENT_READ)
            self._reactor = threading.Thread(
                target=Context().run,
                args=(self._run,),
                name="talaria-lane-events",
                daemon=True,
            )
            self._reactor.start()
            pending.pop_all()

    def schedule(
        self, fn: Callable[[], object], interval: float, *, kind: Work = "heartbeat"
    ) -> LaneHandle:
        if self._pid != os.getpid():
            raise RuntimeError("lane events belong to another process")
        interval = float(interval)
        if not math.isfinite(interval) or interval < 0:
            raise ValueError("invalid lane timer interval")
        handle = LaneHandle(self, fn, interval, self._queues[kind])
        with self._lock:
            if self._closed:
                raise RuntimeError("lane events are closed")
            self._enqueue(handle)
        return handle

    def _signal(self) -> None:
        if not self._signalled:
            self._writer.send(b"\0")
            self._signalled = True

    def _enqueue(self, handle: LaneHandle) -> None:
        deadline = time.monotonic() + handle._interval
        handle._pending = True
        earlier = not self._deadlines or deadline < self._deadlines[0][0]
        heapq.heappush(self._deadlines, (deadline, next(self._sequence), handle))
        if earlier:
            self._signal()

    @staticmethod
    def _retire(handle: LaneHandle) -> None:
        handle._cancelled = True
        handle._fn = handle._context = None

    def _cancel(self, handle: LaneHandle, wait: float | None) -> None:
        if self._pid != os.getpid():
            return
        join = None
        with self._lock:
            if not handle._cancelled:
                self._retire(handle)
                handle._queue.ready.pop(handle, None)
                if handle._pending:
                    handle._pending = False
                    self._tombstones += 1
                    if self._tombstones >= 64 and self._tombstones * 2 >= len(
                        self._deadlines
                    ):
                        self._deadlines = [
                            entry
                            for entry in self._deadlines
                            if not entry[2]._cancelled
                        ]
                        heapq.heapify(self._deadlines)
                        self._tombstones = 0
                    self._signal()
            runner = handle._runner
            if wait and runner is not None and runner is not threading.current_thread():
                if handle._join is None:
                    handle._join = threading.Event()
                join = handle._join
        if join is not None:
            join.wait(wait)

    def _start_workers(self, queue: _ReadyQueue, now: float) -> float | None:
        needed = min(queue.limit, len(queue.ready) + queue.working)
        while len(queue.workers) < needed:
            if now < queue.retry_at:
                return queue.retry_at - now
            worker = threading.Thread(
                target=Context().run,
                args=(self._work, queue),
                name=f"talaria-lane-{queue.kind}-{len(queue.workers)}",
                daemon=True,
            )
            try:
                worker.start()
            except Exception:
                logger.warning(
                    "Could not start lane events %s worker; retrying",
                    queue.kind,
                    exc_info=True,
                )
                queue.retry_at = now + 0.25
                return 0.25
            queue.workers.append(worker)
        return None

    def _promote(self) -> float | None:
        now = time.monotonic()
        timeout = None
        while self._deadlines:
            deadline, _, handle = self._deadlines[0]
            if handle._cancelled:
                heapq.heappop(self._deadlines)
                self._tombstones -= 1
            elif deadline <= now:
                heapq.heappop(self._deadlines)
                handle._pending = False
                handle._queue.ready[handle] = None
            else:
                timeout = deadline - now
                break
        for queue in self._queues.values():
            if not queue.ready:
                continue
            retry = self._start_workers(queue, now)
            queue.cond.notify(len(queue.ready))
            if retry is not None:
                timeout = retry if timeout is None else min(retry, timeout)
        return timeout

    def _run(self) -> None:
        try:
            while True:
                with self._lock:
                    if self._closed:
                        return
                    if self._signalled:
                        self._reader.recv(1)
                        self._signalled = False
                    timeout = self._promote()
                self._selector.select(
                    None if timeout is None else min(timeout, _SELECT_MAX_SECONDS)
                )
        finally:
            with self._lock:
                self._retire_all()
            self._close_fds()

    def _work(self, queue: _ReadyQueue) -> None:
        while self._run_one(queue):
            pass

    def _run_one(self, queue: _ReadyQueue) -> bool:
        with queue.cond:
            queue.cond.wait_for(lambda: self._closed or queue.ready)
            if self._closed:
                return False
            handle, _ = queue.ready.popitem(last=False)
            fn, context = handle._fn, handle._context
            handle._runner = threading.current_thread()
            queue.working += 1
        stop = False
        try:
            stop = context.run(fn) is False
        except Exception:
            logger.debug("Lane events callback raised", exc_info=True)
        except BaseException:
            logger.error("Lane events callback escaped", exc_info=True)
            stop = True
        finally:
            with self._lock:
                queue.working -= 1
                handle._runner = None
                if stop or self._closed:
                    self._retire(handle)
                elif not handle._cancelled:
                    self._enqueue(handle)
                if handle._join is not None:
                    handle._join.set()
        return True

    def _close_fds(self) -> None:
        self._selector.close()
        self._reader.close()
        self._writer.close()

    def _retire_all(self) -> None:
        self._closed = True
        for _, _, handle in self._deadlines:
            self._retire(handle)
            handle._pending = False
        self._deadlines.clear()
        self._tombstones = 0
        for queue in self._queues.values():
            for handle in queue.ready:
                self._retire(handle)
            queue.ready.clear()
            queue.cond.notify_all()

    def close(self) -> None:
        if self._pid != os.getpid():
            return
        with self._lock:
            if not self._closed:
                self._retire_all()
                self._signal()
        self._reactor.join()
        for queue in self._queues.values():
            for worker in queue.workers:
                worker.join()


_default_lock = threading.Lock()
_default: LaneEvents | None = None


def _lock_default() -> None:
    _default_lock.acquire()


def _unlock_default() -> None:
    _default_lock.release()


def _forget_default_after_fork() -> None:
    global _default, _default_lock
    if _default is not None:
        _default._close_fds()
        _default = None
    _default_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_lock_default,
        after_in_parent=_unlock_default,
        after_in_child=_forget_default_after_fork,
    )


def schedule_if_enabled(
    fn: Callable[[], object], interval: float, *, kind: Work = "heartbeat"
) -> LaneHandle | None:
    if os.environ.get("TALARIA_LANE_EVENTS") != "on":
        return None
    global _default
    with _default_lock:
        if _default is None:
            _default = LaneEvents()
        scheduler = _default
    return scheduler.schedule(fn, interval, kind=kind)


def schedule(fn: Callable[[], object], interval: float, *, kind: Work = "heartbeat"):
    handle = schedule_if_enabled(fn, interval, kind=kind)
    if handle is not None:
        return handle
    from agent.periodic_scheduler import schedule as legacy_schedule

    return legacy_schedule(fn, interval)

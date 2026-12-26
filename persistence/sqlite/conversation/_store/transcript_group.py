"""Group commit for transcript appends.

Every append flush used to be its own write transaction, and its commit (an fsync) was most of the writer
mutex hold. With ~60 subagents streaming, each flush queued behind the others for the mutex. Appends that
arrive while one is waiting or writing now share the next transaction: each runs in its own savepoint, so
one that fails is rolled back alone and retried on its own, and every caller returns only after the shared
commit, so a row is durable before its caller goes on.
"""
from __future__ import annotations

import contextvars
import copy
import sqlite3
import threading
import weakref
from typing import Any, Callable, Optional

from persistence.core.errors import CompressionInProgress
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state.errors import SessionCompressionInProgressError
from persistence.sqlite.conversation._store.messages import _execute_transcript_write, row_state_restorer

GROUP_MAX = 16
_RETRIED_ALONE = (sqlite3.Error, SessionCompressionInProgressError, CompressionInProgress)


class _Job:
    __slots__ = ("alone", "context", "done", "error", "fn", "messages", "restore", "result")

    def __init__(self, fn: Callable, messages: list[dict[str, Any]]) -> None:
        self.fn = fn
        self.messages = messages
        self.restore = row_state_restorer(messages)
        self.context = contextvars.copy_context()
        self.result: Any = None
        self.error: Optional[BaseException] = None
        self.alone = False
        self.done = False

    def run(self, conn) -> None:
        self.restore()
        self.result = self.context.run(self.fn, conn)


class _Group:
    def __init__(self) -> None:
        self.cond = threading.Condition()
        self.queue: list[_Job] = []
        self.leading = False

    def take(self) -> list[_Job]:
        with self.cond:
            batch = self.queue[:GROUP_MAX]
            del self.queue[:len(batch)]
            return batch


_GROUPS: weakref.WeakKeyDictionary[StoreHolder, _Group] = weakref.WeakKeyDictionary()
_GROUPS_LOCK = threading.Lock()


def _group_of(holder: StoreHolder) -> _Group:
    with _GROUPS_LOCK:
        group = _GROUPS.get(holder)
        if group is None:
            group = _GROUPS[holder] = _Group()
        return group


def _write_batch(holder: StoreHolder, group: _Group, patience_s: float) -> list[_Job]:
    batch: list[_Job] = []

    def write(conn) -> None:
        if not batch:
            batch.extend(group.take())
        for job in batch:
            job.alone = False
            job.error = None
            conn.execute("SAVEPOINT transcript_group")
            try:
                job.run(conn)
            except Exception as exc:
                conn.execute("ROLLBACK TO transcript_group")
                job.restore()
                if isinstance(exc, _RETRIED_ALONE):
                    job.alone = True
                else:
                    job.error = exc
            conn.execute("RELEASE transcript_group")

    try:
        holder._execute_write(write, patience_s=patience_s)
    except BaseException as exc:
        for i, job in enumerate(batch):
            job.restore()
            job.alone = False
            job.error = exc if i == 0 else copy.copy(exc)
        if not batch:
            raise
    return batch


def execute_grouped_transcript_write(holder: StoreHolder, fn: Callable, messages: list[dict[str, Any]],
                                     patience_s: float) -> Any:
    """``_execute_transcript_write(holder, fn, messages)``, sharing one write transaction with the other appends
    queued on *holder* meanwhile; returns after that transaction commits."""
    group = _group_of(holder)
    job = _Job(fn, messages)
    with group.cond:
        group.queue.append(job)
    while True:
        with group.cond:
            while not job.done and group.leading:
                group.cond.wait()
            if job.done:
                break
            group.leading = True
        batch: list[_Job] = []
        try:
            batch = _write_batch(holder, group, patience_s)
        except BaseException:
            with group.cond:
                if job in group.queue:
                    group.queue.remove(job)
            raise
        finally:
            with group.cond:
                for done in batch:
                    done.done = True
                group.leading = False
                group.cond.notify_all()
    if job.alone:
        return _execute_transcript_write(holder, fn, messages, patience_s=patience_s)
    if job.error is not None:
        raise job.error
    return job.result

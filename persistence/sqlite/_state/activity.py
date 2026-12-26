"""Coalesced session activity stamps: callers record in memory, one daemon thread writes them in batches."""
import atexit
import logging
import threading
import time
import weakref
from typing import Optional

from persistence.sqlite._state.write import WriterMutexTimeout
from storage_errors import is_sqlite_lock_error

logger = logging.getLogger("hermes_state")

_UNKNOWN = "unknown"
_STAMP_SQL = (
    "UPDATE sessions SET last_activity_at = ?, last_activity_description = ?, last_activity_provenance = ? "
    "WHERE id = ? AND (last_activity_at IS NULL OR last_activity_at < ?)"
)
Stamp = tuple[float, str, str]


class ActivityStamps:
    """Latest activity stamp per session, flushed at most once per flush interval.

    A stamp only advances (monotonic max; an equal clock keeps the first labels, like the guarded
    UPDATE). A flush refused by the writer mutex goes back into the pending map and is retried after
    the next interval; ``close`` and the exit hook drain what is left."""

    def __init__(self, holder):
        self._holder = weakref.ref(holder)
        self._cond = threading.Condition(threading.Lock())
        self._pending: dict[str, Stamp] = {}
        self._inflight: dict[str, Stamp] = {}
        self._due: Optional[float] = None
        self._thread: Optional[threading.Thread] = None
        self._stopped = False
        self._atexit_hook = None
        self._recorded_here = threading.local()

    def record(self, session_id: str, stamp: Stamp, *, urgent: bool = False) -> bool:
        """Remember *stamp*; False once closed (the caller then writes it itself)."""
        holder = self._holder()
        if holder is None:
            return False
        with self._cond:
            if self._stopped:
                return False
            current = self._pending.get(session_id)
            if current is None or stamp[0] > current[0]:
                self._pending[session_id] = stamp
            now = time.monotonic()
            due = now if urgent else now + holder._ACTIVITY_FLUSH_INTERVAL_S
            if self._due is None or due < self._due:
                self._due = due
                self._cond.notify_all()
            if self._thread is None or not self._thread.is_alive():
                self._start_locked()
        self._recorded_here.dirty = True
        return True

    def flush_own(self) -> None:
        """Read-your-writes for the recording thread: write pending stamps before its next read, but only
        when the writer is free right now; a busy writer leaves them to the activity writer."""
        if not getattr(self._recorded_here, "dirty", False):
            return
        self._recorded_here.dirty = False
        holder = self._holder()
        if holder is None or holder._lock.locked() or holder._delegated_writer.locked():
            return
        self.flush(0.0)

    def pending(self, session_id: str) -> Optional[Stamp]:
        """The newest stamp not yet known to be committed: pending, or claimed by a write in flight."""
        with self._cond:
            stamps = [s for s in (self._inflight.get(session_id), self._pending.get(session_id)) if s is not None]
        return max(stamps, key=lambda s: s[0]) if stamps else None

    def flush(self, wait_s: float) -> bool:
        """Write every pending stamp now (exact readers), waiting at most *wait_s* for the writer."""
        deadline = time.monotonic() + wait_s
        with self._cond:
            if not self._pending and not self._inflight:
                return True
            self._cond.wait_for(lambda: not self._inflight, timeout=max(0.0, deadline - time.monotonic()))
            if self._inflight:
                return False
            batch, self._pending = self._pending, {}
            if not batch:
                return True
            self._inflight = dict(batch)
        written = self._write(batch, patience_s=max(0.0, deadline - time.monotonic()))
        with self._cond:
            if not written:
                self._merge_back_locked(batch)
            self._inflight = {}
            self._cond.notify_all()
        return written

    def _merge_back_locked(self, batch: dict[str, Stamp]) -> None:
        for session_id, stamp in batch.items():
            current = self._pending.get(session_id)
            if current is None or stamp[0] > current[0]:
                self._pending[session_id] = stamp
        holder = self._holder()
        retry = time.monotonic() + (holder._ACTIVITY_FLUSH_INTERVAL_S if holder is not None else 0.0)
        self._due = retry if self._due is None else min(self._due, retry)

    def clear_labels(self, session_id: str, through: Optional[float], wait_s: float) -> None:
        """Drop the labels of a pending stamp the cleared turn covers, after any write of it in flight."""
        with self._cond:
            self._cond.wait_for(lambda: session_id not in self._inflight, timeout=wait_s)
            current = self._pending.get(session_id)
            if current is not None and (through is None or current[0] <= through):
                self._pending[session_id] = (current[0], "", _UNKNOWN)

    def close(self, join_timeout: float = 10.0) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(join_timeout)
        if self._atexit_hook is not None:
            atexit.unregister(self._atexit_hook)
            self._atexit_hook = None
        with self._cond:
            if thread is not None and thread.is_alive():
                logger.warning("session activity: writer did not stop; %d stamp(s) not persisted", len(self._pending))
                return
            batch, self._pending, self._due = self._pending, {}, None
        if batch and not self._write(batch):
            logger.warning("session activity: writer busy at close; %d stamp(s) not persisted", len(batch))

    def _start_locked(self) -> None:
        thread = threading.Thread(  # health: allow HX012 -- a daemon writer; close and the atexit hook drain it
            target=self._loop, name="session-db-activity-writer", daemon=True)
        self._thread = thread
        thread.start()
        if self._atexit_hook is None:
            self_ref = weakref.ref(self)

            def _drain_at_exit() -> None:
                stamps = self_ref()
                if stamps is not None:
                    stamps.close()

            self._atexit_hook = _drain_at_exit
            atexit.register(_drain_at_exit)

    def _loop(self) -> None:
        while True:
            with self._cond:
                idle_deadline = time.monotonic() + self._idle_seconds()
                while not self._stopped:
                    now = time.monotonic()
                    if self._pending and self._due is not None and self._due <= now:
                        break
                    if not self._pending and now >= idle_deadline:
                        break
                    wake = self._due if self._pending and self._due is not None else idle_deadline
                    self._cond.wait(max(0.0, wake - now))
                if self._inflight:
                    self._cond.wait_for(lambda: not self._inflight or self._stopped)
                    continue
                if self._stopped or not self._pending:
                    self._thread = None
                    self._cond.notify_all()
                    return
                batch, self._pending, self._due = self._pending, {}, None
                self._inflight = dict(batch)
            written = self._write(batch)
            with self._cond:
                if not written:
                    self._merge_back_locked(batch)
                self._inflight = {}
                self._cond.notify_all()

    def _idle_seconds(self) -> float:
        holder = self._holder()
        return holder._TOKEN_WRITER_IDLE_SECONDS if holder is not None else 0.0

    def _write(self, batch: dict[str, Stamp], patience_s: Optional[float] = None) -> bool:
        """One transaction for the whole batch. False only when the writer was busy (retry later)."""
        holder = self._holder()
        if holder is None:
            return True
        rows = [(when, desc, prov, session_id, when) for session_id, (when, desc, prov) in batch.items()]
        patience = holder._ACTIVITY_FLUSH_PATIENCE_S if patience_s is None else patience_s
        try:
            holder._write_sql(_STAMP_SQL, rows, many=True, patience_s=patience)
        except WriterMutexTimeout:
            return False
        except Exception as exc:  # health: allow BLE001 -- observation-only stamps never break the writer
            if is_sqlite_lock_error(exc):
                return False
            logger.warning("session activity: flush failed; %d stamp(s) dropped: %s", len(rows), exc)
        return True

"""``gateway.stop_trace`` (false = off): a timing trace of one gateway stop, for diagnosis.

From the stop signal (or a restart request) until shortly after the profile is released, a sampler
thread writes ``<scratch>/stop-trace/<pid>.log``: every ``MARK`` the stop path records (phase
boundaries, with the offset from the first one) and, every 100 ms, what each asyncio task awaits
(its coroutine chain, file:line) and what each thread runs. A sample is written only when it differs
from the previous one, so a 20 s idle stop stays a few kilobytes. Nothing is read back; the file is
for an operator who cannot read the gateway log. Stream mode emits markers without stack samples.
"""

from __future__ import annotations

import asyncio
import logging
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

from hermes_constants import get_hermes_scratch_root
from hermes_logging import log_to_stdout

logger = logging.getLogger(__name__)

_INTERVAL_S = 0.1
_TAIL_S = 2.0  # keep sampling this long after the final mark
_MAX_FRAMES = 12

_lock = threading.Lock()
_trace: Optional[_Trace] = None


def _enabled(runner: Any) -> bool:
    return bool(getattr(getattr(runner, "config", None), "stop_trace", False))


def _where(frame: Any) -> str:
    code = frame.f_code
    path = code.co_filename
    for marker in ("/site-packages/", "/hermes/", "/lib/python"):
        if marker in path:
            path = path.split(marker, 1)[1]
            break
    return f"{path}:{frame.f_lineno}:{code.co_name}"


def _coro_chain(coro: Any) -> list[str]:
    """The await chain of a coroutine, outermost first."""
    out: list[str] = []
    seen = 0
    while coro is not None and seen < 64:
        seen += 1
        frame = getattr(coro, "cr_frame", None) or getattr(coro, "gi_frame", None) or getattr(coro, "ag_frame", None)
        if frame is not None:
            out.append(_where(frame))
        nxt = getattr(coro, "cr_await", None)
        if nxt is None:
            nxt = getattr(coro, "gi_yieldfrom", None)
        if nxt is None:
            nxt = getattr(coro, "ag_await", None)
        if nxt is not None and not hasattr(nxt, "cr_frame") and not hasattr(nxt, "gi_frame"):
            # A future or other awaitable: name it and stop.
            out.append(f"<{type(nxt).__name__}>")
            break
        coro = nxt
    return out


class _Trace:
    def __init__(self, path: Optional[Path], loop: Optional[asyncio.AbstractEventLoop]):
        self.path = path
        self.loop = loop
        self.t0 = time.monotonic()
        self.stop_at: Optional[float] = None
        self.last_sample = ""
        self._marks: queue.SimpleQueue[str] = queue.SimpleQueue()
        self.thread = threading.Thread(target=self._run, name="stop-trace", daemon=True) if path else None

    def _line(self, text: str) -> str:
        return f"+{time.monotonic() - self.t0:8.3f} {text}"

    def write(self, text: str) -> None:
        line = self._line(text)
        if self.path is None:
            logger.info("%s", line)
        else:
            self._marks.put_nowait(line)

    def _tasks(self) -> list[str]:
        loop = self.loop
        if loop is None or loop.is_closed():
            return ["(no loop)"]
        done = threading.Event()
        result: list[str] = []

        def collect() -> None:
            try:
                for task in asyncio.all_tasks(loop):
                    chain = _coro_chain(task.get_coro())
                    result.append(f"{task.get_name()}: " + " > ".join(chain[-_MAX_FRAMES:]))
            except Exception as exc:  # a debug aid must never raise into the loop
                result.append(f"(tasks failed: {exc!r})")
            finally:
                done.set()

        try:
            loop.call_soon_threadsafe(collect)
        except RuntimeError:
            return ["(loop closed)"]
        if not done.wait(1.0):
            return ["(loop did not run the sampler within 1 s)"]
        return sorted(result)

    def _threads(self) -> list[str]:
        names = {t.ident: t.name for t in threading.enumerate()}
        out = []
        me = threading.get_ident()
        for ident, frame in sys._current_frames().items():
            if ident == me:
                continue
            stack = []
            f = frame
            while f is not None and len(stack) < _MAX_FRAMES:
                stack.append(_where(f))
                f = f.f_back
            out.append(f"{names.get(ident, ident)}: " + " < ".join(stack))
        return sorted(out)

    def _run(self) -> None:
        path = self.path
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", buffering=1, encoding="utf-8") as fh:
                while True:
                    stop_at = self.stop_at
                    while not self._marks.empty():
                        fh.write(self._marks.get_nowait() + "\n")
                    if stop_at is not None and time.monotonic() >= stop_at:
                        fh.write(self._line("END") + "\n")
                        return
                    try:
                        lines = ["TASK " + t for t in self._tasks()] + ["THREAD " + t for t in self._threads()]
                        sample = "\n".join(lines)
                        if sample != self.last_sample:
                            self.last_sample = sample
                            fh.write(self._line("SAMPLE\n" + "\n".join("    " + ln for ln in lines)) + "\n")
                    except Exception as exc:
                        fh.write(self._line(f"(sample failed: {exc!r})") + "\n")
                    time.sleep(_INTERVAL_S)
        except Exception:
            logger.debug("Could not write stop trace", exc_info=True)


def arm(runner: Any, reason: str) -> None:
    """Start the trace for this process's stop (first call wins), if ``gateway.stop_trace`` is on."""
    global _trace
    if not _enabled(runner):
        return
    with _lock:
        if _trace is not None:
            _trace.write(f"MARK {reason} (already armed)")
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = getattr(runner, "_loop", None)
        try:
            path = None if log_to_stdout() else get_hermes_scratch_root() / "stop-trace" / f"{os.getpid()}.log"
            _trace = _Trace(path, loop)
            _trace.write(f"ARMED {reason} pid={os.getpid()} wall={time.time():.3f}")
            if _trace.thread is not None:
                _trace.thread.start()
        except Exception:
            _trace = None


def mark(label: str) -> None:
    """Record a phase boundary; a no-op unless a trace is armed."""
    t = _trace
    if t is not None:
        t.write(f"MARK {label} wall={time.time():.3f}")


def finish(label: str = "released") -> None:
    """The last mark: sampling ends ``_TAIL_S`` later."""
    t = _trace
    if t is not None:
        t.write(f"MARK {label} wall={time.time():.3f}")
        t.stop_at = time.monotonic() + _TAIL_S

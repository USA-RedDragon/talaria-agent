"""Opt-in interrupt/poll tracing for ``BaseEnvironment._wait_for_process``
(``HERMES_DEBUG_INTERRUPT=1``): loop entry/exit, interrupt/timeout detection and ~30s
heartbeats so "agent never sees the interrupt" reports can be diagnosed from agent.log."""

import codecs
import contextlib
import os
import threading
import time

from tools.environments.fd_wait import Wakeup, open_exit_fd, open_fd_waiter
from tools.interrupt import is_interrupted

_FMT = {
    "ENTER": "timeout=%ss activity_cb=%s initial_interrupt=%s",
    "INTERRUPT DETECTED": "iter=%d elapsed=%.1fs — killing process group",
    "TIMEOUT": "iter=%d timeout=%ss",
    "HEARTBEAT": "iter=%d elapsed=%.0fs interrupt=%s activity_cb=%s%s",
    "EXCEPTION_EXIT": "iter=%d elapsed=%.1fs — killing subprocess group before re-raise",
    "EXIT (natural)": "iter=%d elapsed=%.1fs returncode=%s"}


class _WaitTrace:
    """Per-wait debug tracer; every method is a no-op unless ``enabled``."""

    def __init__(self, proc, timeout, *, enabled: bool, logger):
        self.enabled = enabled
        self.iterations = 0
        if not enabled:
            return
        from tools.environments.base import get_activity_callback

        self._get_cb, self._log, self._timeout = get_activity_callback, logger, timeout
        self._tid = threading.current_thread().ident
        self._pid = getattr(proc, "pid", None)
        self._start = self._last_heartbeat = time.monotonic()
        self._cb_was_none = get_activity_callback() is None

    def _emit(self, event: str, *args) -> None:
        self._log.info(
            "[interrupt-debug] _wait_for_process %s tid=%s pid=%s " + _FMT[event],
            event, self._tid, self._pid, *args)

    def _elapsed(self) -> float:
        return time.monotonic() - self._start

    def enter(self) -> None:
        if self.enabled:
            self._emit("ENTER", self._timeout,
                       "set" if not self._cb_was_none else "MISSING", is_interrupted())

    def interrupted(self) -> None:
        if self.enabled:
            self._emit("INTERRUPT DETECTED", self.iterations, self._elapsed())

    def timed_out(self) -> None:
        if self.enabled:
            self._emit("TIMEOUT", self.iterations, self._timeout)

    def heartbeat(self) -> None:
        """Every ~30s: proves the loop is alive and reports whether the thread-local
        activity callback got clobbered by nested tool calls / executor thread reuse."""
        if not self.enabled or time.monotonic() - self._last_heartbeat < 30.0:
            return
        cb_now_none = self._get_cb() is None
        self._emit(
            "HEARTBEAT", self.iterations, self._elapsed(), is_interrupted(),
            "set" if not cb_now_none else "MISSING",
            " (LOST during run)" if cb_now_none and not self._cb_was_none else "")
        self._last_heartbeat = time.monotonic()
        self._cb_was_none = cb_now_none

    def exception_exit(self) -> None:
        if self.enabled:
            self._emit("EXCEPTION_EXIT", self.iterations, self._elapsed())

    def natural_exit(self, returncode) -> None:
        if self.enabled:
            self._emit("EXIT (natural)", self.iterations, self._elapsed(), returncode)

_AFTER_EXIT_IDLE_S = 0.3
_AFTER_EXIT_LIMIT_S = 2.0


class _BlockingWait:
    """One selector over a child's stdout, its pidfd and a :class:`Wakeup`: the caller's thread
    reads output and learns of exit with no drain thread and no poll. Mirrors ``_drain_stdout``:
    an incremental UTF-8 decoder with ``errors="replace"``, and after exit it reads until EOF or
    ``_AFTER_EXIT_IDLE_S`` idle, since a backgrounded grandchild may hold the pipe open."""

    def __init__(self, stdout_fd: int, exit_fd: int, selector) -> None:
        self.stdout_fd = stdout_fd
        self.exit_fd = exit_fd
        self.selector = selector
        self.wakeup = Wakeup()
        self.exited = False
        self.stdout_open = True
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        selector.add(exit_fd)
        selector.add(self.wakeup.fileno())

    @classmethod
    def open(cls, proc) -> "_BlockingWait | None":
        if os.name == "nt":
            return None
        stream = getattr(proc, "stdout", None)
        if stream is None:
            return None
        try:
            stdout_fd = stream.fileno()
        except Exception:
            return None
        if not isinstance(stdout_fd, int) or stdout_fd < 0:
            return None
        exit_fd = open_exit_fd(proc)
        if exit_fd is None:
            return None
        try:
            selector = open_fd_waiter(stdout_fd)
        except OSError:
            selector = None
        if selector is None:
            os.close(exit_fd)
            return None
        try:
            return cls(stdout_fd, exit_fd, selector)
        except BaseException:
            selector.close()
            os.close(exit_fd)
            raise

    def wait_once(self, output, timeout_s: float) -> None:
        for fd in self.selector.ready(timeout_s):
            if fd == self.stdout_fd and self.stdout_open:
                self._read(output)
            elif fd == self.exit_fd:
                self.exited = True

    def _read(self, output) -> bool:
        try:
            chunk = os.read(self.stdout_fd, 65536)
        except (ValueError, OSError):
            chunk = b""
        if not chunk:
            self.stop_stdout()
            return False
        output.append(self.decoder.decode(chunk))
        return True

    def stop_stdout(self) -> None:
        if self.stdout_open:
            self.stdout_open = False
            with contextlib.suppress(KeyError, ValueError, OSError):
                self.selector.remove(self.stdout_fd)

    def drain_after_exit(self, proc, output) -> None:
        limit = time.monotonic() + _AFTER_EXIT_LIMIT_S
        idle_since = time.monotonic()
        while self.stdout_open:
            now = time.monotonic()
            if now >= limit:
                break
            if now - idle_since >= _AFTER_EXIT_IDLE_S and (self.exited or proc.poll() is not None):
                break
            ready = self.selector.ready(min(_AFTER_EXIT_IDLE_S, limit - now))
            if self.exit_fd in ready:
                self.exited = True
            if self.stdout_fd in ready:
                if self._read(output):
                    idle_since = time.monotonic()
            elif self.wakeup.fileno() in ready:
                self.wakeup.consume()
        self.flush_decoder(output)

    def flush_decoder(self, output) -> None:
        with contextlib.suppress(Exception):
            if tail := self.decoder.decode(b"", final=True):
                output.append(tail)

    def reset_decoder(self) -> None:
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def release_stdout(self) -> None:
        self.stop_stdout()

    def close(self) -> None:
        self.stop_stdout()
        self.selector.close()
        self.wakeup.close()
        with contextlib.suppress(OSError):
            os.close(self.exit_fd)

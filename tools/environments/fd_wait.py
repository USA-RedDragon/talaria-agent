"""POSIX fd-readiness helper shared by the stdout drains and the PTY bridge.

``select.select()`` raises ``ValueError: filedescriptor out of range in select()``
once an fd reaches FD_SETSIZE (1024). A long-lived gateway/desktop process holds
that many open fds, and every drain swallowed that ValueError as "fd already
closed", silently discarding output (issue #94928).

``selectors.DefaultSelector`` (epoll on Linux, kqueue on macOS) has no FD_SETSIZE
ceiling. ``poll()`` is not the default: macOS ``poll()`` does not support device
fds and reports a PTY master as POLLNVAL, i.e. "ready" at once, so a PTY read loop
would spin a core. It stays the fallback because, unlike epoll/kqueue, it needs no
fd of its own.
"""

import errno
import os
import selectors
import stat
import sys
import weakref


class FdWaiter:
    """Readability wait on one fd. Owns a selector (epoll/kqueue are fds themselves):
    create it once per reader lifetime and ``close()`` it when the reader is done."""

    def __init__(self, fd: int, selector_cls):
        self._selector = selector_cls()
        try:
            self._selector.register(fd, selectors.EVENT_READ)
        except BaseException:
            self._selector.close()
            raise

    def wait(self, timeout_s: float) -> bool:
        """True as soon as the fd is readable (EOF and hangup included), False when
        *timeout_s* elapses idle."""
        return bool(self._selector.select(max(timeout_s, 0)))

    def add(self, fd: int) -> None:
        self._selector.register(fd, selectors.EVENT_READ)

    def remove(self, fd: int) -> None:
        self._selector.unregister(fd)

    def ready(self, timeout_s: float | None) -> set[int]:
        """The registered fds that are readable, waiting up to *timeout_s* (None: until one is)."""
        return {key.fd for key, _ in self._selector.select(None if timeout_s is None else max(timeout_s, 0))}

    def close(self) -> None:
        self._selector.close()


def open_fd_waiter(fd: int):
    """Return an :class:`FdWaiter` for *fd*, or None only when *fd* is closed/invalid
    and there is nothing to drain. Raises OSError when no safe wait exists."""
    try:
        return FdWaiter(fd, selectors.DefaultSelector)
    except ValueError:
        return None
    except OSError as exc:
        if exc.errno == errno.EBADF:
            return None
        # The selector itself could not be set up (EMFILE: the process is at its fd limit)
        # while the fd is still live. poll() needs no extra fd; never report that as EOF.
        # On macOS it is no wait at all for a device (PTY): raise rather than spin.
        if sys.platform == "darwin" and stat.S_ISCHR(os.fstat(fd).st_mode):
            raise
    return FdWaiter(fd, selectors.PollSelector)


def open_exit_fd(proc) -> int | None:
    """A pidfd that turns readable when *proc* exits, or None where the platform, the handle or
    the host cannot give one (callers then poll). Only for a child not yet reaped. A handle with no
    host process (a device command) may offer ``exit_fileno()``: a new fd, owned by the caller, that
    turns readable once ``poll()`` reports the exit."""
    exit_fileno = getattr(proc, "exit_fileno", None)
    if callable(exit_fileno):
        try:
            fd = exit_fileno()
        except Exception:
            return None
        return fd if isinstance(fd, int) and not isinstance(fd, bool) and fd >= 0 else None
    pid = getattr(proc, "pid", None)
    if not hasattr(os, "pidfd_open") or not isinstance(pid, int) or pid <= 0:
        return None
    if getattr(proc, "returncode", None) is not None:
        return None
    try:
        fd = os.pidfd_open(pid)
    except OSError:
        return None
    if getattr(proc, "returncode", None) is not None:
        os.close(fd)
        return None
    return fd


def _close_fds(*fds: int) -> None:
    for fd in fds:
        try:
            os.close(fd)
        except OSError:
            pass


class Wakeup:
    """A self-pipe another thread pokes to end a selector wait early. Its fds close with
    ``close()`` or, failing that, when it is collected."""

    def __init__(self) -> None:
        self._read, self._write = os.pipe()
        os.set_blocking(self._read, False)
        os.set_blocking(self._write, False)
        self._finalizer = weakref.finalize(self, _close_fds, self._read, self._write)

    def fileno(self) -> int:
        return self._read

    def poke(self) -> None:
        try:
            os.write(self._write, b"\0")
        except OSError:
            pass

    def consume(self) -> None:
        try:
            while os.read(self._read, 512):
                pass
        except OSError:
            pass

    def close(self) -> None:
        self._finalizer()

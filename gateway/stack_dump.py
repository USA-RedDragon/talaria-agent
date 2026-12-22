"""SIGUSR2 all-thread stack dumps rendered in Python on a dumper thread, never in signal context.

``faulthandler.register(SIGUSR2, all_threads=True)`` walks every thread state inside the C signal
handler without the GIL. On Python 3.14 it also calls ``pthread_getname_np`` on each one's
``pthread_t``. A thread that exits during the walk leaves a freed thread state and a dangling
handle behind, so the dump prints ``<freed thread state>`` or segfaults the whole gateway
(Dec 3 2026: ``Fatal Python error: Segmentation fault`` under ``pthread_getname_np``).

Here the handler only sets an event. A daemon thread waits on it and writes every thread's stack
from ``sys._current_frames()`` (file:line and function, innermost first, no locals) while holding
the GIL, so thread states cannot be freed under it. Signals that arrive during a dump fold into
the next one.
"""

from __future__ import annotations

import contextlib
import faulthandler
import logging
import os
import signal
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

MAX_FRAMES = 60

_lock = threading.Lock()
_path: Optional[Path] = None
_wake = threading.Event()
_signaling = False
_thread: Optional[threading.Thread] = None
_dumps = 0


def _stack_lines(frame: Any) -> list[str]:
    lines = []
    while frame is not None and len(lines) < MAX_FRAMES:
        code = frame.f_code
        lines.append(f'  File "{code.co_filename}", line {frame.f_lineno} in {code.co_name}')
        frame = frame.f_back
    if frame is not None:
        lines.append("  ...")
    return lines or ["  <no Python frame>"]


def format_all_stacks() -> str:
    """Every Python thread's stack, innermost frame first. Call with the GIL (any Python code)."""
    me = threading.get_ident()
    names = {t.ident: t.name for t in threading.enumerate()}
    out = [f"=== stack dump {datetime.now(UTC).isoformat()} pid={os.getpid()} ==="]
    for ident, frame in sys._current_frames().items():
        if ident == me:
            continue
        out.append("")
        out.append(f"Thread {ident:#018x} [{names.get(ident, 'unnamed')}] (most recent call first):")
        out.extend(_stack_lines(frame))
    return "\n".join(out) + "\n\n"


def _write_dump() -> None:
    global _dumps
    with _lock:
        path = _path
    if path is None:
        return
    from hermes_logging import log_to_stdout

    if log_to_stdout():
        logger.warning("Gateway received SIGUSR2 stack dump request (pid=%s)", os.getpid())
        _dumps += 1
        return
    try:
        text = format_all_stacks()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:  # windows-footgun: ok (append dump target)
            fh.write(text)
        _dumps += 1
    except Exception:
        logger.debug("could not write the SIGUSR2 stack dump", exc_info=True)


def _run() -> None:
    while True:
        _wake.wait()
        _wake.clear()
        _write_dump()


def _on_signal(_signum: int, _frame: Any) -> None:
    global _signaling
    if _signaling:
        return
    _signaling = True
    try:
        _wake.set()
    finally:
        _signaling = False


def install(path: Path) -> bool:
    """Send SIGUSR2 dumps to *path* (appended). Main thread only; a later call moves the target.
    Returns False where SIGUSR2 does not exist or the handler cannot be set."""
    global _path, _thread
    sig = getattr(signal, "SIGUSR2", None)
    if sig is None:
        return False
    with _lock:
        _path = Path(path)
        if _thread is None or not _thread.is_alive():
            _thread = threading.Thread(target=_run, name="sigusr2-stack-dump", daemon=True)
            _thread.start()
    # A faulthandler registration from an older code path would keep the unsafe C dump.
    with contextlib.suppress(Exception):
        faulthandler.unregister(sig)
    signal.signal(sig, _on_signal)
    return True


def uninstall() -> None:
    """Restore SIGUSR2's default disposition and stop writing (tests)."""
    global _path
    sig = getattr(signal, "SIGUSR2", None)
    with _lock:
        _path = None
    if sig is not None:
        with contextlib.suppress(Exception):
            signal.signal(sig, signal.SIG_DFL)

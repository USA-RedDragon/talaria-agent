"""Turn lease holders this process admitted and has not released (``sessions.reclaim_orphaned_turn_leases``).

A turn releases its lease row in its own ``finally``. When that one write fails (the state.db write lock
held past the write patience, a closed store), the row stays until its TTL runs out, 300 s after its
last renewal, and every model pick, reset or compress on the visibly idle session is refused or
deferred meanwhile. With the setting on, a lease row whose holder names this very process, but no turn
of this process still holds, is stale like a dead process's row: acquisition and the mutation guards
reclaim it at once. A holder is registered before its row is written and dropped once its turn tried
the release, so a running turn's row is never taken.
"""
import os
import threading

from process_identity import holder_namespace_token

_lock = threading.Lock()
_live: set = set()
_enabled = False


def set_enabled(value) -> None:
    global _enabled
    _enabled = value is True


def admitted(holder: str) -> None:
    with _lock:
        _live.add(holder)


def released(holder: str) -> None:
    with _lock:
        _live.discard(holder)


def orphaned(holder) -> bool:
    """True when the setting is on and *holder* is a turn holder of this process no live turn holds."""
    if not _enabled or not isinstance(holder, str):
        return False
    if not holder.startswith(f"pid={os.getpid()}{holder_namespace_token()}:turn="):
        return False
    with _lock:
        return holder not in _live

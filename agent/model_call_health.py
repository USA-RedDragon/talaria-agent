"""When each provider last answered a model call in this process.

Recorded for every completed provider response (agent/turn_usage.py). The cron scheduler reads it to
learn that a provider or the network came back (cron/transient_catchup.py) without a probe of its
own: the first successful model call by any chat clears a pending catch-up.
"""

from __future__ import annotations

import threading
import time
from typing import Optional

_lock = threading.Lock()
_last: dict[str, float] = {}


def note_success(provider: Optional[str], *, at: Optional[float] = None) -> None:
    stamp = time.time() if at is None else float(at)
    key = str(provider or "").strip().lower()
    with _lock:
        _last[key] = max(stamp, _last.get(key, 0.0))
        _last["*"] = max(stamp, _last.get("*", 0.0))


def success_since(since: float, *, provider: Optional[str] = None) -> bool:
    """True when a model call succeeded after *since*, on *provider* (None: any provider)."""
    key = "*" if provider is None else str(provider).strip().lower()
    with _lock:
        return _last.get(key, 0.0) > since


def reset() -> None:
    with _lock:
        _last.clear()

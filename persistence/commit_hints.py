from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
from pathlib import Path
from threading import Lock
from weakref import WeakSet

_lock = Lock()
_subscribers: dict[Path, WeakSet[CommitHints]] = {}


class CommitHints:
    def __init__(self, paths: Iterable[Path] = ()) -> None:
        self._paths: set[Path] = set()
        self._pending: OrderedDict[Path, None] = OrderedDict()
        self.watch(paths)

    def watch(self, paths: Iterable[Path]) -> None:
        targets = {path.expanduser().resolve() for path in paths}
        with _lock:
            for path in self._paths - targets:
                subscribers = _subscribers[path]
                subscribers.discard(self)
                if not subscribers:
                    del _subscribers[path]
            for path in targets - self._paths:
                subscribers = _subscribers.get(path)
                if subscribers is None:
                    subscribers = _subscribers[path] = WeakSet()
                subscribers.add(self)
            self._paths = targets
            for path in self._pending.keys() - targets:
                del self._pending[path]

    def take(self, *, limit: int | None = None) -> set[Path]:
        with _lock:
            if limit is not None and limit < len(self._pending):
                return {self._pending.popitem(last=False)[0] for _ in range(limit)}
            pending, self._pending = self._pending, OrderedDict()
        return set(pending)

    def close(self) -> None:
        self.watch(())

    def __enter__(self) -> CommitHints:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def has_subscribers(path: Path) -> bool:
    return path in _subscribers


def publish_commit(path: Path) -> None:
    if path not in _subscribers:
        return
    with _lock:
        subscribers = _subscribers.get(path)
        if subscribers is not None:
            for subscriber in subscribers:
                subscriber._pending[path] = None
            if not subscribers:
                del _subscribers[path]

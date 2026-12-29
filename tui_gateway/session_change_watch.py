from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from persistence.commit_hints import CommitHints
from persistence.conversation.sessions import INTERNAL_LISTING_SOURCES
from persistence.core.errors import PersistenceError, StoreContention
from persistence.housekeeping.maintenance import SessionWatchRevision
from persistence_assembly import session_watch_snapshot

_ROSTER_INTERVAL_S = 5.0
_RECONCILE_INTERVAL_S = 5.0
_RECONCILE_PER_PASS = 2
_HINTS_PER_PASS = 4
_UNLISTED = frozenset(INTERNAL_LISTING_SOURCES) | {'api_server'}
_FileSignature = tuple[int, int, int, int, int]
_Roster = Callable[[], Iterable[tuple[Path, Path]]]
_RosterStamp = tuple[Path, int, int]


@dataclass(slots=True)
class _WatchedStore:
    home: Path
    due: float
    announce: bool
    fingerprint: tuple[_FileSignature | None, _FileSignature | None] | None = None
    revision: SessionWatchRevision | None = None
    running: frozenset[str] | None = None
    legacy: tuple | None = None


class RevisionSessionWatch:
    def __init__(self, cap: int, signatures: dict, legacy_signature: Callable[[Path], tuple | None], *,
                 complete_running: bool) -> None:
        self.complete_running = complete_running
        self.signatures = signatures
        self.legacy_signature = legacy_signature
        self.cap = cap
        self.hints = CommitHints()
        self.scopes: dict[Path, _WatchedStore] = {}
        self.reconcile: deque[Path] = deque()
        self.initial_pending: set[Path] = set()
        self.initial_delayed = False
        self.roster_stamp: _RosterStamp | None = None
        self.running: Counter[str] = Counter()
        self.active_paths: set[Path] = set()
        self.unknown_running: set[Path] = set()
        self.changed_homes: set[Path] = set()
        self.next_roster = float('-inf')
        self.sent_at = float('-inf')
        self.changed = False
        self.changed_ids: set[str] | None = set()

    def close(self) -> None:
        self.hints.close()

    def _invalidate(self, ids: set[str] | None = None, *, home: Path | None = None) -> None:
        self.changed = True
        if ids is None or self.changed_ids is None or len(self.changed_ids | ids) > self.cap:
            self.changed_ids = None
            self.changed_homes.clear()
        else:
            self.changed_ids.update(ids)
            if ids and home is not None:
                self.changed_homes.add(home)
                if len(self.changed_homes) > self.cap:
                    self._invalidate()

    def _forget_running(self, path: Path, running: frozenset[str] | None) -> None:
        self.active_paths.discard(path)
        if running is None:
            self.unknown_running.discard(path)
        else:
            for sid in running:
                self.running[sid] -= 1
                if not self.running[sid]:
                    del self.running[sid]

    def _set_roster(self, now: float, paths: _Roster) -> None:
        initial = self.next_roster == float('-inf')
        current = {path.resolve(): home for home, path in paths()}
        if initial:
            self.initial_pending.update(current)
        old = self.scopes
        removed = {path for path, scope in old.items() if current.get(path) != scope.home}
        for path in removed:
            self._forget_running(path, old.pop(path).running)
            self._invalidate()
        if removed:
            self.initial_pending.difference_update(removed)
            self.reconcile = deque(path for path in self.reconcile if path not in removed)
        for path, home in current.items():
            if path not in old:
                old[path] = _WatchedStore(home, now, not initial)
                self.reconcile.append(path)
                self.unknown_running.add(path)
        self.hints.watch(current)
        self.next_roster = now + _ROSTER_INTERVAL_S

    def tick(self, now: float, paths: _Roster, *, roster_stamp: _RosterStamp,
             serves: Callable[[Path], bool], floor: float) -> dict | None:
        if now >= self.next_roster or roster_stamp != self.roster_stamp:
            self._set_roster(now, paths)
            self.roster_stamp = roster_stamp
        work = dict.fromkeys(self.hints.take(limit=_HINTS_PER_PASS), True)
        for _ in range(_RECONCILE_PER_PASS):
            if not self.reconcile or self.scopes[self.reconcile[0]].due > now:
                break
            path = self.reconcile.popleft()
            self.scopes[path].due = now + _RECONCILE_INTERVAL_S
            self.reconcile.append(path)
            work.setdefault(path, False)
        for path, hinted in work.items():
            scope = self.scopes.get(path)
            if scope is None:
                continue
            if serves(scope.home):
                self._sample(path, scope, hinted)
                if scope.legacy is not None:
                    scope.due = now
            else:
                self._invalidate()
        if self.initial_pending:
            self.initial_pending.difference_update(work)
            if self.initial_pending:
                self.initial_delayed = True
        if not self.initial_pending and self.initial_delayed:
            self.initial_delayed = False
            self._invalidate()
        if not self.changed or now - self.sent_at < floor:
            return None
        if any(not serves(home) for home in self.changed_homes):
            self._invalidate()
        payload = {}
        if (not self.unknown_running and len(self.running) <= self.cap and len(self.active_paths) <= self.cap
                and all(serves(self.scopes[path].home) for path in self.active_paths)):
            payload['running'] = sorted(self.running)
        if self.changed_ids is not None:
            payload['session_ids'] = sorted(self.changed_ids)
        self.changed = False
        self.changed_ids = set()
        self.changed_homes.clear()
        self.sent_at = now
        return payload

    def _sample(self, path: Path, scope: _WatchedStore, hinted: bool) -> None:
        fingerprint = _fingerprint(path), _fingerprint(path.with_name(f'{path.name}-wal'))
        main, _ = fingerprint
        old = scope.revision
        before = scope.fingerprint
        same_file = before is not None and main is not None and before[0] is not None and main[:2] == before[0][:2]
        result = None
        if main is not None:
            try:
                result = session_watch_snapshot(path, main[:2], old if same_file else None, self.cap, self.complete_running)
            except StoreContention:
                if same_file and old is not None:
                    return
            except (PersistenceError, OSError, ValueError):
                pass
            if (current := _fingerprint(path)) is None or current[:2] != main[:2]:
                result = None
        if result is None:
            legacy = self.legacy_signature(path) if main is not None else None
            if scope.announce or old is not None or (before is not None and legacy != scope.legacy):
                self._invalidate()
            scope.legacy = legacy
            revision = None
            running = frozenset() if main is None else None
            if legacy is not None and legacy[0] == 'rows':
                running = legacy[3] if len(legacy[3]) <= self.cap else None
        else:
            scope.legacy = None
            revision, rows = result.revision, result.rows
            running = revision.running
            if rows is None or old is None:
                if scope.announce or hinted or before is not None:
                    self._invalidate()
            elif old.projection != revision.projection:
                self._invalidate(_listed_ids(scope.home, rows), home=scope.home)
            elif running != scope.running or (running is None and old.admissions != revision.admissions):
                self._invalidate(set())
        if running != scope.running:
            self._forget_running(path, scope.running)
            if running is None:
                self.unknown_running.add(path)
            else:
                self.running.update(running)
                if running:
                    self.active_paths.add(path)
        scope.revision, scope.fingerprint, scope.running, scope.announce = revision, fingerprint, running, False


def _fingerprint(path: Path) -> _FileSignature | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _listed_ids(home: Path, rows: tuple[tuple[str, str | None], ...]) -> set[str]:
    from hermes_cli.session_listing import show_subagent_sessions

    unlisted = _UNLISTED
    if any(source == 'subagent' for _, source in rows) and not show_subagent_sessions(home):
        unlisted |= {'subagent'}
    return {sid for sid, source in rows if source not in unlisted}

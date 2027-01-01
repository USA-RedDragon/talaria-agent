"""Files and folders the agents of a chat created, kept per chat so nothing an agent leaves behind is lost.

A path is recorded for a chat only with evidence that one of its own agents made it, and only when it did not
exist before:

* the file tools (``write_file``, ``patch``): the top-most folder or file a write created, probed before it ran;
* a trace (source ``trace``, the strongest): a Talaria device with the talaria-fstrack helper traces the files
  the command's own processes created and puts the top-most ones in the result (``result["trace"]`` and the
  ``created_paths`` items with source ``trace``). A traced top-most path is recorded at any depth, regardless of
  the command's words, if owned by the device user or root and not at or inside an explicit shared cache, package
  store or temp root. The device folds descendants only under paths the command also created and sends at most
  500 tops in device order; this store also caps each report at 500 and never claims a pre-existing parent.
  For foreground traces, ``leftovers list`` reports tops omitted by either cap as a lane count, not as a path.
  Entries keep their creator ``uid`` and ``sudo``; the tool never deletes paths marked as needing root;
* known command patterns (``mkdir``, ``git worktree add``, ``-o``/``--output``, ``>`` redirects, ``mktemp``,
  ``docker volume create``), only for a command that was not traced (or whose trace lost events): a path the
  command's own words name, absent before it ran and present after it succeeded. Only ``mkdir -p`` and ``git
  worktree add`` make parent folders, so only they record a new parent, and only while it holds nothing but the
  way to the target.

Timing is never evidence: a Talaria device's report of the paths that appeared while a command ran (inotify,
devices v0.32.18 to v0.32.23) is ignored, because inotify names no process and the report held other chats',
the user's and builds' files. Records from it are dropped when read (``purge_unproven``).

Each entry keeps the path, which chat or subagent created it, the tool or command, the time, the size and
whether it still exists. Before an agent reports done it is shown what it created that still exists
(``agent/turn_stop_gates.py``) and deletes each item, keeps it with a reason or hands it to the user
(the ``leftovers`` tool). Nothing is ever deleted automatically. Deleting a recorded path needs no approval
card (``tools/approval_own_jobs.py``), for the chat's own agents only.

An agent manages its own lane: the paths it created and those of every subagent below it (a parent owns its
subagents), live or finished; ``leftovers(action="list" | "keep" | "hand_over" | "delete")`` never reaches a
sibling's, a parent's or another chat's. What a subagent decided passes to its parent's gate when the subagent
finishes, and a keep that is a day old is asked about again at the next real final answer.
"""

from __future__ import annotations

import bisect
import collections
import contextlib
import contextvars
import fcntl
import functools
import itertools
import json
import logging
import math
import os
import posixpath
import re
import secrets
import shlex
import sys
import threading
import time
import weakref
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Iterable, Optional

from agent.phase_cpu import phase_function
from tools.created_paths import cold_rows as cold, listing_cache, packed
from tools.created_paths.base_store import decode_record, replace_base, sync_parent, unpack_covered
from tools.created_paths.cache_paths import (
    CommandPlans, absolute_path, backend_cache_env, cache_roots, cached_trace as _cached_trace, command_cache_roots,
    discover_caches, shell_batches,
)
from tools.created_paths.command_text import command_candidates, resolve, split_words
from tools.created_paths.local_append import Run, env_run as env_run, plain_append_home

logger = logging.getLogger(__name__)

MAX_NOTICE_ITEMS = 40
STALE_KEEP_S = 24 * 3600
_DECISIONS = ("keep", "hand_over")
VOLUME_PREFIX = "docker-volume:"
_LOCK = threading.RLock()
_SAFE_KEY = re.compile(r"[^A-Za-z0-9_.-]")
# Kernel filesystems: nothing on them is a file anyone made or can remove. The mount points below exist on every
# Linux; the rest is told from the machine's mount table by file system type, never by path text alone.
_KERNEL_MOUNTS = ("/proc", "/sys", "/dev")
_PSEUDO_TYPES = frozenset({
    "proc", "sysfs", "devtmpfs", "devpts", "cgroup", "cgroup2", "securityfs", "debugfs", "tracefs", "mqueue",
    "pstore", "bpf", "configfs", "fusectl", "binfmt_misc", "autofs", "hugetlbfs", "selinuxfs", "efivarfs",
    "rpc_pipefs", "nsfs", "overlay-proc", "fuse.portal", "fuse.gvfsd-fuse"})
_RAM_TYPES = frozenset({"tmpfs", "ramfs"})
_PROTECTED = frozenset({"/", "/home", "/root", "/tmp", "/var", "/usr", "/etc", "/opt", "/srv", "/mnt", "/media"})


# --- identity ---------------------------------------------------------------------------------------------

def chat_key(agent: Any) -> str:
    """The chat the agent works for: the compression-lineage root of the root chat, shared by its subagents."""
    if agent is None:
        return ""
    try:
        from agent.prompt_cache_scope import conversation_id
        key = conversation_id(agent)
        if isinstance(key, str) and key:
            return key
    except Exception:
        logger.debug("created paths: no conversation id", exc_info=True)
    for attr in ("_approval_review_root_session", "session_id"):
        value = getattr(agent, attr, None)
        if isinstance(value, str) and value:
            return value
    return ""


def creator_id(agent: Any) -> str:
    """The subagent id of a subagent, the chat key of a chat's own agent."""
    sid = getattr(agent, "_subagent_id", None)
    if isinstance(sid, str) and sid:
        return sid
    return chat_key(agent)


def task_name(agent: Any) -> str:
    """A subagent's task, the first line of its goal, for people to read instead of its id."""
    goal = getattr(agent, "_delegate_goal", None)
    if not isinstance(goal, str):
        return ""
    line = " ".join(goal.strip().split("\n", 1)[0].split())
    return line[:120]


def _parent_id(agent: Any) -> str:
    parent = getattr(agent, "_parent_subagent_id", None)
    return parent if isinstance(parent, str) and parent else ""


def current_agent() -> Any:
    try:
        from agent.subagent_lifecycle import get_active_subagent_parent
        return get_active_subagent_parent()
    except Exception:
        return None


# --- the store --------------------------------------------------------------------------------------------

def store_dir() -> Path:
    from hermes_constants import get_hermes_home
    return Path(get_hermes_home()) / "created_paths"


def _file(key: str) -> Path:
    return store_dir() / (_SAFE_KEY.sub("_", key)[:200] + ".json")


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(map(_freeze, value))
    return value


def _journal(path: Path) -> Path:
    return path.with_name(path.name[:-len(".json")] + ".log")


@contextlib.contextmanager
def _locked(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(_journal(path), os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        with _read_gate(path):
            yield fd
    finally:
        os.close(fd)


class _Index:
    """Lookups over one ledger version that a record extends in place instead of rebuilding."""

    __slots__ = ("clear", "covered_by", "creators", "dirs", "foreign", "index", "keys", "listing_changes",
                 "live", "pos", "sorted", "unique")

    def __init__(self, data: dict):
        entries = data["entries"]
        index = {cold.path_of(e): e for e in cold.records(entries)}
        self.listing_changes: Optional[dict[str, Optional[float]]] = None
        self.sorted: Optional[list] = None
        self.covered_by = {cold.path_of(c): cold.path_of(e) for e in cold.stored(entries) for c in cold.children(e)}
        self.unique = len(index) == len(entries) + sum(len(cold.children(e)) for e in cold.stored(entries))
        self.keys = [float(i) for i in range(len(entries))]
        self.pos = {cold.path_of(e): self.keys[i] for i, e in enumerate(cold.stored(entries))}
        live = {p: e for p, e in index.items() if cold.exists(e) and _valid_path(p) and p == posixpath.normpath(p)}
        if isinstance(entries, cold.Rows):
            self.index, self.live = cold.RowMap(index), cold.RowMap(live)
        else:
            self.index, self.live = index, live
        self.dirs: set[str] = set()
        for p in self.live:
            self.dirs.update(_ancestors(p))
        self.clear: dict = {}
        self.creators: Optional[dict[str, set]] = None
        self.foreign: Optional[tuple[object, set[str]]] = None

    def _listing_change(self, path):
        if self.listing_changes is not None:
            self.listing_changes.setdefault(path, self.pos.get(path))

    def _change_root(self, root, adding):
        self._listing_change(cold.path_of(root))
        if self.foreign is not None:
            path = cold.path_of(root)
            if _valid_path(path):
                if path.endswith("/"):
                    self.foreign = None
                else:
                    self.foreign[1].add(path)
        if self.creators is not None:
            self._group(root, adding)

    def _group(self, root, adding):
        path = cold.path_of(root)
        for raw in itertools.chain((root,), cold.children(root)):
            if cold.exists(raw):
                by = str((raw[2] if type(raw) is tuple else raw.get("by")) or "")
                if adding:
                    self.creators.setdefault(by, set()).add(path)
                elif by in self.creators:
                    self.creators[by].discard(path)
                    if not self.creators[by]:
                        del self.creators[by]

    def lane_roots(self, entries, creators):
        if self.creators is None:
            self.creators = {}
            for raw in cold.stored(entries):
                self._group(raw, True)
        paths = set()
        for by in creators:
            paths.update(self.creators.get(by, ()))
        return [self.index[path] for path in sorted(paths, key=self.pos.__getitem__)]

    def under(self, p: str) -> list:
        """Every held absolute path that starts with ``p`` followed by a slash, in sorted order."""
        if self.sorted is None:
            self.sorted = sorted(q for q in self.index if isinstance(q, str) and q.startswith("/"))
        prefix = p.rstrip("/") + "/"
        lo = bisect.bisect_left(self.sorted, prefix)
        hi = bisect.bisect_left(self.sorted, prefix[:-1] + "0", lo)
        return self.sorted[lo:hi]

    def _sort_add(self, p: Any) -> None:
        if self.sorted is not None and isinstance(p, str) and p.startswith("/"):
            i = bisect.bisect_left(self.sorted, p)
            if i == len(self.sorted) or self.sorted[i] != p:
                self.sorted.insert(i, p)

    def _sort_drop(self, p: Any) -> None:
        if self.sorted is not None and isinstance(p, str) and p.startswith("/"):
            i = bisect.bisect_left(self.sorted, p)
            if i < len(self.sorted) and self.sorted[i] == p:
                del self.sorted[i]

    def slot(self, p: Any) -> Optional[int]:
        """Where the top-level row at ``p`` sits in the entries list, found by its order key."""
        k = self.pos.get(p)
        if k is None:
            return None
        i = bisect.bisect_left(self.keys, k)
        return i if i < len(self.keys) and self.keys[i] == k else None

    def _renumber(self, entries: list) -> None:
        self.listing_changes = None
        self.keys = [float(i) for i in range(len(entries))]
        self.pos = {e.get("path"): float(i) for i, e in enumerate(entries) if isinstance(e, dict)}

    def _keys_after(self, i: int, n: int) -> list:
        lo = self.keys[i]
        hi = self.keys[i + 1] if i + 1 < len(self.keys) else lo + n + 1
        step = (hi - lo) / (n + 1)
        out = [lo + step * (j + 1) for j in range(n)]
        if all(a < b for a, b in zip((lo, *out), (*out, hi))):
            return out
        return []

    def _splice(self, entries: list, i: int, rows: list) -> None:
        self._change_root(entries[i], False)
        for row in rows:
            self._change_root(row, True)
        old = entries[i].get("path")
        if self.pos.get(old) == self.keys[i]:
            del self.pos[old]
        if not rows:
            del entries[i], self.keys[i]
            return
        extra = self._keys_after(i, len(rows) - 1) if len(rows) > 1 else []
        if len(extra) != len(rows) - 1:
            self._renumber(entries)
            self.pos.pop(old, None)
            extra = self._keys_after(i, len(rows) - 1)
        entries[i:i + 1] = rows
        self.keys[i + 1:i + 1] = extra
        for r, k in zip(rows, (self.keys[i], *extra)):
            self.pos[r.get("path")] = k

    def _append(self, entries: list, e: dict) -> None:
        self._change_root(e, True)
        k = self.keys[-1] + 1.0 if self.keys else 0.0
        entries.append(e)
        self.keys.append(k)
        self.pos[e.get("path")] = k

    def root_of(self, p: str) -> Optional[str]:
        rp = self.covered_by.get(p, p)
        return rp if rp in self.pos else None

    def _refresh_roots(self, entries, rows):
        updates = []
        for path, row in rows.items():
            slot = self.slot(path)
            if slot is None or 'covered' in row or 'size' not in row:
                return False
            old = entries[slot]
            if self.live.get(path) is not old or old.get('dir') is not row.get('dir'):
                return False
            if 'covered' in old:
                row = {**row, 'covered': old['covered']}
            expected = {**old, 'size': row['size']}
            if 'checked' in row:
                expected['checked'] = row['checked']
            if row != expected:
                return False
            updates.append((slot, path, row))
        for slot, path, row in updates:
            self._listing_change(path)
            entries[slot] = self.index[path] = self.live[path] = row
        self.clear.clear()
        return True

    def replace(self, entries: list, rows: dict, drops: set, added: tuple = (), uncover: frozenset = frozenset()) -> bool:
        """Swap changed rows (path -> row), drop rows (path, time) and append new rows, recompacting only the roots
        they touch, as ``_compact_entries`` of the whole ledger would; False when it cannot tell."""
        if self.unique and not (added or drops or uncover) and self._refresh_roots(entries, rows):
            return True
        touched: set[str] = set()
        new = [e.get("path") for e in added]
        if len(set(new)) != len(new) or any(not isinstance(p, str) or p in self.index or p in rows for p in new):
            return False
        for p in (*rows, *(p for p, _ in drops), *new):
            if not isinstance(p, str):
                return False
            if p not in self.index and p not in new:
                return False
            for q in (p, *_ancestors(p)):
                rp = self.root_of(q) if q in self.index else None
                if rp is not None:
                    touched.add(rp)
            if p in self.dirs:
                touched.update(r for r in self.under(p) if r in self.pos)
        found = [self.slot(r) for r in touched]
        if None in found:
            return False
        slots = sorted(found)
        if any(not isinstance(entries[i], dict) or entries[i].get("path") not in touched for i in slots):
            return False
        group, origin, covered_by = [], {}, {}
        for i in slots:
            root = entries[i]
            rp = root["path"]
            for e in (root, *root.get("covered", ())):
                p = e.get("path")
                if p in origin:
                    return False
                origin[p] = rp
                if (p, e.get("time")) in drops:
                    continue
                if p in self.covered_by and p not in uncover:
                    covered_by[p] = self.covered_by[p]
                group.append(rows.get(p, e))
        for e in added:
            origin[e["path"]] = None
            group.append(e)
        out = _compact_entries(group, covered_by)
        placed: dict[str, list] = {}
        for e in out:
            placed.setdefault(origin[e.get("path")], []).append(e)
        gone = set()
        for i in slots:
            root = entries[i]
            for e in (root, *root.get("covered", ())):
                p = e.get("path")
                self.index.pop(p, None)
                self.covered_by.pop(p, None)
                self.live.pop(p, None)
                gone.add(p)
        for i in reversed(slots):
            self._splice(entries, i, placed.get(entries[i]["path"], []))
        for e in placed.get(None, ()):
            self._append(entries, e)
        for e in out:
            for c in (e, *e.get("covered", ())):
                p = c.get("path")
                if p not in gone:
                    self._sort_add(p)
                gone.discard(p)
                self.index[p] = c
                if c is not e:
                    self.covered_by[p] = e["path"]
                if c.get("exists", True) and _valid_path(p) and p == posixpath.normpath(p):
                    self.live[p] = c
                    self.dirs.update(_ancestors(p))
        for p in gone:
            self._sort_drop(p)
        self.clear.clear()
        return True

    def fold_in(self, entries: list, e: dict) -> bool:
        """Add a new row as ``_compact_entries`` of the whole ledger would place it; False when it cannot tell."""
        p = e.get("path")
        if not isinstance(p, str):
            return False
        if p in self.index:
            return not self.index[p].get("exists", True) and self.replace(entries, {p: e}, set())
        if not (e.get("exists", True) and _valid_path(p) and p == posixpath.normpath(p)):
            self._append(entries, e)
            self.index[p] = e
            self._sort_add(p)
            return True
        if p in self.dirs:
            return self.replace(entries, {}, set(), (e,))
        ancestors = _ancestors(p)
        for q in ancestors:
            parent = self.live.get(q)
            if parent is None:
                continue
            if _same_scope(parent, e):
                rp = self.covered_by.get(q, q)
                i, root = self.slot(rp), self.live.get(rp)
                if i is None or root is None or entries[i] is not root or self.index.get(rp) is not root:
                    return False
                covered = cold.cover(root.get("covered", ()), e)
                grown = {**root, "covered": covered,
                         "size": max(int(root.get("size") or 0), int(e.get("size") or 0))}
                self._listing_change(rp)
                entries[i] = self.live[rp] = self.index[rp] = grown
                self.covered_by[p] = rp
                self.live[p] = self.index[p] = e
                self._sort_add(p)
                self.dirs.update(ancestors)
                return True
            break
        self._append(entries, e)
        self.live[p] = self.index[p] = e
        self._sort_add(p)
        self.dirs.update(ancestors)
        return True


class _JournalRows(Sequence):
    """An immutable base and the complete matching journal prefix at a cold read's stamp."""

    def __init__(self, data, operations, count):
        self._base = data
        self._operations = operations
        self._count = count
        self._lock = threading.Lock()
        self._rows = self._index = None

    def _materialize(self):
        with self._lock:
            if self._rows is None:
                data = {**self._base, "entries": list(self._base["entries"])}
                ix = _Index(data)
                for op in self._operations:
                    ix = _apply(data, ix, op)
                self._index = ix
                self._rows = data["entries"]
                self._base = self._operations = None
            return self._rows

    def take_index(self):
        self._materialize()
        with self._lock:
            ix, self._index = self._index, None
            return ix

    def __iter__(self):
        return iter(self._materialize())

    def __getitem__(self, i):
        return self._materialize()[i]

    def __len__(self):
        return self._count if self._rows is None else len(self._rows)


@dataclass
class _Ledger:
    stamp: Optional[tuple]
    data: dict
    offset: int = 0
    ix: Optional[_Index] = field(default=None, repr=False, compare=False)
    retire_memo: dict = field(default_factory=dict, repr=False, compare=False)
    lane_memo: dict = field(default_factory=dict, repr=False, compare=False)
    index_lock: Any = field(default_factory=threading.Lock, repr=False, compare=False)
    plans: CommandPlans = field(default_factory=CommandPlans, repr=False, compare=False)
    lane_rows: dict = field(default_factory=dict, repr=False, compare=False)
    live_by_creator: Optional[cold.LiveByCreator] = field(default=None, repr=False, compare=False)
    listing_index: Optional[_Listing] = field(default=None, repr=False, compare=False)
    packed_counts: bool = False
    durable: bool = False

    def inherit_lanes(self, prior: Optional[_Ledger]) -> _Ledger:
        if prior is not None:
            if self.ix is None or len(prior.plans) <= 2 * len(self.ix.index) + 4096:
                self.plans = prior.plans
            with prior.index_lock:
                listing, prior.listing_index = prior.listing_index, None
            if listing is not None:
                self.listing_index = listing if self.data["entries"] is prior.data["entries"] else listing.advance(self.ix)
        if prior is not None and self.data["entries"] is prior.data["entries"]:
            if self.data.get("names") is prior.data.get("names") and "listing" in prior.__dict__:
                self.listing = prior.listing
            self.live_by_creator = prior.live_by_creator
            if "recorded_times" in prior.__dict__:
                self.recorded_times = prior.recorded_times
            if self.data.get("tree") is prior.data.get("tree"):
                self.lane_rows = prior.lane_rows
        if prior is not None and self.data.get("tree") is prior.data.get("tree") and "children" in prior.__dict__:
            self.children = prior.children
        return self

    @functools.cached_property
    def children(self):
        children = {}
        for child, parent in (self.data.get("tree") or {}).items():
            if parent:
                children.setdefault(parent, []).append(child)
        return children

    def lane_roots(self, me):
        if not me or me == self.data.get("chat"):
            return None
        with self.index_lock:
            ix = self.ix
            if ix is None or not ix.unique:
                return None
            creators = set()
            stack = [me]
            while stack:
                by = stack.pop()
                if by not in creators:
                    creators.add(by)
                    stack.extend(self.children.get(by, ()))
            return ix.lane_roots(self.data["entries"], creators)

    def live_lane(self, me: str, *, top: bool = False) -> Iterable:
        roots = self.lane_roots(me)
        if roots is not None:
            mine = _ledger_lane_test(self, me)
            rows = roots if top else cold.records(roots)
            return (raw for raw in rows if cold.exists(raw) and mine({"by": raw[2]} if type(raw) is tuple else raw))
        with _LOADED_LOCK:
            rows = self.live_by_creator
            if rows is None:
                rows = self.live_by_creator = cold.LiveByCreator(self.data["entries"])
        return rows.matching(_ledger_lane_test(self, me), top=top)

    def take_index(self) -> _Index:
        ix = self.take_built_index()
        if ix is None and isinstance(self.data["entries"], _JournalRows):
            ix = self.data["entries"].take_index()
        if ix is None:
            ix = _Index(self.data)
        ix.listing_changes = {} if ix.unique and self.listing_index is not None else None
        return ix

    def take_built_index(self) -> Optional[_Index]:
        with self.index_lock:
            ix, self.ix = self.ix, None
        return ix

    @functools.cached_property
    def recorded_times(self) -> list[float]:
        return sorted(t for t in cold.recorded_times(self.data["entries"]) if not math.isnan(t))

    @functools.cached_property
    def live_roots(self) -> tuple[frozenset, frozenset, list]:
        paths = [p for e in cold.stored(self.data["entries"]) if cold.exists(e) and _valid_path(p := cold.path_of(e))]
        return frozenset(paths), frozenset(p.rstrip("/") for p in paths), sorted(paths)

    @functools.cached_property
    def open_by(self) -> dict[str, dict]:
        """Top-level positions and trace references grouped by creator, in ledger order."""
        return cold.open_by(self.data["entries"], _may_ask)

    @functools.cached_property
    def listing(self):
        with self.index_lock:
            if self.listing_index is None:
                self.listing_index = _Listing(self.data["entries"])
            entries = tuple(self.listing_index.visible)
        return MappingProxyType({"names": _freeze(self.data["names"]), "entries": entries})


def _listing_row(row):
    if "covered" in row:
        row = {k: v for k, v in row.items() if k != "covered"}
    return _freeze(row)


class _Listing:
    """Private writer index. Readers retain only immutable tuples of frozen rows."""

    def __init__(self, entries):
        live = [e for e in cold.stored(entries) if isinstance(e, dict) and e.get("path") and e.get("exists", True)]
        paths = {e["path"] for e in live if isinstance(e["path"], str)}
        self.coverage = _Coverage.build(paths, None)
        self.visible = [_listing_row(e) for e in live
                        if not isinstance(e["path"], str) or e["path"] not in self.coverage.hidden]
        self.unique = len(paths) == len(live)

    def advance(self, ix):
        changes = ix.listing_changes if ix is not None else None
        if not self.unique or changes is None:
            return None
        ix.listing_changes = None
        coverage = self.coverage
        live = {p for p in changes if p in ix.pos and cold.exists(ix.index[p]) and p}
        added = live - coverage.paths
        removed = {p for p in changes if p in coverage.paths and p not in live}
        if len(added) + len(removed) > 4096:
            return None
        affected = coverage.reclassify(added, removed)
        if len(affected) > 4096:
            return None
        affected.update(changes)

        def previous(row):
            path = row["path"]
            return changes[path] if path in changes else ix.pos[path]

        def current(row):
            return ix.pos[row["path"]]

        insert = []
        for path in affected:
            visible = path in coverage.paths and path not in coverage.hidden
            key = changes.get(path, ix.pos.get(path))
            if key is not None:
                i = bisect.bisect_left(self.visible, key, key=previous)
                if i < len(self.visible) and self.visible[i]["path"] == path:
                    if visible and key == ix.pos[path]:
                        self.visible[i] = _listing_row(ix.index[path])
                        continue
                    del self.visible[i]
            if visible:
                insert.append(path)
        for path in insert:
            bisect.insort(self.visible, _listing_row(ix.index[path]), key=current)
        return self


_LOADED: dict[str, _Ledger] = {}
_LOADED_LOCK = threading.Lock()
_READ_LOCKS = weakref.WeakValueDictionary()


def load(key: str) -> dict:
    """The chat's record: ``{"chat", "entries": [...], "tree": {subagent id: parent id}, "names": {subagent id:
    task name}}``."""
    return _clone_json(_snapshot(key))


def count_since(key: str, since: float) -> int:
    """How many of the chat's rows were recorded at or after ``since``, read from the loaded ledger without
    copying it."""
    times = _ledger(key).recorded_times
    return 0 if since != since else len(times) - bisect.bisect_left(times, since)


def _clone_json(value):
    if isinstance(value, (list, packed.Entries, _JournalRows, cold.Rows)):
        return [_clone_json(v) for v in value]
    if isinstance(value, dict):
        result = value.copy()
        for k, v in value.items():
            if type(v) in (dict, list, packed.Entries, _JournalRows, cold.Rows):
                result[k] = _clone_json(v)
        return result
    return value


def load_names(key: str) -> dict:
    """The chat's task names and inner-folder cache, without its rows."""
    data = _snapshot(key)
    return {"chat": data.get("chat") or key, "names": _clone_json(data.get("names") or {}),
            "inner": _clone_json(data.get("inner") or {})}


_LISTINGS: dict[str, tuple] = {}


def listing_generation(key: str):
    path = _file(key)
    gate = _read_gate(path)
    if not gate.acquire(blocking=False):
        return None
    try:
        return listing_cache.generation(path, _journal(path))
    finally:
        gate.release()


def load_listing(key: str):
    """Immutable live rows and task names, without the covered deletion records."""
    with _LOADED_LOCK:
        loaded = key in _LOADED
    if loaded or not key:
        return _ledger(key).listing
    path = _file(key)
    with _read_gate(path):
        if key in _LOADED:
            return _ledger(key).listing
        stamp = listing_generation(key)
        if not listing_cache.eligible(stamp):
            return _ledger(key).listing
        previous = _LISTINGS.get(key)
        if previous and previous[0] == stamp:
            return previous[1]
        mounts = _pseudo_mounts(_mount_table())[0]
        saved = listing_cache.read(path, key, stamp, mounts)
        if saved is not None and stamp == listing_generation(key):
            listing = _freeze(saved)
            _LISTINGS[key] = stamp, listing
            return listing
        ledger = _ledger(key)
        listing = ledger.listing
        if ledger.stamp and stamp == listing_generation(key) and mounts == _pseudo_mounts(_mount_table())[0]:
            listing_cache.write(path, key, stamp, mounts, listing)
        return listing


def _snapshot(key: str) -> dict:
    """Borrow the published ledger for read-only calculations. Never mutate or return its rows."""
    return _ledger(key).data


def _ledger(key: str) -> _Ledger:
    empty = {"chat": key, "entries": [], "tree": {}, "names": {}}
    if not key:
        return _Ledger(None, empty)
    path = _file(key)
    gate = _read_gate(path)
    if not gate.acquire(blocking=False):
        with _LOADED_LOCK:
            hit = _LOADED.get(key)
        if hit is not None and hit.stamp is not None and hit.stamp[0][4] == store_dir():
            return hit
        gate.acquire()
    try:
        return _read_snapshot(key, path, empty)
    finally:
        gate.release()


def _read_gate(path: Path) -> threading.RLock:
    """The lock one thread holds while it folds or edits the record at ``path``; others use the loaded ledger."""
    with _LOADED_LOCK:
        return _READ_LOCKS.setdefault(path, threading.RLock())


def _log_stat(path: Path) -> tuple:
    try:
        st = _journal(path).stat()
    except OSError:
        return (None, 0)
    return (st.st_ino, st.st_size)


def _read_snapshot(key: str, path: Path, empty: dict, load_base: Optional[Callable] = None, *,
                   roots_only: bool = False) -> _Ledger:
    if load_base is None:
        load_base = _load_uncached
    try:
        st = path.stat()
    except FileNotFoundError:
        return _Ledger(None, empty)
    except OSError:
        st = None
    if st is None:
        return _Ledger(None, load_base(key, empty))
    base = (str(path), st.st_mtime_ns, st.st_size, st.st_ino, store_dir())
    log = _log_stat(path)
    with _LOADED_LOCK:
        hit = _LOADED.get(key)
    if hit is not None and hit.stamp == (base, log):
        return hit
    if (hit is not None and hit.stamp is not None and hit.stamp[0] == base and hit.stamp[1][0] in (log[0], None)
            and log[1] >= hit.offset):
        ledger = _replay(key, path, hit.data, hit, hit.offset, base, log)
    else:
        data = load_base(key, empty)
        if data is empty:
            return _Ledger(None, empty)
        ledger = _replay(key, path, data, None, 0, base, log)
    if not roots_only or (hit is not None and hit.stamp is not None and hit.stamp[0][4] == base[4]):
        with _LOADED_LOCK:
            _LOADED[key] = ledger
            _LISTINGS.pop(key, None)
    return ledger


def _replay(key: str, path: Path, data: dict, prior: Optional[_Ledger], offset: int, base: tuple,
            log: tuple) -> _Ledger:
    """The ledger with the journal lines past ``offset`` that belong to its base applied; a torn last line waits."""
    token = data.get("log")
    lines: list[dict] = []
    try:
        with open(_journal(path), "rb") as f:
            f.seek(offset)
            raw = f.read()
    except FileNotFoundError:
        if log[1]:
            raise
        raw = b""
    end = raw.rfind(b"\n") + 1
    for line in raw[:end].splitlines():
        try:
            op = decode_record(line)
        except ValueError:
            continue
        if isinstance(op, dict) and token and op.get("log") == token:
            lines.append(op)
    counts = prior.packed_counts if prior is not None else isinstance(data["entries"], packed.Entries)
    durable = prior is not None and prior.durable
    if not lines:
        ix = prior.take_built_index() if prior is not None else None
        return _Ledger((base, log), data, offset + end, ix, packed_counts=counts, durable=durable).inherit_lanes(prior)
    changes = [op for op in lines if op.get("put") or op.get("rows") or op.get("drop")]
    if (prior is None and changes and isinstance(data["entries"], packed.Entries)
            and all(type(op.get("count")) is int and op["count"] >= 0 for op in changes)):
        rows = _JournalRows(data, lines, changes[-1]["count"])
        data = {**data, "entries": rows}
        for op in lines:
            _apply_metadata(data, op)
        return _Ledger((base, log), data, offset + end, packed_counts=True)
    data = data.copy()
    if changes:
        data["entries"] = cold.copy_entries(data["entries"])
        ix = prior.take_index() if prior is not None else _Index(data)
    else:
        ix = prior.take_built_index() if prior is not None else None
    for op in lines:
        ix = _apply(data, ix, op)
    return _Ledger((base, log), data, offset + end, ix, packed_counts=counts, durable=durable).inherit_lanes(prior)


def _apply_metadata(data: dict, op: dict) -> None:
    for k, name in (("tree", "tree"), ("names", "names"), ("omitted", "trace_paths_omitted")):
        if isinstance(op.get(k), dict):
            data[name] = op[k]
    if isinstance(op.get("set"), dict):
        data.update({k: v for k, v in op["set"].items() if k not in ("entries", "chat", "log")})
    if isinstance(op.get("inner_update"), dict):
        data["inner"] = {**(data.get("inner") or {}), **op["inner_update"]}


def _apply(data: dict, ix: Optional[_Index], op: dict) -> Optional[_Index]:
    """Apply one journal line to ``data`` (its own entries list), as the full record of today would hold it."""
    _apply_metadata(data, op)
    rows = {e["path"]: e for e in op.get("rows") or () if isinstance(e, dict) and isinstance(e.get("path"), str)}
    drops = {(d[0], d[1]) for d in op.get("drop") or () if isinstance(d, list) and len(d) == 2}
    uncover = frozenset(p for p in op.get("uncover") or () if isinstance(p, str))
    if rows or drops:
        if ix is None or not ix.replace(data["entries"], rows, drops, uncover=uncover):
            entries = [rows.get(e.get("path"), e) for e in _all_entries(data) if (e.get("path"), e.get("time")) not in drops]
            covered_by = {k: v for k, v in _covered_by(data).items() if k not in uncover}
            data["entries"] = _compact_entries(entries, covered_by)
            ix = None
    put = [e for e in op.get("put") or () if isinstance(e, dict)]
    if not put:
        return ix
    home = data.get("home") or ""
    roots = _home_cache_roots(home) if isinstance(home, str) else frozenset()
    put = [e for e in put if not _cached_trace(e, roots)]
    if ix is not None:
        entries = data["entries"]
        for n, e in enumerate(put):
            if not ix.fold_in(entries, e):
                break
        else:
            return ix
        put = put[n:]
    index = {e.get("path"): e for e in _all_entries(data)}
    covered_by = _covered_by(data)
    for e in put:
        index[e.get("path")] = e
    data["entries"] = _compact_entries(list(index.values()), covered_by)
    return None


@functools.lru_cache(maxsize=16)
def _home_cache_roots(home: str) -> frozenset:
    return frozenset(cache_roots(home))


def _read_base(path: Path):
    raw = path.read_bytes()
    if not raw:
        raise packed.InvalidBase("empty Leftovers base")
    if raw.startswith(packed.MAGIC):
        return packed.read(raw, decode_record)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise packed.InvalidBase("invalid Leftovers base encoding") from exc
    del raw
    return decode_record(text)


def _proof_context(data: dict, table: str):
    home = data.get("home") or ""
    return [sorted(_pseudo_mounts(table)[0].union(_KERNEL_MOUNTS)),
            sorted(_home_cache_roots(home)) if isinstance(home, str) else []]


def _packing_proof(data, entries):
    if not packed.large(entries):
        return None
    proof = _proof_context(data, _mount_table())
    if isinstance(entries, packed.Entries) and entries.proof == proof:
        return proof
    mounts, caches = map(frozenset, proof)
    pseudo = tuple(p.rstrip("/") + "/" for p in mounts)
    roots = tuple(p.rstrip("/") + "/" for p in caches)
    for e in _all_entries({"entries": entries}):
        path = e.get("path")
        if (not isinstance(path, str) or path != posixpath.normpath(path) or "size" not in e
                or e.get("source") not in SOURCES or path in mounts or path.startswith(pseudo)
                or e.get("source") == "trace" and (path in caches or path.startswith(roots))
                or isinstance(e.get("decision"), dict) and e["decision"].get("reason") == "the agent finished without deciding"):
            return None
    return proof


def _load_uncached(key: str, empty: dict, *, mounts: Optional[Callable[[], str]] = None) -> dict:
    try:
        data = _read_base(_file(key))
    except FileNotFoundError:
        return empty
    except ValueError as exc:
        raise packed.InvalidBase("unreadable Leftovers base") from exc
    if not isinstance(data, dict) or not isinstance(data.get("entries"), (list, packed.Entries)):
        raise packed.InvalidBase("invalid Leftovers base")
    return _restore_base(key, data, mounts)


def _restore_base(key: str, data: dict, mounts: Optional[Callable[[], str]] = None) -> dict:
    data.setdefault("tree", {})
    data.setdefault("names", {})
    data["chat"] = key
    table = mounts() if mounts else _mount_table()
    if isinstance(data["entries"], packed.Entries):
        if data["entries"].proof == _proof_context(data, table):
            return data
    else:
        unpack_covered(data, _valid_path)
    entries, _ = _proven_entries(list(_all_entries(data)), key, table)
    home = data.get("home") or ""
    roots = _home_cache_roots(home) if isinstance(home, str) else frozenset()
    entries = [e for e in entries if not _cached_trace(e, roots)]
    for e in entries:
        if isinstance(e.get("decision"), dict) and e["decision"].get("reason") == "the agent finished without deciding":
            del e["decision"]
    data["entries"] = _compact_entries(entries, _covered_by(data))
    if len(entries) >= cold.MIN_ROWS:
        data["entries"] = cold.compress(data["entries"], _may_ask)
    return data


def _mount_table() -> str:
    try:
        return Path("/proc/self/mounts").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


@functools.lru_cache(maxsize=4)
def _pseudo_mounts(table: str) -> tuple[frozenset[str], tuple[str, ...]]:
    points = frozenset(point for point, fstype in _parse_mounts(table)
                       if fstype in _PSEUDO_TYPES or fstype in _RAM_TYPES
                       and any(_within(point, k) for k in (*_KERNEL_MOUNTS, "/run")))
    return points, tuple(point.rstrip("/") + "/" for point in points)


def _parse_mounts(table: str) -> list[tuple[str, str]]:
    out = []
    for line in table.splitlines():
        parts = line.split()
        if len(parts) >= 3:
            out.append((parts[1].replace("\\040", " "), parts[2]))
    return out


def is_pseudo_path(path: str, table: Optional[str] = None) -> bool:
    """The path is, or is inside, a kernel filesystem mount (procfs, sysfs, devtmpfs, cgroups, ...; a tmpfs only
    under /run, /dev, /sys, /proc): never a leftover and never deletable. Told from the mount table's file system
    types (this machine's by default); the kernel's own mount points count even when the table is unknown."""
    if not isinstance(path, str) or not posixpath.isabs(path):
        return False
    return _pseudo_path(path, _pseudo_mounts(_mount_table() if table is None else table))


@functools.lru_cache(maxsize=1 << 16)
def _pseudo_path(path: str, mounts: tuple[frozenset[str], tuple[str, ...]]) -> bool:
    path = posixpath.normpath(path)
    if any(_within(path, m) for m in _KERNEL_MOUNTS):
        return True
    points, prefixes = mounts
    return path in points or path.startswith(prefixes)


def _sudo_ok(path: Any, roots: Iterable[str]) -> bool:
    """``sudo rm -rf`` is offered only for a path strictly inside the user's home or the chat's folder, never
    for a mount point, a system path or anything outside those."""
    if not isinstance(path, str) or not posixpath.isabs(path) or is_pseudo_path(path):
        return False
    path = posixpath.normpath(path)
    return any(isinstance(r, str) and posixpath.isabs(r) and path != posixpath.normpath(r)
               and _within(path, posixpath.normpath(r)) and posixpath.normpath(r) not in _PROTECTED for r in roots)


def _ancestors(path: str) -> list[str]:
    out = []
    if path.startswith("/") and "//" not in path and (path == "/" or not path.endswith("/")):
        i = path.rfind("/")
        while i > 0:
            path = path[:i]
            out.append(path)
            i = path.rfind("/")
        if path != "/":
            out.append("/")
        return out
    while True:
        parent = posixpath.dirname(path)
        if parent == path:
            return out
        out.append(parent)
        path = parent


def _legacy_source(e: dict) -> str:
    """The evidence behind an entry written before entries named their source, or "" when it has none. A file
    tool's entry is proven by the tool. A terminal entry is proven only when its command's own words name the
    path (or, for ``mkdir -p`` and ``git worktree add``, a path inside it); every other one came from a
    device's report of what appeared while the command ran, which is no evidence."""
    path, tool, command = e.get("path"), e.get("tool"), e.get("command")
    if tool in _FILE_TOOLS:
        return "file_tool"
    if tool != "terminal" or not isinstance(path, str) or not isinstance(command, str) or not command:
        return ""
    if e.get("exact", True) is False:
        return ""
    if path.startswith(VOLUME_PREFIX):
        return "command" if path[len(VOLUME_PREFIX):] in command_candidates(command, None)["volumes"] else ""
    if not _valid_path(path):
        return ""
    if command_candidates(command, None)["mktemp"]:
        return "command"
    ancestors = _ancestors(path)
    for cwd in [None, *ancestors]:
        cands = command_candidates(command, cwd)
        parents = set(cands["parents"])
        for kind, q in cands["paths"]:
            fulls = [q] if kind == "abs" else [posixpath.join(h, q) for h in ancestors]
            for full in fulls:
                if full == path or ((kind, q) in parents and _within(full, path)):
                    return "command"
    return ""


_PROOFS: collections.OrderedDict[str, tuple[frozenset, dict[str, bool]]] = collections.OrderedDict()
_PROOF_CHATS = 16


def _proven_entries(entries: list, key: str = "", table: Optional[str] = None) -> tuple[list[dict], int]:
    """The entries with evidence (each with its ``source``), and how many were dropped. With the chat's
    ``key``, the kernel-mount answers of its last load under the same mount table are reused."""
    out, dropped = [], 0
    if table is None:
        table = _mount_table()
    points = _pseudo_mounts(table)[0]
    known: dict[str, bool] = {}
    if key:
        with _LOADED_LOCK:
            hit = _PROOFS.get(key)
        if hit is not None and hit[0] == points:
            known = hit[1]
    seen: dict[str, bool] = {}
    for e in entries:
        if not isinstance(e, dict):
            dropped += 1
            continue
        path = e.get("path")
        if type(path) is str:
            pseudo = known.get(path)
            if pseudo is None:
                pseudo = is_pseudo_path(path, table)
            seen[path] = pseudo
        else:
            pseudo = is_pseudo_path(path, table)
        if pseudo:  # a kernel mount a sandbox's own root made: never a leftover
            dropped += 1
            continue
        if e.get("source") not in SOURCES:
            source = _legacy_source(e)
            if not source:
                dropped += 1
                continue
            e["source"] = source
        out.append(e)
    if key:
        with _LOADED_LOCK:
            _PROOFS[key] = (points, seen)
            _PROOFS.move_to_end(key)
            while len(_PROOFS) > _PROOF_CHATS:
                _PROOFS.popitem(last=False)
    return out, dropped


def purge_unproven() -> dict:
    """Drop, from every chat's record, the entries without evidence that the chat's agents made them (the
    device watcher's reports), and stamp the source on the rest. Records only: no file is touched."""
    counts = {"chats": 0, "changed": 0, "kept": 0, "dropped": 0}
    with _LOCK:
        for f in sorted(store_dir().glob("*.json")) if store_dir().is_dir() else ():
            if _file(f.stem) == f and _log_stat(f)[1]:
                compact(f.stem)
            try:
                raw = _read_base(f)
            except Exception:
                logger.warning("created paths: unreadable record %s", f.name)
                continue
            if not isinstance(raw, dict) or not isinstance(raw.get("entries"), (list, packed.Entries)):
                continue
            counts["chats"] += 1
            if not isinstance(raw["entries"], packed.Entries):
                unpack_covered(raw, _valid_path)
            original = list(_all_entries(raw))
            before = json.dumps(original, sort_keys=True)
            entries, dropped = _proven_entries(original)
            counts["kept"] += len(entries)
            counts["dropped"] += dropped
            if json.dumps(entries, sort_keys=True) != before:
                counts["changed"] += 1
                raw["entries"] = _compact_entries(entries, _covered_by(raw))
                _save(f.stem, raw)
    return counts


def _all_entries(data: dict):
    for entry in data["entries"]:
        yield entry
        if isinstance(entry, dict):
            yield from entry.get("covered", ())


def _covered_by(data: dict) -> dict[str, str]:
    return {child["path"]: parent["path"] for parent in data["entries"] if isinstance(parent, dict)
            for child in parent.get("covered", ())}


def _same_scope(parent: dict, child: dict) -> bool:
    return (parent.get("dir") is True and parent.get("exact", True) and child.get("exact", True)
            and all(parent.get(k) == child.get(k) for k in ("by", "decision", "user", "deleted_by", "uid"))
            and bool(parent.get("sudo")) == bool(child.get("sudo")))


def _compact_entries(entries: list[dict], covered_by: dict[str, str]) -> list[dict]:
    """Fold redundant live rows into proven same-scope directories, retaining their delete provenance."""
    entries = [{k: v for k, v in e.items() if k != "covered"} if "covered" in e else e for e in entries]
    live = {p: e for e in entries if e.get("exists", True) and _valid_path(p := e.get("path"))
            and p == posixpath.normpath(p)}
    folded: dict[str, str] = {}
    grouped: dict[str, list[dict]] = {}
    sizes: dict[str, int] = {}
    for path in sorted(live, key=len):
        child = live[path]
        for parent_path in _ancestors(path):
            parent = live.get(parent_path)
            if parent is None:
                continue
            if _same_scope(parent, child):
                root_path = folded.get(parent_path, parent_path)
                root = live[root_path]
                folded[path] = root_path
                grouped.setdefault(root_path, []).append(child)
                if covered_by.get(path) != root_path:
                    sizes[root_path] = max(sizes.get(root_path, 0), int(root.get("size") or 0),
                                           int(child.get("size") or 0))
            break
    out = []
    for e in entries:
        path = e.get("path")
        if isinstance(path, str) and e is live.get(path):
            if path in folded:
                continue
            if path in grouped:
                e = {**e, "covered": grouped[path]}
                if path in sizes:
                    e["size"] = sizes[path]
        out.append(e)
    return out


def _save(key: str, data: dict) -> None:
    _save_compact(key, data, _compact_entries(list(_all_entries(data)), _covered_by(data)))


def _save_compact(key: str, data: dict, entries: list[dict]) -> None:
    with _locked(_file(key)) as fd:
        _write_base(key, data, entries, fd)


def _write_base(key: str, data: dict, entries: list[dict], fd: int, *, legacy=False) -> str:
    path = _file(key)
    proof = None if legacy else _packing_proof(data, entries)
    token = ("lft1-" if proof is not None else "") + secrets.token_hex(8)
    replace_base(path, data, entries, token, fd, proof=proof)
    _note_change(path)
    return token


def _publish_base(key: str, data: dict, token: str, fd: int, ix: Optional[_Index]) -> _Ledger:
    """Keep the folded ledger loaded under the new base's stamp, so the next read does not parse it again."""
    path = _file(key)
    st, log = path.stat(), os.fstat(fd)
    base = (str(path), st.st_mtime_ns, st.st_size, st.st_ino, store_dir())
    ledger = _Ledger((base, (log.st_ino, log.st_size)), {**data, "log": token}, log.st_size, ix,
                     packed_counts=bool(token and token.startswith("lft1-")), durable=True)
    with _LOADED_LOCK:
        _LOADED[key] = ledger.inherit_lanes(_LOADED.get(key))
    return ledger


_JOURNAL_MIN_BYTES = 64 * 1024


class _Edit:
    """Copy-on-write changes to the published ledger: rows replaced by path, rows dropped, top-level keys set."""

    def __init__(self, ledger: _Ledger):
        self.ledger = ledger
        self.data = ledger.data
        self.rows: dict[str, dict] = {}
        self.drops: set[tuple] = set()
        self.set: dict[str, Any] = {}
        self.published: Optional[_Ledger] = None

    def row(self, e: dict) -> dict:
        p = e.get("path")
        if p in self.rows:
            return self.rows[p]
        self.rows[p] = copy = {k: (dict(v) if type(v) is dict else v) for k, v in e.items() if k != "covered"}
        return copy

    def get(self, name: str, default=None):
        return self.set[name] if name in self.set else self.data.get(name, default)

    def __bool__(self) -> bool:
        return bool(self.rows or self.drops or self.set)


def _commit(key: str, edit: _Edit, fd: int) -> None:
    """Append the edit to the journal and publish it, or fold the ledger when the journal is due."""
    if not edit:
        return
    ledger = edit.ledger
    stamp = ledger.stamp
    op: dict[str, Any] = {"log": ledger.data.get("log")}
    if edit.rows:
        op["rows"] = list(edit.rows.values())
    if edit.drops:
        op["drop"] = [list(d) for d in edit.drops]
    if edit.set:
        op["set"] = edit.set
        if "inner" in edit.set and str(op["log"]).startswith("lft1-"):
            old = ledger.data.get("inner") or {}
            inner = edit.set["inner"]
            if isinstance(inner, dict) and old.keys() <= inner.keys():
                op["set"] = {k: v for k, v in edit.set.items() if k != "inner"}
                op["inner_update"] = {k: v for k, v in inner.items() if k not in old or old[k] is not v}
    data = ledger.data.copy()
    if edit.rows or edit.drops:
        data["entries"] = cold.copy_entries(data["entries"])
        ix: Optional[_Index] = ledger.take_index()
    else:
        ix = ledger.take_built_index()
    published = _apply(data, ix, op)
    if stamp is None or not op["log"]:
        edit.published = _publish_base(key, data, _write_base(key, data, data["entries"], fd), fd, published)
        return
    edit.published = _append_op(key, fd, ledger, data, published, op)


def _append_op(key, fd, ledger, data, published, op):
    """A cold writer must fence a previous writer's visible but possibly unsynced rename."""
    path = _file(key)
    base, log = ledger.stamp
    if not ledger.durable:
        sync_parent(path)
    if ledger.packed_counts and (op.get("put") or op.get("rows") or op.get("drop")):
        op["count"] = len(data["entries"])
    line = (json.dumps(op, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    os.write(fd, line if log[1] == ledger.offset else b"\n" + line)
    _note_change(path)
    st = os.fstat(fd)
    result = _Ledger((base, (st.st_ino, st.st_size)), data, st.st_size, published,
                     packed_counts=ledger.packed_counts, durable=True)
    result.inherit_lanes(ledger)
    with _LOADED_LOCK:
        _LOADED[key] = result
    _fold_if_due(key, base[2], st.st_size)
    return result


FOLD_INTERVAL_S = 30.0
_FOLDS: dict[str, float] = {}


def _journal_due(base_size: int, log_size: int) -> bool:
    """Charge each automatic base rewrite to at least as many appended journal bytes."""
    return log_size >= max(_JOURNAL_MIN_BYTES, base_size)


def _fold_if_due(key: str, base_size: int, log_size: int) -> None:
    """Fold a long journal into the record file on a worker thread, at most once per ``FOLD_INTERVAL_S`` a chat."""
    if not _journal_due(base_size, log_size):
        if base_size < packed.LEGACY_BYTES or not packed.should_convert(_file(key), legacy=False):
            return
    now = time.monotonic()
    with _LOADED_LOCK:
        last = _FOLDS.get(key)
        if last is not None and now - last < FOLD_INTERVAL_S:
            return
        _FOLDS[key] = now
    threading.Thread(target=_fold, args=(key, store_dir()), name="created-paths-fold", daemon=True).start()

@phase_function("turn.post.created_paths")
def _fold(key: str, store: Path) -> None:
    try:
        if store_dir() == store:
            compact(key, only_if_due=True)
    except Exception:
        logger.warning("created paths: could not fold the journal of %s", key, exc_info=True)

@contextlib.contextmanager
def _editing(key: str):
    with _LOCK, _locked(_file(key)) as fd:
        edit = _Edit(_ledger(key))
        yield edit
        _commit(key, edit, fd)


def _row_index(ledger: _Ledger) -> dict:
    ix = ledger.ix
    return ix.index if ix is not None else {e.get("path"): e for e in _all_entries(ledger.data)}


def compact_all(*, legacy: bool = False) -> int:
    """Fold journals on clean shutdown. With writers stopped, use legacy=True before a downgrade."""
    done = 0
    if legacy:
        try:
            keys = [p.stem for p in store_dir().iterdir() if p.suffix == ".json"]
        except FileNotFoundError:
            return 0
    else:
        keys = chats()
    for key in keys:
        try:
            path = _file(key)
            if _log_stat(path)[1] or packed.should_convert(path, legacy):
                compact(key, legacy=legacy)
                done += 1
            if legacy:
                try:
                    if _journal(path).stat().st_size:
                        raise packed.InvalidBase("unfolded Leftovers journal")
                except FileNotFoundError:
                    pass
                data = _read_base(path)
                if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
                    raise packed.InvalidBase("incomplete Leftovers downgrade")
                sync_parent(path)
        except Exception:
            if legacy:
                raise
            logger.warning("created paths: could not fold the journal of %s", key, exc_info=True)
    return done


def compact(key: str, *, only_if_due: bool = False, legacy: bool = False) -> None:
    """Fold the chat's journal into its record file."""
    if not key:
        return
    path = _file(key)
    with _LOCK, _locked(path) as fd:
        if only_if_due:
            try:
                base_size = path.stat().st_size
            except FileNotFoundError:
                return
            if not _journal_due(base_size, os.fstat(fd).st_size) and not packed.should_convert(path, legacy=False):
                return
        ledger = _ledger(key)
        entries = ledger.data["entries"]
        if ledger.stamp is None:
            return
        if not ledger.stamp[1][1] and ledger.data.get("log") and not legacy:
            if not packed.large(entries) or not packed.should_convert(path, legacy=False):
                return
        ix = ledger.take_built_index()
        if legacy:
            token = _write_base(key, ledger.data, entries, fd, legacy=True)
        else:
            token = _write_base(key, ledger.data, entries, fd)
        published = _publish_base(key, ledger.data, token, fd, ix)
        if not only_if_due and not legacy and not published.packed_counts:
            _save_fold_listing(key, path, published)


def _save_fold_listing(key, path, ledger):
    """Only reuse a fold whose live roots survive legacy restore without regrouping."""
    stamp = listing_generation(key)
    if not listing_cache.eligible(stamp) or not stamp[2] or stamp[2][1]:
        return
    table = _mount_table()
    live = []
    for row in cold.stored(ledger.data["entries"]):
        if not isinstance(row, dict):
            continue
        if row.get("covered") and not (row.get("exists", True) and row.get("exact") is True):
            return
        if row.get("exists", True):
            p = row.get("path")
            if not _valid_path(p) or p != posixpath.normpath(p) or len(live) >= 100_000:
                return
            live.append({k: v for k, v in row.items() if k != "covered"})
    data = {**ledger.data, "entries": [row.copy() for row in live]}
    restored = _restore_base("", data, lambda: table)
    if restored["entries"] == live:
        listing = {"names": ledger.data["names"], "entries": _uncovered(live)[0]}
        listing_cache.write(path, key, stamp, _pseudo_mounts(table)[0], listing)


def _valid_path(path: Any) -> bool:
    if not isinstance(path, str) or not path.startswith("/") or "\n" in path or "\t" in path or "\x00" in path:
        return False
    if "/." in path or "//" in path or path.endswith("/"):
        return posixpath.normpath(path) not in _PROTECTED
    return path not in _PROTECTED


_FILE_TOOLS = ("write_file", "patch")
SOURCES = ("file_tool", "command", "trace")


def record(agent: Any, items: Iterable[dict], tool: str, command: str = "", source: str = "", *,
           trace_paths_omitted: int = 0) -> list[dict]:
    """Add the paths in ``items`` (``{"path", "dir", "size", "exact"}``, and ``uid`` and ``sudo`` for a trace) as
    created by ``agent``. A path the chat already holds keeps its first creator; one recorded as gone is recorded
    again. Returns the new entries. Only the file tools and ``record_command`` call it, each with its own
    evidence; ``source`` is ``trace`` for a traced path. A trace cap adds only a lane count, not a path."""
    key = chat_key(agent)
    if not key:
        return []
    by = creator_id(agent)
    now = time.time()
    added: list[dict] = []
    with _LOCK, _locked(_file(key)) as fd:
        ledger = _ledger(key)
        data = ledger.data.copy()
        ix = ledger.take_index()
        fresh: dict[str, dict] = {}
        uncovered: set[str] = set()
        changed = False
        table = _mount_table()
        for item in items:
            path = item.get("path") if isinstance(item, dict) else None
            if not _valid_path(path):
                continue
            path = posixpath.normpath(path)
            if is_pseudo_path(path, table):
                continue
            gone = isinstance(item, dict) and item.get("gone") is True
            if gone and (path in fresh or path in ix.index):  # made and removed again: a record of it stands
                continue
            size = item.get("size")
            entry = {
                "path": path, "by": by, "tool": tool, "command": (command or "")[:300], "time": now,
                "size": size if isinstance(size, int) and not isinstance(size, bool) and size >= 0 else 0,
                "dir": item.get("dir") is True, "exists": True, "checked": now,
                "exact": item.get("exact", True) is not False,
                "source": source or ("file_tool" if tool in _FILE_TOOLS else "command"),
            }
            if entry["source"] == "trace":
                entry["uid"], entry["sudo"] = _trace_uid(item.get("uid")), item.get("sudo") is True
            if gone:
                entry.update(exists=False, size=0, dir=False, vanished=True, sudo=False)
                fresh[path] = entry
                added.append(entry)
                continue
            old = fresh[path] if path in fresh else ix.index.get(path)
            if old is not None and old.get("exists", True):
                updates = {"exact": entry["exact"] or old.get("exact", True),
                           "size": max(int(old.get("size") or 0), entry["size"])}
                if entry["source"] == "trace":
                    updates.update(source="trace", uid=entry["uid"], sudo=entry["sudo"] or old.get("sudo") is True)
                if any(old.get(k) != v for k, v in updates.items()):
                    fresh[path] = {**old, **updates}
                    changed = True
                owner = None if path in uncovered else ix.covered_by.get(path)
                root = fresh[owner] if owner in fresh else ix.index.get(owner)
                if root is not None and entry["size"] > int(root.get("size") or 0):
                    uncovered.add(path)
                    changed = True
                continue
            fresh[path] = entry
            added.append(entry)
        if not added and not changed and not trace_paths_omitted:
            ledger.ix = ix
            return []
        op: dict[str, Any] = {"log": data.get("log")}
        if by != key and (added or trace_paths_omitted):
            parent = _parent_id(agent) or key
            if data["tree"].get(by) != parent:
                data["tree"] = op["tree"] = {**data["tree"], by: parent}
            name = task_name(agent)
            if name and data["names"].get(by) != name:
                data["names"] = op["names"] = {**data["names"], by: name}
        if trace_paths_omitted:
            omitted = data.get("trace_paths_omitted", {})
            data["trace_paths_omitted"] = op["omitted"] = {**omitted, by: omitted.get(by, 0) + trace_paths_omitted}
        stamp = ledger.stamp
        rescoped = uncovered and any(fresh[p].get(k) != ix.index[p].get(k) for p in fresh if p in ix.index
                                     for k in ("exact", "uid", "sudo"))
        if stamp is None or not op["log"]:
            index = {e.get("path"): e for e in _all_entries(data)}
            index.update(fresh)
            covered_by = {k: v for k, v in ix.covered_by.items() if k not in uncovered}
            _write_base(key, data, _compact_entries(list(index.values()), covered_by), fd)
            if source == "trace" and added and command:
                empty = {"chat": key, "entries": [], "tree": {}, "names": {}}
                ledger = _read_snapshot(key, _file(key), empty, functools.partial(_load_uncached, mounts=lambda: table))
        else:
            rows = {p: e for p, e in fresh.items() if ix.index.get(p, {}).get("exists", False)}
            if rescoped:
                op["uncover"] = sorted(uncovered)
                for p in uncovered:
                    rows.setdefault(p, ix.index[p])
            for p in () if rescoped else uncovered:
                owner = ix.covered_by[p]
                root = rows.get(owner) or ix.index[owner]
                child = fresh.get(p) or ix.index[p]
                rows[owner] = {**root, "size": max(int(root.get("size") or 0), int(child.get("size") or 0))}
            if rows:
                op["rows"] = [{k: v for k, v in e.items() if k != "covered"} for e in rows.values()]
            put = [e for p, e in fresh.items() if p not in rows]
            if put:
                op["put"] = put
            data["entries"] = cold.copy_entries(data["entries"])
            published = _apply(data, ix, op)
            ledger = _append_op(key, fd, ledger, data, published, op)
        if source == "trace" and added and command:
            ledger.plans.remember(added[0]["command"])
    return [fresh[e["path"]] for e in added]


def _trace_uid(uid: Any) -> int:
    return uid if isinstance(uid, int) and not isinstance(uid, bool) and uid >= 0 else -1


def _within(path: str, parent: str) -> bool:
    return path == parent or path.startswith(parent.rstrip("/") + "/")


def lineage(data: dict, by: str) -> list[str]:
    """``by`` and its ancestors up to the chat."""
    chain, seen = [], set()
    tree = data.get("tree") or {}
    while by and by not in seen:
        chain.append(by)
        seen.add(by)
        by = tree.get(by, "")
    return chain


def own_paths(agent: Any) -> dict[str, bool]:
    """Path -> is a folder, for every path an agent of this chat created exactly (not a device report shared
    with another command): the chat's own paths for the approval review. A path that is gone stays on the list:
    the chat made it, and a later delete of the same name, made again by it or since, is still its own."""
    data = _snapshot(chat_key(agent))
    return {p: bool(folder) for p, _, _, source, exact, folder in map(cold.ownership, cold.records(data["entries"]))
            if _valid_path(p) and exact and source in SOURCES}


def remember_home(key: str, home: str) -> None:
    """Keep the backend's home folder with the chat's record: the approval review expands ``~`` with it. Every
    probe refreshes it, so a chat moved to another device follows."""
    if not key or not isinstance(home, str) or not posixpath.isabs(home):
        return
    if _snapshot(key).get("home") == home:
        return
    with _editing(key) as edit:
        if edit.data.get("home") != home:
            edit.set["home"] = home


def device_home(agent: Any) -> str:
    """The home folder of the backend the chat's agents run commands on, as the chat's last command probe or
    leftovers call recorded it; \"\" when none did. The review never runs a command to find it."""
    key = chat_key(agent)
    home = _snapshot(key).get("home") if key else None
    return home if isinstance(home, str) and posixpath.isabs(home) else ""


def own_traced(agent: Any) -> set[str]:
    """The chat's own paths that a device's trace proved its agents created (and may be root-owned)."""
    data = _snapshot(chat_key(agent))
    return {p for p, exists, _, source, _, _ in map(cold.ownership, cold.records(data["entries"]))
            if source == "trace" and exists and _valid_path(p)}


def _running_subagents() -> set[str]:
    try:
        from tools.delegate_tool_registry import _active_subagents, _active_subagents_lock
        with _active_subagents_lock:
            return {str(r.get("subagent_id")) for r in _active_subagents.values() if r.get("subagent_id")}
    except Exception:
        return set()


def _live_below(agent: Any, data: dict, finished: set) -> set[str]:
    """Subagents of the chat that really run: those in the live registry, plus the ones a restart handed off (not
    finished, to be resumed) while the chat still has a live background delegation to resume them. A tree entry
    that is neither running nor handed off is a child that ended with no final result (stopped, crashed, or ended
    by a restart): it is not running, whatever its siblings do, so one live delegation never makes every
    unfinished child of the tree count as live."""
    live = set(_running_subagents())
    carried = (set(data.get("handed_off") or []) & set(data.get("tree") or {})) - finished - live
    if carried:
        try:
            from tools.async_delegation import has_live_for_session
            from tools.delegate_tool_dispatch import _resolve_async_session_key
            session_key, _ = _resolve_async_session_key(agent, "")
            if has_live_for_session(session_key=session_key,
                                    parent_session_id=str(getattr(agent, "session_id", "") or "")):
                live |= carried
        except Exception:
            live |= carried
    return live


def pending_work(agent: Any) -> list[str]:
    """What ``agent`` still waits on: its own or its live subagents' running background processes, completions
    of theirs not yet delivered, and live subagents below it. Empty when its turn end is its real finish."""
    out: list[str] = []
    try:
        from tools.approval_own_jobs import _descendant_owners, owner_ids
        owners = owner_ids(agent)
        kids_owners, kids = _descendant_owners(agent)
        owners |= kids_owners
        out += [f"subagent {k}" for k in sorted(kids)]
    except Exception:
        logger.debug("created paths: no subagent registry", exc_info=True)
        return out
    try:
        # A top-level chat's background delegations live in the async registry (queued, running, finalizing, or
        # carried over a restart before the next gateway has registered the child again).
        if not getattr(agent, "_subagent_id", None):
            from tools.async_delegation import has_live_for_session
            from tools.delegate_tool_dispatch import _resolve_async_session_key
            session_key, _ = _resolve_async_session_key(agent, "")
            if has_live_for_session(session_key=session_key,
                                    parent_session_id=str(getattr(agent, "session_id", "") or "")):
                out.append("a background delegation")
    except Exception:
        logger.debug("created paths: no async delegation registry", exc_info=True)
    try:
        from tools.delegate_tool_wait import waits_of
        out += [f"waiting for {w.get('command')}" if w.get("kind") == "agent" else f"watched process {w.get('session_id')}"
                for w in waits_of(agent)]
    except Exception:
        pass
    try:
        from tools.delegate_tool_subunits import units_of
        out += ["a subagent result not yet delivered" for u in units_of(agent)
                if not u.done.is_set() or (not u.delivered and not u.handed_off)]
    except Exception:
        pass
    try:
        from tools.process_registry import process_registry as reg
        with reg._lock:
            running = list(reg._running.values())
        out += [f"process {s.id}" for s in running
                if str(getattr(s, "owner_task_id", "") or "") in owners and not getattr(s, "exited", False)]
        queued = list(getattr(reg.completion_queue, "queue", ()) or ())
        out += [f"undelivered event of {e.get('session_id')}" for e in queued
                if isinstance(e, dict) and str(e.get("owner_task_id") or "") in owners]
    except Exception:
        logger.debug("created paths: no process registry", exc_info=True)
    return out


_TEMPORARY = re.compile(r"\b(until|till|after|once|for now|temporar\w*|in the meantime|meanwhile|will be "
                        r"(?:removed|deleted|cleaned)|remove (?:it )?later|delete (?:it )?later|clean(?:ed)? up later|"
                        r"still (?:running|in use|needed)|in progress)\b", re.IGNORECASE)


def temporary_reason(reason: Any) -> bool:
    """A keep that only defers the cleanup ("until the rollout finishes"): not a decision at a real finish."""
    return isinstance(reason, str) and bool(_TEMPORARY.search(reason))


_WORK_PRODUCT = re.compile(r"\b(work product|deliverable|the (?:requested|asked[- ]for) (?:output|result|file)s?)\b",
                           re.IGNORECASE)


def _work_product(reason: Any) -> bool:
    """A keep whose reason names the item as the work product: for good, whatever else the reason says."""
    return isinstance(reason, str) and bool(_WORK_PRODUCT.search(reason))


def _may_ask(e: Any) -> bool:
    if not isinstance(e, dict) or not e.get("exists", True):
        return False
    d = e.get("decision")
    return not settled(e) or (isinstance(d, dict) and e.get("user") != "keep" and not d.get("handed_over"))


def settled(e: dict) -> bool:
    """The agent decided on the entry: deleted it, kept it for good with a reason, or handed it to the user."""
    d = e.get("decision")
    if not isinstance(d, dict):
        return False
    if d.get("handed_over"):
        return True  # a hand-over is final, whatever its reason says
    reason = d.get("reason")
    return not (d.get("action") == "keep" and isinstance(reason, str) and _deferred(reason))


@functools.lru_cache(maxsize=4096)
def _deferred(reason: str) -> bool:
    """A keep *reason* that only defers the cleanup and does not name the work product."""
    return temporary_reason(reason) and not _work_product(reason)


@dataclass(frozen=True)
class _Coverage:
    paths: set[str]
    prefixes: dict[str, int]
    ordered: list[str]
    hidden: set[str]

    @staticmethod
    def covered(path: str, prefixes: dict[str, int]) -> bool:
        own = path.rstrip("/")
        slash = path.find("/")
        while slash != -1:
            prefix = path[:slash]
            if prefixes.get(prefix, 0) > (prefix == own):
                return True
            slash = path.find("/", slash + 1)
        return False

    @classmethod
    def build(cls, paths: set[str], previous: Optional[_Coverage]) -> _Coverage:
        if previous is not None:
            added = paths - previous.paths
            removed = previous.paths - paths
            if not (added or removed):
                return previous
            if len(added) + len(removed) < len(paths):
                return previous.update(paths, added, removed)
        prefixes = cls.count_prefixes(paths)
        return cls(paths, prefixes, sorted(paths), {p for p in paths if cls.covered(p, prefixes)})

    @staticmethod
    def count_prefixes(paths: set[str]) -> dict[str, int]:
        prefixes: dict[str, int] = {}
        for path in paths:
            prefix = path.rstrip("/")
            prefixes[prefix] = prefixes.get(prefix, 0) + 1
        return prefixes

    def _affected(self, prefixes, added, removed):
        affected = added.copy()
        changed = {p.rstrip("/") for p in removed | added}
        for path in removed:
            prefix = path.rstrip("/")
            if prefixes[prefix] == 1:
                del prefixes[prefix]
            else:
                prefixes[prefix] -= 1
        for path in added:
            prefix = path.rstrip("/")
            prefixes[prefix] = prefixes.get(prefix, 0) + 1
        for root in changed:
            prefix = root + "/"
            lo = bisect.bisect_left(self.ordered, prefix)
            hi = bisect.bisect_left(self.ordered, root + "0", lo)
            affected.update(self.ordered[lo:hi])
        affected.difference_update(removed)
        return affected

    def reclassify(self, added, removed):
        affected = self._affected(self.prefixes, added, removed)
        self.paths.difference_update(removed)
        self.paths.update(added)
        self.hidden.difference_update(affected, removed)
        self.hidden.update(p for p in affected if self.covered(p, self.prefixes))
        for path in removed:
            del self.ordered[bisect.bisect_left(self.ordered, path)]
        for path in added:
            bisect.insort(self.ordered, path)
        return affected

    def update(self, paths: set[str], added: set[str], removed: set[str]) -> _Coverage:
        prefixes = self.prefixes.copy()
        affected = self._affected(prefixes, added, removed)
        hidden = self.hidden - (affected | removed)
        hidden.update(p for p in affected if self.covered(p, prefixes))
        ordered = [p for p in self.ordered if p not in removed] if removed else self.ordered.copy()
        ordered.extend(added)
        ordered.sort()
        return _Coverage(paths, prefixes, ordered, hidden)


def _uncovered(entries: list[dict], previous: Optional[_Coverage] = None) -> tuple[list[dict], _Coverage]:
    live = [e for e in cold.stored(entries) if isinstance(e, dict) and e.get("exists", True)]
    paths = {p for e in live if isinstance(p := e.get("path"), str)}
    coverage = _Coverage.build(paths, previous)
    return [e for e in live if not isinstance(p := e.get("path"), str) or p not in coverage.hidden], coverage


def uncovered_entries(entries: list[dict]) -> list[dict]:
    """Existing entries not nested in another existing path, in input order."""
    live = [e for e in entries if isinstance(e, dict) and e.get("exists", True)]
    paths = tuple(p if isinstance(p := e.get("path"), str) else None for e in live)
    return [live[i] for i in _uncovered_positions(paths)]


@functools.lru_cache(maxsize=64)
def _uncovered_positions(paths: tuple[Optional[str], ...]) -> tuple[int, ...]:
    prefixes = _Coverage.count_prefixes({p for p in paths if p is not None})
    return tuple(i for i, p in enumerate(paths) if p is None or not _Coverage.covered(p, prefixes))


def _covered(e: dict, data: dict) -> bool:
    """Inside another existing entry of the chat: that one stands for it."""
    p = e.get("path")
    return isinstance(p, str) and any(o is not e and o.get("exists", True) and isinstance(o.get("path"), str)
                                      and o["path"] != p and _within(p, o["path"]) for o in data["entries"])


def mark_finished(agent: Any) -> None:
    """A subagent gave its final result: what it created now waits on its parent's gate."""
    by = creator_id(agent)
    key = chat_key(agent)
    if not key or by == key:
        return
    with _editing(key) as edit:
        data = edit.data
        if by in (data.get("handed_off") or []):
            edit.set["handed_off"] = [h for h in data["handed_off"] if h != by]
        if by in data["tree"] and by not in (data.get("finished") or []):
            edit.set["finished"] = [*(data.get("finished") or []), by]


def mark_handed_off(agent: Any) -> None:
    """A subagent was stopped at a step boundary for a restart: it is not finished, and the next gateway resumes it.
    Until then it is the only kind of unfinished child that counts as live without being in the registry."""
    by = creator_id(agent)
    key = chat_key(agent)
    if not key or by == key:
        return
    with _editing(key) as edit:
        data = edit.data
        if by in data["tree"] and by not in (data.get("handed_off") or []):
            edit.set["handed_off"] = [*(data.get("handed_off") or []), by]


def mark_running(agent: Any) -> None:
    """A subagent runs (again): a finish or hand-off recorded for it earlier is withdrawn, so a child resumed after
    a restart or a resume of its context is not taken for a finished one while it works."""
    by = creator_id(agent)
    key = chat_key(agent)
    if not key or by == key:
        return
    with _LOCK, _locked(_file(key)):
        flags = _lane_flags(key, resuming=by)
    if flags is not None and by not in (flags[0] or []) and by not in (flags[1] or []):
        return
    with _editing(key) as edit:
        data = edit.data
        if by in (data.get("finished") or []) or by in (data.get("handed_off") or []):
            edit.set["finished"] = [f for f in (data.get("finished") or []) if f != by]
            edit.set["handed_off"] = [f for f in (data.get("handed_off") or []) if f != by]


_FLAGS: dict[str, tuple] = {}


def _lane_flags(key: str, *, resuming: Optional[str] = None) -> Optional[tuple]:
    """Read the lane flags under the record lock. Fold the decoded base only if a resume needs to edit it."""
    path = _file(key)
    try:
        st = path.stat()
    except FileNotFoundError:
        return (None, None)
    except OSError:
        return None
    stamp = ((str(path), st.st_mtime_ns, st.st_size, st.st_ino, store_dir()), _log_stat(path))
    with _LOADED_LOCK:
        hit, memo = _LOADED.get(key), _FLAGS.get(key)
    if hit is not None and hit.stamp == stamp:
        return hit.data.get("finished"), hit.data.get("handed_off")
    if memo is not None and memo[0] == stamp:
        return memo[1]
    try:
        raw = _read_base(path)
    except Exception:
        return None
    if not isinstance(raw, dict) or not isinstance(raw.get("entries"), (list, packed.Entries)):
        return None
    flags = {"finished": raw.get("finished"), "handed_off": raw.get("handed_off")}
    token = raw.get("log")
    try:
        log = _journal(path).read_bytes() if token else b""
    except OSError:
        log = b""
    for line in log[:log.rfind(b"\n") + 1].splitlines():
        if b'"set"' not in line:
            continue
        try:
            op = decode_record(line)
        except ValueError:
            continue
        if isinstance(op, dict) and op.get("log") == token and isinstance(op.get("set"), dict):
            flags.update({k: v for k, v in op["set"].items() if k in flags})
    out = (flags["finished"], flags["handed_off"])
    cold = hit is None or hit.stamp is None or hit.stamp[0] != stamp[0]
    if cold and resuming and (resuming in (out[0] or []) or resuming in (out[1] or [])):
        ledger = _replay(key, path, _restore_base(key, raw), None, 0, *stamp)
        with _LOADED_LOCK:
            _LOADED[key] = ledger
    with _LOADED_LOCK:
        _FLAGS[key] = (stamp, out)
    return out


def in_lane(data: dict, e: dict, me: str) -> bool:
    """The entry was created by ``me`` or by a subagent below it (live or finished)."""
    return me in _chain(data, e, me)


def _chain(data: dict, e: dict, me: str) -> list[str]:
    """The creator of ``e`` and its ancestors. A parent subagent that made nothing itself is not in the tree, so
    the walk can end short of the chat: whatever hangs below it still belongs to the chat, whose own agent is
    the root of every lane."""
    chain = lineage(data, str(e.get("by") or ""))
    if chain and me == str(data.get("chat") or "") and me not in chain:
        chain.append(me)
    return chain


def _lane_test(data: dict, me: str, memo: Optional[dict] = None) -> Callable[[dict], bool]:
    """``in_lane(data, e, me)`` with one lineage walk per creator: the answer depends only on the row's ``by``."""
    memo = {} if memo is None else memo

    def mine(e: dict) -> bool:
        by = e.get("by")
        by = by if type(by) is str and by else str(by or "")
        hit = memo.get(by)
        if hit is None:
            hit = memo[by] = in_lane(data, e, me)
        return hit

    return mine


def _ledger_lane_test(ledger: _Ledger, me: str) -> Callable[[dict], bool]:
    with _LOADED_LOCK:
        memo = ledger.lane_memo.setdefault(me, {})
    return _lane_test(ledger.data, me, memo)


def _lane_entries(agent: Any, data: dict) -> Iterable[dict]:
    mine = _lane_test(data, creator_id(agent))
    return (e for e in data["entries"] if isinstance(e, dict) and mine(e))


def lane_entries(agent: Any, data: Optional[dict] = None) -> list[dict]:
    data = data if data is not None else _snapshot(chat_key(agent))
    return [_clone_json(e) for e in _lane_entries(agent, data)]


def lane_commands(agent: Any) -> Iterable[tuple[str, str]]:
    """Paths and commands of live rows in the lane, without exposing mutable ledger rows."""
    for e in _lane_entries(agent, _snapshot(chat_key(agent))):
        if e.get("exists", True) and (command := e.get("command")) and isinstance(path := e.get("path"), str):
            yield path, str(command)


def _revisit(e: dict, data: dict, me: str, finished: set, session: str = "") -> bool:
    """A decision that is asked about again at ``me``'s gate: one a finished subagent below ``me`` made (it passes
    to its parent when it finishes), or a keep that is a day old. The user's own keep and a hand-over to the user
    are left alone."""
    d = e.get("decision")
    if not isinstance(d, dict) or e.get("user") == "keep" or d.get("handed_over"):
        return False
    by = str(d.get("by") or "")
    if by and by != me and by in finished and me in lineage(data, by):
        return True
    if d.get("action") != "keep":
        return False
    if session and d.get("by") == me and d.get("session") == session:
        return False  # made in this session by this agent: a decision, however long the session runs
    try:
        return time.time() - float(d.get("time") or 0) >= STALE_KEEP_S
    except (TypeError, ValueError):
        return False


@functools.lru_cache(maxsize=8192)
def _command_roots(command: str, home: str) -> frozenset:
    return frozenset(command_cache_roots(command, home))


def _retire_caches(agent: Any, data: dict, run: Optional[Run] = None, *, probe: bool = True,
                   rows: Optional[list] = None) -> dict:
    me, key = creator_id(agent), chat_key(agent)
    ledger = _published(key, data) if rows is None else None
    if ledger is not None:
        candidates = _lane_traces(ledger, me)
    else:
        mine = _lane_test(data, me)
        candidates = [e for e in (_all_entries(data) if rows is None else rows)
                      if e.get("source") == "trace" and e.get("exists", True)
                      and mine(e) and _valid_path(e.get("path"))]
    if not candidates:
        return data
    if probe:
        run = run if run is not None else agent_run(agent)
        if run is None:
            return data
        env = backend_cache_env(run)
        home = env.pop("HOME", "")
        if not absolute_path(home):
            home = _home(run) or data.get("home") or ""
    else:
        env, home = {}, data.get("home") or ""
    if not absolute_path(home):
        return data
    home = posixpath.normpath(home)
    cwd = env.pop("PWD", "")
    roots = cache_roots(home, env, cwd)
    if probe:
        seen = _retire_memo(key, (home, frozenset(env.items()), cwd, frozenset(roots)))
        _KNOWN_CACHE_ROOTS[key] = seen
    else:
        seen = _KNOWN_CACHE_ROOTS.get(key) or {"clean": set(), "checked": set(), "found": set()}
    roots |= seen["found"]
    fresh = [e for e in candidates if (e["path"], e.get("time")) not in seen["clean"]]
    frozen = frozenset(roots)
    found: set[str] = set()
    if probe:
        dirs = (_cache_probe_dir(e) for e in fresh if not _cached_trace(e, frozen))
        found = discover_caches(run, dirs, home, roots, seen["checked"], budget=DISCOVER_BUDGET_S)
        roots.update(found)
        seen["found"].update(found)
    frozen = frozenset(roots)
    command_roots = ledger.plans.roots if ledger is not None else _command_roots
    retired = {(e["path"], e.get("time")) for e in (candidates if found else fresh)
               if _cached_trace(e, frozen) or _cached_trace(e, command_roots(e.get("command") or "", home))}
    if probe:
        seen["clean"].update((e["path"], e.get("time")) for e in fresh)
        seen["clean"].difference_update(retired)
    return _drop_retired(key, data, retired)


def _drop_retired(key: str, data: dict, retired: set) -> dict:
    if not retired:
        return data
    with _editing(key) as edit:
        index = _row_index(edit.ledger)
        edit.drops.update(d for d in retired if d[0] in index)
        whole = edit.ledger.data is data and all(d[0] in index for d in retired)
    if whole and edit.published is not None:
        return edit.published.data
    entries = [e for e in _all_entries(data) if (e.get("path"), e.get("time")) not in retired]
    return {**data, "entries": _compact_entries(entries, _covered_by(data))}


def _published(key: str, data: dict) -> Optional[_Ledger]:
    """The loaded ledger whose data ``data`` is, when the caller borrowed it."""
    with _LOADED_LOCK:
        hit = _LOADED.get(key)
    return hit if hit is not None and hit.data is data else None


def _lane_traces(ledger: _Ledger, me: str) -> Sequence:
    """The existing trace rows of ``me``'s lane with a valid path in this ledger version, in row order."""
    with _LOADED_LOCK:
        hit = ledger.lane_rows.get(("trace", me))
    if hit is not None:
        return hit
    rows = cold.lane_traces(ledger.live_lane(me), _valid_path)
    with _LOADED_LOCK:
        ledger.lane_rows[("trace", me)] = rows
    return rows


def _retire_known(agent: Any, ledger: _Ledger, traces: dict) -> dict:
    """``_retire_caches`` with ``probe`` False on the loaded ledger: each trace row is checked against the known
    cache folders once, while they stay the same, and a ledger already checked for a lane is not checked again."""
    data = ledger.data
    me = creator_id(agent)
    bys = frozenset(by for by, group in traces.items() if in_lane(data, group[0], me))
    home = data.get("home") or ""
    if not bys or not absolute_path(home):
        return data
    home = posixpath.normpath(home)
    key = chat_key(agent)
    seen = _KNOWN_CACHE_ROOTS.get(key) or {"clean": set(), "checked": set(), "found": set()}
    roots = frozenset(cache_roots(home, {}, "") | seen["found"])
    with _LOADED_LOCK:
        memo = _CACHED_ROWS.get(key)
        if memo is None or memo["sig"] != (home, roots) or len(memo["rows"]) > memo["limit"]:
            memo = _CACHED_ROWS[key] = {"sig": (home, roots), "rows": {}, "limit": 0}
        memo["limit"] = max(memo["limit"], 2 * len(data["entries"]) + 4096, 2 * sum(map(len, traces.values())) + 4096)
        lanes = ledger.retire_memo.setdefault((home, roots), {})
        hit = lanes.get(bys)
    if hit is None:
        verdicts = memo["rows"]
        found = set()
        for by in bys:
            for e in traces[by]:
                row = (e.get("path"), e.get("time"), e.get("command") or "")
                try:
                    cached = verdicts.get(row)
                except TypeError:
                    continue
                if cached is None:
                    cached = verdicts[row] = _valid_path(row[0]) and (
                        _cached_trace(e, roots) or _cached_trace(e, ledger.plans.roots(row[2], home)))
                if cached:
                    found.add(row[:2])
        hit = lanes[bys] = frozenset(found)
    return _drop_retired(key, data, hit - seen["clean"])


RETIRE_MEMO_TTL_S = 600.0
DISCOVER_BUDGET_S = 20.0
REFRESH_INTERVAL_S = 60.0
_RETIRE_MEMO: dict[str, dict] = {}
_KNOWN_CACHE_ROOTS: dict[str, dict] = {}
_CACHED_ROWS: dict[str, dict] = {}
_REFRESHING: dict[str, float] = {}


def _retire_memo(key: str, sig: tuple) -> dict:
    """Per chat, for one backend environment: the trace rows already found outside every cache root, the
    folders already probed for cache markers and the cache roots found. Forgotten after ``RETIRE_MEMO_TTL_S``,
    so a marker made later is found again."""
    now = time.monotonic()
    with _LOADED_LOCK:
        memo = _RETIRE_MEMO.get(key)
        if memo is None or memo["sig"] != sig or now - memo["at"] >= RETIRE_MEMO_TTL_S:
            memo = _RETIRE_MEMO[key] = {"sig": sig, "at": now, "clean": set(), "checked": set(), "found": set()}
        return memo


def pending(agent: Any, data: Optional[dict] = None, *, run: Optional[Run] = None, probe: bool = True) -> list[dict]:
    """Existing entries that ``agent`` or a finished subagent below it created and that need its decision:
    undecided ones, ones a finished subagent below it only kept, and keeps a day old. A subagent counts as
    finished only once its final result was given; until then its paths are its own gate's. With ``probe``
    False nothing runs on the backend: cache folders are only those the home and earlier probes already know."""
    key = chat_key(agent)
    borrowed = data is None
    grouped = None
    if borrowed and not probe:
        ledger = _ledger(key)
        data = ledger.data
        roots = ledger.lane_roots(creator_id(agent))
        opened = ledger.open_by if roots is None else cold.open_by(roots, _may_ask)
        kept = _retire_known(agent, ledger, opened["traces"])
        if kept is data:
            grouped = opened["top"]
    else:
        if borrowed:
            data = _ledger(key).data
        kept = _retire_caches(agent, data, run, probe=probe)
    data = kept
    rows = roots if grouped is not None and roots is not None else kept["entries"]
    me = creator_id(agent)
    session = str(getattr(agent, "session_id", "") or "")
    finished = set(data.get("finished") or [])
    running = (_running_subagents() | (set(data.get("tree") or {}) - finished)) - {me}

    def lane(by: str) -> bool:
        chain = lineage(data, by)
        return me in chain and not running.intersection(chain[:chain.index(me)])

    if grouped is not None:
        picked = sorted(i for by, group in grouped.items() if lane(by) for i in group
                        if not settled(rows[i]) or _revisit(rows[i], data, me, finished, session))
        return [_clone_json(rows[i]) for i in picked]
    lanes: dict[str, bool] = {}
    out = []
    for e in rows:
        if not e.get("exists", True):
            continue
        by = str(e.get("by") or "")
        if by not in lanes:
            lanes[by] = lane(by)
        if not lanes[by]:
            continue
        if settled(e) and not _revisit(e, data, me, finished, session):
            continue
        out.append(_clone_json(e) if borrowed else e)
    return out


def refresh_now(agent: Any) -> list[dict]:
    """The backend pass the stop gate leaves out: find cache folders, mark gone entries, scan inside folders."""
    if not any(e.get("exists", True) for e in _all_entries(_snapshot(chat_key(agent)))):
        return []
    run = agent_run(agent)
    if run is None:
        return []
    items = refresh(agent, run, pending(agent, run=run))
    if items:
        inner_items(agent, _snapshot(chat_key(agent)), items, run)
    return items


def refresh_soon(agent: Any) -> None:
    """Run ``refresh_now`` on a thread of its own, at most once per ``REFRESH_INTERVAL_S`` per chat."""
    key = chat_key(agent)
    if not key:
        return
    from gateway.resume_admission import deferring
    if deferring():
        return
    now = time.monotonic()
    with _LOADED_LOCK:
        if now - _REFRESHING.get(key, -REFRESH_INTERVAL_S) < REFRESH_INTERVAL_S:
            return
        _REFRESHING[key] = now

    @phase_function("gateway.background.leftovers_refresh")
    def work() -> None:
        try:
            refresh_now(agent)
        except Exception:
            logger.debug("created paths: background refresh failed", exc_info=True)
    threading.Thread(target=contextvars.copy_context().run, args=(work,), name="leftovers-refresh",
                     daemon=True).start()


def refresh(agent: Any, run: Optional[Run], entries: list[dict]) -> list[dict]:
    """Re-check ``entries`` on the backend: gone ones are marked so, sizes updated. Returns those that exist."""
    if not entries or run is None:
        return entries
    found = stat_paths(run, [e["path"] for e in entries])
    if found is None:
        return entries
    key = chat_key(agent)
    now = time.time()
    with _editing(key) as edit:
        index = _row_index(edit.ledger)
        for p in {x["path"] for x in entries}:
            if p in index:
                e = edit.row(index[p])
                hit = found.get(p)
                e["exists"], e["checked"] = hit is not None, now
                if hit is not None:
                    e["size"], e["dir"] = hit["size"], hit["dir"]
    fresh = _row_index(_ledger(key))
    return [_clone_json(fresh[e["path"]]) for e in entries if e["path"] in found and e["path"] in fresh]


class _StatScript(str):
    def __new__(cls, paths: Iterable[str]):
        script = "for p in " + " ".join(map(_q, paths)) + "; do " + _STAT_ONE + "done; echo DONE"
        return super().__new__(cls, script)


class _StatPaths(tuple):
    def __new__(cls, paths: Iterable[str]):
        return super().__new__(cls, dict.fromkeys(p for p in paths if _valid_path(p)))

    @functools.cached_property
    def script(self) -> str:
        return _StatScript(self)


def _settle_candidates(ledger: _Ledger, me: str, *, collect_traces: bool = False) -> _StatPaths:
    """The existing valid paths of ``me``'s lane in this ledger version, in row order, each once."""
    with _LOADED_LOCK:
        hit = ledger.lane_rows.get(("settle", me))
    if hit is not None:
        return hit
    traces = [] if collect_traces else None
    paths = _StatPaths(cold.lane_paths(ledger.live_lane(me), traces=traces, valid_path=_valid_path))
    with _LOADED_LOCK:
        ledger.lane_rows[("settle", me)] = paths
        if traces is not None:
            ledger.lane_rows[("trace", me)] = cold.Rows(traces)
    return paths


def settle_gone(agent: Any, run: Optional[Run] = None) -> list[str]:
    """Record as gone every existing entry of the agent's lane whose path the backend says is absent. Only an
    answered probe settles anything: no backend, a failed or unfinished probe (device offline) changes nothing."""
    run = run if run is not None else agent_run(agent)
    if run is None:
        return []
    key, me = chat_key(agent), creator_id(agent)
    paths = _settle_candidates(_ledger(key), me)
    if not paths:
        return []
    found = stat_paths(run, paths)
    if found is None:
        return []
    missing = {p for p in paths if p not in found}
    if not missing:
        return []
    now, settled_paths = time.time(), []
    with _editing(key) as edit:
        mine = _ledger_lane_test(edit.ledger, me)
        ix = edit.ledger.ix
        if ix is not None and len(missing) * 8 < len(ix.index):
            candidates = _matching_rows(edit.ledger, missing, set())
        else:
            candidates = _all_entries(edit.data)
        for e in candidates:
            if isinstance(e, dict) and e.get("path") in missing and e.get("exists", True) and mine(e):
                e = edit.row(e)
                e["exists"], e["checked"] = False, now
                e.setdefault("deleted_by", me)
                settled_paths.append(e["path"])
    return settled_paths


def decide(agent: Any, paths: list[str], action: str, reason: str) -> dict:
    """Mark the chat's entries for ``paths`` kept or handed to the user, with ``reason``."""
    if action not in _DECISIONS:
        return {"ok": False, "error": f"unknown decision {action!r}"}
    if action == "keep" and temporary_reason(reason) and not _work_product(reason):
        return {"ok": False, "error": "a keep must be for good: if you still need the path, keep working and delete it "
                                      "when you are done; otherwise hand it to the user with a reason"}
    key = chat_key(agent)
    me = creator_id(agent)
    home = ""
    if _wants_home(paths):
        run = agent_run(agent)
        home = _home(run) if run is not None else ""
    wanted = {posixpath.normpath(expand_home(p, home)) for p in paths if isinstance(p, str) and p}
    directories = {p for p in wanted if _valid_path(p)}
    done, matched = [], set()
    decision = {"action": "keep", "reason": (reason or "").strip()[:300], "by": me,
                "time": time.time(), "session": str(getattr(agent, "session_id", "") or "")}
    if action == "hand_over":
        decision["handed_over"] = True
    with _editing(key) as edit:
        data = edit.data
        for e in _matching_rows(edit.ledger, wanted, directories):
            if not (isinstance(e.get("path"), str) and e.get("exists", True)):
                continue
            path = e["path"]
            matches = directories.intersection(_ancestors(path)) if posixpath.isabs(path) else set()
            if path in wanted:
                matches.add(path)
            if matches and in_lane(data, e, me):
                matched.update(matches)
                edit.row(e)["decision"] = decision.copy()
                done.append(e["path"])
        unknown = sorted(wanted - matched)
        if done:
            _remember_lane_edit(agent, edit)
    return {"ok": bool(done), "decided": done, "unknown": unknown}


def _matching_rows(ledger: _Ledger, wanted: set, directories: set) -> list:
    """Rows in ledger order at a wanted path or under a wanted folder."""
    with ledger.index_lock:
        ix = ledger.ix
        if ix is None:
            ix = ledger.ix = _Index(ledger.data)
    if not ix.unique:
        return list(_all_entries(ledger.data))
    paths = {p for p in wanted if p in ix.index}
    for d in directories:
        paths.update(ix.under(d))
    roots = {ix.covered_by.get(p, p) for p in paths}
    entries = ledger.data["entries"]
    slots = {r: ix.slot(r) for r in roots}
    if any(i is None or entries[i].get("path") != r for r, i in slots.items()):
        return list(_all_entries(ledger.data))
    return [e for i in sorted(slots.values()) for e in (entries[i], *entries[i].get("covered", ()))
            if e.get("path") in paths]


def _remember_lane_edit(agent: Any, edit: _Edit) -> None:
    by, key = creator_id(agent), chat_key(agent)
    tree = edit.get("tree") or {}
    if by != key and by not in tree:
        edit.set["tree"] = {**tree, by: _parent_id(agent) or key}
        name = task_name(agent)
        if name:
            edit.set["names"] = {**(edit.get("names") or {}), by: name}


def _remember_lane(agent: Any, data: dict) -> None:
    """A subagent that decides on its children's items is part of the tree even if it made nothing itself, so
    its own finish passes its decisions to its parent."""
    by, key = creator_id(agent), chat_key(agent)
    if by != key and by not in data["tree"]:
        data["tree"][by] = _parent_id(agent) or key
        name = task_name(agent)
        if name:
            data.setdefault("names", {})[by] = name


def expand_home(path: str, home: str) -> str:
    """``~``, ``~/x``, ``$HOME`` and ``${HOME}/x`` as the backend's home folder; the records hold absolute paths."""
    for head in ("~", "$HOME", "${HOME}"):
        if home and (path == head or path.startswith(head + "/")):
            return posixpath.normpath(home + path[len(head):])
    return path


def _wants_home(paths: Iterable[Any]) -> bool:
    return any(isinstance(p, str) and p.startswith(("~", "$HOME", "${HOME}")) for p in paths)


def _home_probe(run: Run) -> tuple[str, str]:
    """``(home, "")`` or ``("", why)``: the backend's home folder, or what the backend said when it could not tell
    (a full disk, a dead connection), so a failed probe is never taken for a path."""
    try:
        code, out = run('printf %s "$HOME"')
    except Exception as exc:
        return "", f"{type(exc).__name__}: {exc}"[:200]
    if code == 0 and out.strip().startswith("/"):
        return out.strip(), ""
    detail = " ".join((out or "").split())[:160]
    return "", f"exit code {code}" + (f": {detail}" if detail else ", no home folder reported")


def _home(run: Run) -> str:
    return _home_probe(run)[0]


_DELETE_SCRIPT = ('p=$1; if [ -f "$p/.git" ]; then git -C "$p" worktree remove --force "$p" >/dev/null 2>&1; fi; '
                  'if [ -L "$p" ] || [ -e "$p" ]; then rm -rf -- "$p"; fi; '
                  'if [ -L "$p" ] || [ -e "$p" ]; then echo STILL; else echo GONE; fi')


NOT_PROVEN = "not proven created by this chat: no record that one of its agents made it, so it is not deleted"


def _keep_refused(e: dict, why: str, me: str, data: dict, now: float) -> None:
    """A path the delete refused stays on the Leftovers page with the reason, unless someone already decided it
    (the user's keep) or a subagent that made it still runs (that wait ends by itself)."""
    if e.get("user") == "keep" or why.startswith("a subagent that made it still runs"):
        return
    if isinstance(e.get("decision"), dict) and e["decision"].get("handed_over"):
        return
    e["decision"] = {"action": "keep", "reason": f"the delete was refused: {why}"[:300], "by": me, "time": now,
                     "handed_over": True}


_BULK_DELETE_SCRIPT = r'''
while [ "$#" -ge 2 ]; do
    p=$1; kind=$2; shift 2
    parent=${p%/*}; name=${p##*/}; parent=${parent:-/}
    if (
        cd -P -- "$parent" && [ "$(pwd -P)" = "$parent" ] || exit 1
        if [ "$kind" = d ]; then
            [ ! -L "./$name" ] && rmdir -- "./$name"
        else
            [ ! -d "./$name" ] || [ -L "./$name" ] || exit 1
            rm -f -- "./$name"
        fi
    ) 2>/dev/null; then printf 'GONE\t%s\n' "$p"; fi
done
'''


def _sorted_path_rows(rows: Iterable[dict], prefixes: list[str]) -> tuple[list[str], list[dict]]:
    outer: list[str] = []
    for prefix in prefixes:
        if not outer or not prefix.startswith(outer[-1]):
            outer.append(prefix)
    if len(outer) == 1:
        pairs = [(path, row) for row in rows if isinstance(path := row.get("path"), str) and path.startswith(outer[0])]
    else:
        pairs = []
        for row in rows:
            path = row.get("path")
            if isinstance(path, str):
                i = bisect.bisect_right(outer, path) - 1
                if i >= 0 and path.startswith(outer[i]):
                    pairs.append((path, row))
    pairs.sort(key=lambda pair: pair[0])
    return [path for path, _ in pairs], [row for _, row in pairs]


def _bulk_plan(wanted: list[str], index: dict[str, dict], data: dict, me: str, home: str,
               mine: Optional[Callable[[dict], bool]] = None,
               row_index: Optional[_Index] = None,
               live_view: Optional[tuple[list[str], list[dict], list[dict]]] = None) -> tuple[list[str], set[str]]:
    table = _mount_table()
    eligible = {root for root in wanted
                if home and not _within(home, root) and _valid_path(root) and not is_pseudo_path(root, table)}
    prefixes = sorted(root + "/" for root in eligible if not root.endswith("/"))
    double_slash = "//" in eligible
    bulk: set[str] = set()
    if not prefixes and not double_slash:
        return list(wanted), bulk
    mine = mine if mine is not None else _lane_test(data, me)
    if row_index is not None and row_index.unique and row_index.sorted is not None:
        keys = row_index.sorted
        _bulk_matches(keys, lambda i: row_index.index[keys[i]], prefixes, double_slash, index, mine, bulk)
    else:
        if live_view is None:
            unindexed = _all_entries(data)
        else:
            keys, rows, unindexed = live_view
            _bulk_matches(keys, rows.__getitem__, prefixes, double_slash, index, mine, bulk)
        scan_prefixes = sorted(["//", *prefixes]) if double_slash else prefixes
        keys, rows = _sorted_path_rows(unindexed, scan_prefixes)
        if keys:
            _bulk_matches(keys, rows.__getitem__, prefixes, double_slash, index, mine, bulk)
    return [p for p in wanted if p not in bulk] + sorted(bulk, key=lambda p: (-p.count("/"), p)), bulk


def _bulk_matches(keys: list[str], row_at: Callable[[int], dict], prefixes: list[str], double_slash: bool,
                  index: dict[str, dict], mine: Callable[[dict], bool], bulk: set[str]) -> None:
    ranges = {}
    spans: list[tuple[int, int]] = []
    for prefix in prefixes:
        lo = bisect.bisect_left(keys, prefix)
        hi = bisect.bisect_left(keys, prefix[:-1] + "0", lo)
        if lo == hi:
            continue
        ranges[prefix[:-1]] = (lo, hi)
        if spans and lo <= spans[-1][1]:
            start, end = spans[-1]
            spans[-1] = (start, max(end, hi))
        else:
            spans.append((lo, hi))
    valid, owned = [], []
    for lo, hi in spans:
        for i in range(lo, hi):
            row = row_at(i)
            path = row["path"]
            if _valid_path(path):
                valid.append(i)
                if path in index and mine(row):
                    bulk.add(path)
                    owned.append(i)
    for root, (lo, hi) in ranges.items():
        matches = valid if root in index else owned
        j = bisect.bisect_left(matches, lo)
        if j < len(matches) and matches[j] < hi:
            bulk.add(root)
    if double_slash:
        lo = bisect.bisect_right(keys, "//")
        hi = bisect.bisect_left(keys, "/0", lo)
        for i in range(lo, hi):
            row = row_at(i)
            path = row["path"]
            if _valid_path(path) and _eligible_above(path, {"//"}):
                if path in index and mine(row):
                    bulk.update((path, "//"))
                elif "//" in index:
                    bulk.add("//")


def _eligible_above(path: str, eligible: set[str]) -> set[str]:
    return eligible.intersection(_ancestors(path))


def _below(keys: list[str], p: str) -> tuple[int, ...]:
    """Positions in sorted ``keys`` of the paths ``_within`` ``p``."""
    prefix = p.rstrip("/") + "/"
    inside = range(bisect.bisect_left(keys, prefix), bisect.bisect_left(keys, prefix[:-1] + "0"))
    if prefix == p:
        return tuple(inside)
    return (*range(bisect.bisect_left(keys, p), bisect.bisect_right(keys, p)), *inside)


class _Foreign:
    """Every chat's live paths, merged and counted per chat, kept current from the store's change log."""

    def __init__(self, ino: Optional[int], offset: int):
        self.ino, self.offset = ino, offset
        self.listed: Optional[int] = None
        self.roots: dict[str, tuple] = {}
        self.versions: dict[str, object] = {}
        self.deferred: Optional[str] = None
        self.exact: dict[str, frozenset[str]] = {}
        self.stripped: dict[str, frozenset[str]] = {}
        self.above: dict[str, dict[str, int]] = {}

    @staticmethod
    def _count(table: dict, keys: Iterable[str], chat: str, step: int) -> None:
        """Exact and stripped roots are sets per chat; only ancestors need branch counts."""
        single = frozenset((chat,))
        for k in keys:
            if step > 0:
                owners = table.setdefault(k, single)
                if owners is not single:
                    table[k] = owners | single
            elif table[k] == single:
                del table[k]
            else:
                table[k] = table[k] - single

    def _apply(self, chat: str, exact: Iterable[str], stripped: Iterable[str], step: int) -> None:
        exact = tuple(exact)
        self._count(self.exact, exact, chat, step)
        self._count(self.stripped, stripped, chat, step)
        for path in exact:
            self._count_parents(chat, path, step)

    def _count_parents(self, chat: str, path: str, step: int) -> None:
        """Count direct paths and nonempty child branches, propagating only ownership transitions."""
        while (i := path.rfind("/")) >= 0:
            path = path[:i]
            owners = self.above.setdefault(path, {})
            old = owners.get(chat, 0)
            if count := old + step:
                owners[chat] = count
                if old:
                    break
            else:
                del owners[chat]
                if not owners:
                    del self.above[path]

    def refresh(self, chat, load_base):
        path = _file(chat)
        with _read_gate(path):
            empty = {"chat": chat, "entries": [], "tree": {}, "names": {}}
            ledger = _read_snapshot(chat, path, empty, load_base, roots_only=True)
            ix = ledger.ix
            if ix is not None and ix.foreign is not None and ix.foreign[0] is self.versions.get(chat):
                exact = self.roots[chat][0]
                dirty = ix.foreign[1]
                live = {p for p in dirty if p in ix.pos and ix.index[p].get("exists", True)}
                removed = (dirty - live) & exact
                added = live - exact
                self._apply(chat, removed, removed, -1)
                self._apply(chat, added, added, 1)
                exact.difference_update(removed)
                exact.update(added)
                dirty.clear()
                return
            roots = ledger.live_roots
            self.put(chat, roots)
            if ix is not None and ix.unique and roots[0] == roots[1]:
                exact = set(roots[0])
                self.roots[chat] = exact, exact
                token = self.versions[chat] = object()
                ix.foreign = token, set()

    def put(self, chat: str, roots: tuple) -> None:
        self.versions.pop(chat, None)
        old = self.roots.get(chat)
        if old is roots or (old is not None and old[0] == roots[0]):
            return
        self.roots[chat] = roots
        if old is None:
            self._apply(chat, roots[0], roots[1], 1)
            return
        self._apply(chat, old[0] - roots[0], old[1] - roots[1], -1)
        self._apply(chat, roots[0] - old[0], roots[1] - old[1], 1)

    def drop(self, chat: str) -> None:
        self.versions.pop(chat, None)
        old = self.roots.pop(chat, None)
        if old is not None:
            self._apply(chat, old[0], old[1], -1)

    def held(self, key: str, p: str) -> bool:
        def other(owners) -> bool:
            return bool(owners) and (len(owners) > 1 or key not in owners)

        return (other(self.exact.get(p)) or other(self.above.get(p.rstrip("/")))
                or any(p[i] == "/" and other(self.stripped.get(p[:i])) for i in range(len(p))))


_CHANGES = ".changes"
_CHANGES_ROTATE_BYTES = 1 << 20
_FOREIGN: dict[Path, _Foreign] = {}
_FOREIGN_LOCK = threading.Lock()


def _note_change(path: Path) -> None:
    """Append the chat of the record at ``path`` to the store's change log, which other chats' readers in any
    process follow instead of checking every record."""
    line = (path.name[:-len(".json")] + "\n").encode("utf-8")
    changes = path.parent / _CHANGES
    try:
        fd = os.open(changes, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            if os.fstat(fd).st_size >= _CHANGES_ROTATE_BYTES:
                tmp = changes.with_name(f"{_CHANGES}.{os.getpid()}.{threading.get_ident()}.tmp")
                tmp.write_bytes(line)
                os.replace(tmp, changes)
                return
            os.write(fd, line)
            if os.fstat(fd).st_nlink:
                return
        finally:
            os.close(fd)
        with open(changes, "ab") as f:
            f.write(line)
    except OSError:
        logger.warning("created paths: could not note a change of %s", path.name, exc_info=True)


def _settled_roots(chat: str, load_base: Optional[Callable] = None) -> tuple:
    if not chat:
        return _ledger(chat).live_roots
    path = _file(chat)
    with _read_gate(path):
        empty = {"chat": chat, "entries": [], "tree": {}, "names": {}}
        return _read_snapshot(chat, path, empty, load_base, roots_only=True).live_roots


def _foreign_index(exclude: Optional[str] = None) -> _Foreign:
    store = store_dir()
    changes = store / _CHANGES
    try:
        st = os.stat(changes)
        ino, size = st.st_ino, st.st_size
    except OSError:
        ino, size = None, 0
    try:
        listed = os.stat(store).st_mtime_ns
    except OSError:
        listed = None
    memo = _FOREIGN.get(store)
    if memo is None:
        memo = _FOREIGN[store] = _Foreign(ino, size)
    load_base = functools.partial(_load_uncached, mounts=functools.cache(_mount_table))
    if memo.deferred is not None and memo.deferred != exclude:
        memo.refresh(memo.deferred, load_base)
        memo.deferred = None

    def refresh(chat):
        if chat == exclude:
            memo.deferred = chat
        else:
            memo.refresh(chat, load_base)

    rotated = memo.ino != ino or size < memo.offset
    if rotated or memo.listed != listed:
        present = chats()
        for chat in set(memo.roots).difference(present):
            memo.drop(chat)
        for chat in present:
            if rotated or chat not in memo.roots:
                refresh(chat)
        memo.listed = listed
        if rotated:
            memo.ino, memo.offset = ino, size
    if size > memo.offset:
        try:
            with open(changes, "rb") as f:
                f.seek(memo.offset)
                raw = f.read(size - memo.offset)
        except OSError:
            del _FOREIGN[store]
            return _foreign_index(exclude)
        end = raw.rfind(b"\n") + 1
        for chat in dict.fromkeys(raw[:end].decode("utf-8", "replace").split()):
            refresh(chat)
        memo.offset += end
    return memo


def _other_chat_paths(key: str, paths: set[str], *, editing: bool = False) -> set[str]:
    key = _file(key).name[:-len(".json")] if key else key
    with _FOREIGN_LOCK:
        memo = _foreign_index(key if editing else None)
        return {p for p in paths if memo.held(key, p)}


def _bulk_unlink(run: Run, items: list[tuple[str, str]]) -> set[str]:
    deleted = set()
    for batch, args in shell_batches(items):
        try:
            code, out = run(f"(\nset -- {args}\n{_BULK_DELETE_SCRIPT}\n)")
        except Exception:
            continue
        if code == 0:
            confirmed = {row[5:] for row in out.splitlines() if row.startswith("GONE\t")}
            deleted.update(path for path, _ in batch if path in confirmed)
    return deleted


def _delete_candidates(ledger: _Ledger, wanted: list[str]) -> Iterable[dict]:
    ix = ledger.ix
    if ix is None or not ix.unique:
        return _all_entries(ledger.data)
    paths = set(wanted)
    last = None
    for prefix in sorted(p.rstrip("/") + "/" for p in wanted if _valid_path(p)):
        if last is not None and prefix.startswith(last):
            continue
        last = prefix
        paths.update(_ancestors(prefix[:-1]))
        paths.update(ix.under(prefix))
    return (ix.index[p] for p in paths if p in ix.index)


def delete(agent: Any, paths: list[str]) -> dict:
    """Delete ``paths`` of the agent's own lane (its chat's own and its subagents', recorded as made by an agent
    of the chat) and record them as gone, in one step and without an approval card. Never a path of another
    lane or chat, one the user kept, one a live subagent still works in, one that was only reported along with
    other paths, a path that holds another lane's item, nor $HOME and the folders above it. A root-owned traced
    path (``sudo``, or uid 0 on a backend that is not root) is refused without a decision: the tool never runs
    sudo; the agent runs ``sudo rm -rf -- <path>`` itself or hands it over. When the request covers individually
    tracked descendants, remove only those paths, and remove directories only if now empty."""
    key, me = chat_key(agent), creator_id(agent)
    run = agent_run(agent)
    if run is None:
        return {"ok": False, "error": "no backend to delete on", "deleted": [], "methods": {}, "refused": {}, "unknown": []}
    home, home_error = _home_probe(run)
    if home:
        remember_home(key, home)
    wanted = list(dict.fromkeys(posixpath.normpath(expand_home(p, home)) if p.startswith(("/", "~", "$HOME", "${HOME}"))
                                else p for p in paths if isinstance(p, str) and p))
    uid: list = []

    def backend_uid() -> Optional[int]:
        if not uid:
            try:
                code, out = run("id -u")
                uid.append(int(out.strip()) if code == 0 else None)
            except Exception:
                uid.append(None)
        return uid[0]

    settle_gone(agent, run)
    deleted: list[str] = []
    methods: dict[str, str] = {}
    already_gone: list[str] = []
    refused: dict[str, str] = {}
    unknown: list[str] = []
    with _editing(key) as edit:
        data = edit.data
        finished = set(data.get("finished") or [])
        live = _live_below(agent, data, finished) - {me}
        mine = _ledger_lane_test(edit.ledger, me)
        chains: dict[str, list] = {}

        def chain_of(e: dict) -> list:
            by = str(e.get("by") or "")
            hit = chains.get(by)
            if hit is None:
                hit = chains[by] = _chain(data, e, me)
            return hit

        index, gone, unindexed = {}, {}, []
        for e in _delete_candidates(edit.ledger, wanted):
            p = e.get("path")
            exists = e.get("exists", True)
            if exists:
                if p in index:
                    unindexed.append(index[p])
                index[p] = e
            else:
                unindexed.append(e)
                if exists is False and mine(e):
                    gone[p] = e
        owned: Optional[dict] = None
        pairs = sorted(((str(o.get("path")), o) for o in index.values()), key=lambda pair: pair[0])
        held_keys = [k for k, _ in pairs]
        held_rows = [o for _, o in pairs]
        planned, bulk = _bulk_plan(wanted, index, data, me, home, mine, edit.ledger.ix,
                                   (held_keys, held_rows, unindexed))
        outside_chat = _other_chat_paths(key, bulk, editing=True) if bulk else set()
        device_denial = _bulk_device_check(key) if bulk else None
        bulk_entries = {}
        for p in planned:
            if p not in index and p in gone and _absent(run, p):
                # Deleted by an earlier call of this lane and still gone: say so, do not call it unproven.
                already_gone.append(p)
                continue
            e = index.get(p)
            inside = False
            synthetic = p in bulk and e is None
            if synthetic:
                e = {"path": p, "by": me, "dir": True}
            if e is None and _valid_path(p):
                parent = next((index[q] for q in _ancestors(p) if q in index), None)
                if parent is not None:
                    if parent.get("dir") is True and mine(parent):
                        e, inside = parent, True
                else:
                    if owned is None:
                        owned = _owned_roots(agent, home)
                    if owned:
                        from tools.approval_standing import owned_root_of
                        hit = owned_root_of(p, owned)
                        if hit:
                            e, inside = {"path": hit[0], "by": me, "exists": True, "owned_by_user": hit[1]}, True
            if e is None or not (inside and e.get("owned_by_user")) and not mine(e):
                unknown.append(p)
                refused[p] = NOT_PROVEN
                continue
            chain = chain_of(e)
            why = ""
            if e.get("user") == "keep":
                why = "the user kept it on the Leftovers page"
            elif live.intersection(chain[:chain.index(me)]):
                why = "a subagent that made it still runs"
            elif e.get("exact", True) is False:
                why = "it was reported together with other paths, so it may hold more than the agents made"
            elif p.startswith(VOLUME_PREFIX):
                why = ""
            elif not _valid_path(p):
                why = "it is, or holds, the home folder"
            elif not home:
                # The device could not say where home is (a full disk, say): report that, decide nothing.
                refused[p] = f"the device could not report its home folder ({home_error}), so nothing was deleted"
                continue
            elif p == home or _within(home, p):
                why = "it is, or holds, the home folder"
            else:
                above = [index[q] for q in _ancestors(p) if q in index]
                held = any(o is not e and o.get("exists", True) and not mine(o)
                           for o in map(held_rows.__getitem__, _below(held_keys, p)))
                if held or p in outside_chat:
                    why = "it overlaps a tracked path outside your lane"
                else:
                    for parent in above:
                        parent_chain = chain_of(parent)
                        if me not in parent_chain:
                            why = "it is inside a tracked path outside your lane"
                            break
                        if parent.get("user") == "keep":
                            why = "a containing directory is kept by the user"
                            break
                        if live.intersection(parent_chain[:parent_chain.index(me)]):
                            why = "a subagent that made it still runs in a containing directory"
                            break
                    if not why and p in bulk and device_denial is not None:
                        why = device_denial(p)
                if not why and (e.get("sudo") is True or (e.get("uid") == 0 and backend_uid() != 0)):
                    if p in bulk:
                        refused[p] = "root-owned: bulk deletion cannot remove it; hand it over"
                    else:
                        refused[p] = (f"root-owned, needs sudo: run `sudo rm -rf -- {_q(p)}` yourself (your own path, "
                                      "no approval card), or hand it over" if _sudo_ok(p, [home])
                                      else "root-owned and outside your home: hand it over, never sudo it")
                    continue
            if why:
                refused[p] = why
                if not inside and not synthetic:
                    _keep_refused(edit.row(e), why, me, data, now=time.time())
                continue
            if p in bulk:
                bulk_entries[p] = e
                continue
            try:
                if p.startswith(VOLUME_PREFIX):
                    method = "docker volume rm"
                    code, out = run(f"docker volume rm -- {_q(p[len(VOLUME_PREFIX):])} >/dev/null 2>&1 "
                                    f"|| ! docker volume inspect -- {_q(p[len(VOLUME_PREFIX):])} >/dev/null 2>&1; "
                                    "echo GONE")
                else:
                    code, out, method = _delete_path(run, key, p)
            except Exception as exc:
                refused[p] = str(exc) if isinstance(exc, DeviceRefused) else f"the delete failed: {exc}"
                None if inside else _keep_refused(edit.row(e), refused[p], me, data, now=time.time())
                continue
            if code != 0 or "GONE" not in out:
                refused[p] = "it is still there after the delete"
                None if inside else _keep_refused(edit.row(e), refused[p], me, data, now=time.time())
                continue
            if not inside:  # the folder above stays recorded; it may hold more of the lane's work
                edit.row(e).update(exists=False, checked=time.time(), deleted_by=me)
            deleted.append(p)
            methods[p] = method
        if bulk_entries:
            removed = _bulk_unlink(run, [(p, "d" if e.get("dir") else "f") for p, e in bulk_entries.items()])
            for p, e in bulk_entries.items():
                if p not in removed:
                    refused[p] = ("directory kept: it has remaining contents or could not be safely removed"
                                  if e.get("dir") else "the tracked path could not be safely removed")
                    if p in index:
                        _keep_refused(edit.row(e), refused[p], me, data, now=time.time())
                    continue
                if p in index:
                    edit.row(e).update(exists=False, checked=time.time(), deleted_by=me)
                deleted.append(p)
                methods[p] = "rmdir" if e.get("dir") else "rm"
        if deleted:
            _forget_inner_edit(edit, deleted)
    out = {"ok": bool(deleted or already_gone) and not refused and not unknown, "deleted": deleted,
           "methods": methods, "refused": refused, "unknown": unknown}
    if already_gone:
        out["already_gone"] = already_gone
    return out


class DeviceRefused(Exception):
    """The device plugin refused to remove a path, or could not."""


def _bulk_device_check(session: str) -> Optional[Callable[[str], str]]:
    core = sys.modules.get("hermes_device_core")
    check = getattr(core, "device_write_denial", None)
    if check is None:
        return None
    try:
        res = core.upload_resolution(session)
    except core.BindError as exc:
        message = exc.message
        return None if exc.code == "runs_on_pod" else lambda _: message
    conn = core.hub().device(res.binding.device_id)
    if conn is None:
        return lambda _: "the device is not connected"
    from agent.file_safety import device_write_policy
    bound = res.binding.dir
    policy = {}

    def denial(path: str) -> str:
        if bound and _within(bound, path):
            return "it is, or holds, the chat's bound folder"
        with device_write_policy(policy):
            return check(conn, path) or ""

    return denial


def _device_remove(session: str, path: str) -> Optional[bool]:
    """Remove ``path`` with the device plugin's own ``file_remove``, which starts no command: a command needs a new
    spool folder on the device, and on a full disk none can be made. True: gone. None: no device plugin or device
    that can (the caller runs ``rm``). Raises DeviceRefused with the device's words. The caller has already decided
    the lane owns ``path``."""
    core = sys.modules.get("hermes_device_core")
    remove = getattr(core, "remove_for_session", None)
    if remove is None:
        return None
    try:
        return remove(session, path)
    except getattr(core, "BindError", ()) as exc:
        raise DeviceRefused(f"the device refused the delete: {exc.message}"[:300]) from exc


def _delete_path(run: Run, session: str, path: str) -> tuple[int, str, str]:
    """The exit code, output and method of removing ``path``: through the device when it can, else with ``rm`` by a command."""
    if _device_remove(session, path):
        return 0, "GONE", "file_remove"
    code, out = run(f"set -- {_q(path)}; " + _DELETE_SCRIPT)
    return code, out, "rm"


def _owned_roots(agent: Any, home: str) -> dict:
    """Folder -> ledger id, for each folder the user's own decision-ledger words gave this lane."""
    try:
        from tools import approval_standing
        stmts = approval_standing.chat_statements(approval_standing.chat_messages_of(agent))
        return approval_standing.owned_roots(stmts, home) if stmts else {}
    except Exception:
        logger.debug("created paths: owned roots unreadable", exc_info=True)
        return {}


def _absent(run: Run, path: str) -> bool:
    try:
        code, out = run(f"set -- {_q(path)}; " + 'if [ -L "$1" ] || [ -e "$1" ]; then echo THERE; else echo GONE; fi')
    except Exception:
        return False
    return code == 0 and "GONE" in out


def chats() -> list[str]:
    """The chat keys that have a record."""
    try:
        return sorted(p.stem for p in store_dir().glob("*.json"))
    except OSError:
        return []


def user_mark(key: str, paths: list[str], *, kept: bool = False, deleted: bool = False) -> list[str]:
    """The user's own choice on the chat's entries for ``paths``: kept, or deleted (the entry is gone)."""
    wanted = {posixpath.normpath(p) for p in paths if isinstance(p, str) and p}
    done: list[str] = []
    with _editing(key) as edit:
        for e in _matching_rows(edit.ledger, wanted, set()):
            if e.get("path") in wanted and e.get("exists", True):
                e = edit.row(e)
                if kept:
                    e["user"] = "keep"
                if deleted:
                    e["exists"], e["checked"], e["user"] = False, time.time(), "deleted"
                done.append(e["path"])
    return done


# --- probes on the backend ----------------------------------------------------------------------------------

def _q(s: str) -> str:
    return shlex.quote(s)


_MISSING_LOOP = ("if [ ! -e \"$p\" ] && [ ! -L \"$p\" ]; then q=$p; "
                 "while d=$(dirname -- \"$q\"); [ \"$d\" != \"$q\" ] && [ ! -e \"$d\" ]; do q=$d; done; "
                 "printf 'N\\t%s\\t%s\\n' \"$p\" \"$q\"; fi; ")
_STAT_ONE = ("if [ -d \"$p\" ] && [ ! -L \"$p\" ]; then "
             "s=$(timeout 20 du -sk -- \"$p\" 2>/dev/null | cut -f1); printf 'd\\t%s\\t%s\\n' \"${s:-0}\" \"$p\"; "
             "elif [ -e \"$p\" ] || [ -L \"$p\" ]; then "
             "s=$(wc -c < \"$p\" 2>/dev/null | tr -d ' '); printf 'f\\t%s\\t%s\\n' \"${s:-0}\" \"$p\"; fi; ")


def _missing_script(paths: list[str]) -> str:
    return "for p in " + " ".join(_q(p) for p in paths) + "; do " + _MISSING_LOOP + "done; "


def _parse_missing(out: str, paths: list[str]) -> dict[str, str]:
    found: dict[str, str] = {}
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) == 3 and parts[0] == "N" and parts[1] in paths:
            found[parts[1]] = parts[2]
    return found


def missing_tops(run: Run, paths: list[str]) -> Optional[dict[str, str]]:
    """Path -> its top-most ancestor (or itself) that does not exist yet, for each of ``paths`` that does not
    exist. ``None`` when the probe failed."""
    paths = [p for p in dict.fromkeys(paths) if _valid_path(p)]
    if not paths:
        return {}
    try:
        code, out = run(_missing_script(paths) + "echo DONE")
    except Exception:
        logger.debug("created paths: probe failed", exc_info=True)
        return None
    if code != 0 or "DONE" not in out:
        return None
    return _parse_missing(out, paths)


def _parse_stats(out: str, paths: Iterable[str]) -> dict[str, dict]:
    paths = set(paths)
    found: dict[str, dict] = {}
    for line in out.splitlines():
        parts = line.split("\t", 2)
        if len(parts) == 3 and parts[0] in ("d", "f") and parts[2] in paths:
            try:
                size = int(parts[1] or 0)
            except ValueError:
                size = 0
            found[parts[2]] = {"dir": parts[0] == "d", "size": size * 1024 if parts[0] == "d" else size}
    return found


def stat_paths(run: Run, paths: Iterable[str]) -> Optional[dict[str, dict]]:
    """Path -> ``{"dir", "size"}`` for each of ``paths`` that exists; ``None`` when the probe failed."""
    if not isinstance(paths, _StatPaths):
        paths = _StatPaths(paths)
    if not paths:
        return {}
    script = paths.script
    try:
        code, out = run(script)
    except Exception:
        logger.debug("created paths: stat failed", exc_info=True)
        return None
    if code != 0 or "DONE" not in out:
        return None
    return _parse_stats(out, paths)


def file_ops_run(file_ops: Any) -> Run:
    def run(script: str) -> tuple[int, str]:
        res = file_ops._exec(script, timeout=60)
        return int(getattr(res, "exit_code", 1) or 0), str(getattr(res, "stdout", "") or "")
    return run


def agent_run(agent: Any) -> Optional[Run]:
    try:
        from tools.file_tools import _get_file_ops
        return file_ops_run(_get_file_ops(getattr(agent, "_current_task_id", None) or "default"))
    except Exception:
        logger.debug("created paths: no backend for the agent", exc_info=True)
        return None


def watched(path: str, home: str, bound: Optional[str]) -> bool:
    """Under ~/.cache, ~/Projects, the bound folder, or directly in $HOME."""
    if not _valid_path(path):
        return False
    home = posixpath.normpath(home) if home and posixpath.isabs(home) else ""
    bound = posixpath.normpath(bound) if bound and posixpath.isabs(bound) else ""
    if bound in _PROTECTED or bound == home or (home and _within(home, bound)):
        bound = ""
    if bound and _within(path, posixpath.normpath(bound)) and path != posixpath.normpath(bound):
        return True
    if not home or path in (home, posixpath.join(home, ".cache"), posixpath.join(home, "Projects")):
        return False
    if posixpath.dirname(path) == home:
        return True
    return any(_within(path, posixpath.join(home, d)) and path != posixpath.join(home, d) for d in (".cache", "Projects"))


class CommandProbe:
    """Created paths of one terminal command from its own words: probed before the command runs, checked after.
    A path counts only when the command names it, it was absent before and it exists after the command
    succeeded. A new parent folder counts only for ``mkdir -p`` and ``git worktree add`` (the commands that make
    parents) and only while it holds nothing but the way to the target; otherwise only the target counts."""

    def __init__(self, command: str, cwd: Optional[str], run: Run, bound: Optional[str]):
        self.cands = command_candidates(command, cwd)
        self.command = command
        self.cwd = cwd
        self.run = run
        self.bound = bound
        self.home = ""
        self._cache_roots: Optional[set[str]] = None
        self._checked_cache_dirs: set[str] = set()
        self.missing: dict[str, str] = {}
        self.volumes: list[str] = []
        self.active = bool(self.cands["paths"] or self.cands["mktemp"] or self.cands["volumes"])

    def caches(self, candidates: Iterable[dict]) -> set[str]:
        roots = self._cache_roots
        if roots is None:
            env = backend_cache_env(self.run)
            home = env.pop("HOME", "")
            if not absolute_path(home):
                home = self.home if absolute_path(self.home) else _home(self.run)
            self.home = posixpath.normpath(home) if absolute_path(home) else ""
            cwd = env.pop("PWD", "") or self.cwd or ""
            roots = self._cache_roots = cache_roots(self.home, env, cwd) | command_cache_roots(self.command, self.home, cwd)
        dirs = (_cache_probe_dir(e) for e in candidates if not _trace_excluded(e["path"], self.home, roots))
        roots.update(discover_caches(self.run, dirs, self.home, roots, self._checked_cache_dirs))
        return roots

    def _full(self, kind: str, p: str) -> str:
        return p if kind == "abs" else (posixpath.join(self.home, p) if self.home else "")

    def before(self) -> None:
        """The home folder, the docker volumes that do not exist yet and the candidate paths that do not exist
        yet, in one exec."""
        if not self.active:
            return
        self.home = plain_append_home(self.run, self.command, self.cands)
        found: Optional[dict[str, str]] = None
        if not self.home:
            script = "printf 'H\\t%s\\n' \"$HOME\"; "
            if self.cands["volumes"]:
                script += ("for v in " + " ".join(_q(v) for v in self.cands["volumes"]) + "; do "
                           "docker volume inspect -- \"$v\" >/dev/null 2>&1 || printf 'V\\t%s\\n' \"$v\"; done; ")
            absolute = [p for k, p in self.cands["paths"] if k == "abs" and _valid_path(p)]
            relative = [p for k, p in self.cands["paths"] if k == "home"]
            if absolute or relative:
                script += "echo HOME_DONE; "
                if absolute:
                    script += _missing_script(list(dict.fromkeys(absolute)))
                if relative:
                    script += ("case $HOME in /*) for r in " + " ".join(_q(r) for r in dict.fromkeys(relative))
                               + "; do p=${HOME%/}/$r; " + _MISSING_LOOP + "done ;; esac; ")
            script += "echo DONE"
            try:
                code, out = self.run(script)
            except Exception:
                self.active = False
                return
            for line in out.splitlines():
                if line.startswith("H\t"):
                    self.home = line[2:].strip()
                elif line.startswith("V\t"):
                    self.volumes.append(line[2:].strip())
            if absolute or relative:
                full = [self._full(k, p) for k, p in self.cands["paths"]]
                found = (_parse_missing(out, [p for p in full if p])
                         if code == 0 and "DONE" in out.split("HOME_DONE", 1)[-1] else {})
        parents = {self._full(k, p) for k, p in self.cands["parents"]}
        paths = [self._full(k, p) for k, p in self.cands["paths"]]
        paths = [p for p in paths if p and watched(p, self.home, self.bound)]
        if found is None:
            found = (missing_tops(self.run, paths) or {}) if paths else {}
        for p in paths:
            top = found.get(p)
            if top is None:
                continue
            if p in parents and watched(top, self.home, self.bound):
                self.missing[p] = top
            else:
                self.missing[p] = p

    def _after_script(self, pairs: list[tuple[str, str]], plain: list[str]) -> str:
        """One exec for :meth:`after`: for each new path and its new top, whether the top holds nothing but the
        way to the path (``W``), then the size of whichever of the two is kept; and the size of each plain path."""
        out = []
        for i, (path, top) in enumerate(pairs):
            checks, cur = [], top
            for part in posixpath.relpath(path, top).split("/"):
                checks.append(f"[ \"$(ls -A -- {_q(cur)} 2>/dev/null)\" = {_q(part)} ] || w=0; ")
                cur = posixpath.join(cur, part)
            out.append(f"w=1; {''.join(checks)}printf 'W\\t{i}\\t%s\\n' \"$w\"; "
                       f"if [ \"$w\" = 1 ]; then p={_q(top)}; else p={_q(path)}; fi; " + _STAT_ONE)
        if plain:
            out.append("for p in " + " ".join(_q(p) for p in plain) + "; do " + _STAT_ONE + "done; ")
        return "".join(out) + "echo DONE"

    def after(self, result: dict) -> list[dict]:
        """The entries this command proved it created (``result`` is the backend's result dict)."""
        if not self.active or result.get("returncode", result.get("exit_code")) != 0:
            return []
        pairs = [(p, top) for p, top in self.missing.items() if top != p]
        ordered = [p if top == p else None for p, top in self.missing.items()]
        if self.cands["mktemp"]:
            lines = [ln.strip() for ln in str(result.get("output") or "").splitlines() if ln.strip()]
            if len(lines) == 1 and watched(lines[0], self.home, self.bound):
                ordered.append(lines[0])
        items = []
        plain = [p for p in dict.fromkeys(p for p in ordered if p is not None) if _valid_path(p)]
        if pairs or plain:
            found: dict[str, dict] = {}
            tops: list[str] = []
            try:
                code, out = self.run(self._after_script(pairs, plain))
            except Exception:
                logger.debug("created paths: after probe failed", exc_info=True)
                code, out = 1, ""
            if code == 0 and "DONE" in out:
                kept = {}
                for line in out.splitlines():
                    parts = line.split("\t")
                    if len(parts) == 3 and parts[0] == "W" and parts[1].isdecimal() and int(parts[1]) < len(pairs):
                        kept[int(parts[1])] = parts[2] == "1"
                chosen = iter(top if kept.get(i) else path for i, (path, top) in enumerate(pairs))
                tops = list(dict.fromkeys(next(chosen) if p is None else p for p in ordered))
                found = _parse_stats(out, [t for t in tops if _valid_path(t)])
            parents = {p for p, entry in found.items() if entry.get("dir")}
            items = [{"path": p, **found[p], "exact": True} for p in tops
                     if p in found and parents.isdisjoint(_ancestors(p))]
        items += [{"path": f"docker-volume:{v}", "exact": True} for v in self.volumes]
        return items


MAX_TRACE_ITEMS = 500
_TRACE_TEMP_ROOTS = ("/tmp", "/var/tmp")  # no-tmp: ok — shared roots excluded from tracking


def _trace_excluded(path: str, home: str, roots: Optional[set[str]] = None) -> bool:
    path = posixpath.normpath(path)
    in_home = bool(home) and _within(path, home)
    return (not in_home and any(_within(path, root) for root in _TRACE_TEMP_ROOTS)) or any(
        _within(path, root) for root in (cache_roots(home) if roots is None else roots)
    )


def _cache_probe_dir(entry: dict) -> str:
    path = posixpath.normpath(entry["path"])
    return path if entry.get("dir") is True else posixpath.dirname(path)


def _trace_candidates(raw: list) -> list[dict]:
    return [item for item in raw[:MAX_TRACE_ITEMS]
            if isinstance(item, dict) and item.get("source") == "trace" and _valid_path(item.get("path"))]


def _trace_allowed_owners(run: Run, paths: list[str]) -> set[str]:
    """Check ambiguous sudo paths on the device. Its trace UID is the creator, not the current owner."""
    allowed = set()
    limit = 20
    for offset in range(0, len(paths), limit):
        batch = paths[offset:offset + limit]
        script = ("id -u || exit; for p in " + " ".join(_q(p) for p in batch) + "; do "
                  'uid=$(stat -c %u -- "$p" 2>/dev/null) && printf \'%s\\t%s\\n\' "$uid" "$p"; done; true')
        try:
            code, out = run(script)
        except Exception:
            logger.debug("created paths: trace ownership probe failed", exc_info=True)
            break
        device_uid, _, rows = out.partition("\n")
        if code != 0 or not device_uid.isascii() or not device_uid.isdecimal():
            break
        for row in rows.split("\n"):
            uid, _, path = row.partition("\t")
            if uid in ("0", device_uid) and path in batch:
                allowed.add(path)
    return allowed


def _word_paths(command: str, cwd: Optional[str]) -> list[tuple[str, str]]:
    """Every word of ``command`` that reads as a path (an option's ``=value`` too), resolved like
    ``command_candidates`` resolves its targets."""
    out = []
    for segment in split_words(command or "") or []:
        for w in segment:
            w = w.split("=", 1)[1] if w.startswith("-") and "=" in w else w
            if w and not w.startswith("-"):
                r = resolve(w, cwd)
                if r:
                    out.append(r)
    return out


def traced_items(result: dict, probe: CommandProbe) -> list[dict]:
    """Accept the device's created tops without turning existing parents into owned paths."""
    raw = result.get("created_paths")
    if not isinstance(raw, list) or not raw:
        return []
    candidates = _trace_candidates(raw)
    roots = probe.caches(candidates)
    if not probe.home:
        return []
    home = posixpath.normpath(probe.home)
    out = []
    for item in candidates:
        path = posixpath.normpath(item["path"])
        uid, sudo = _trace_uid(item.get("uid")), item.get("sudo", False)
        if uid < 0 or not isinstance(sudo, bool) or _within(home, path) or _trace_excluded(path, home, roots):
            continue
        out.append({"path": path, "dir": item.get("dir") is True, "exact": True,
                    "size": item.get("size"), "uid": uid, "sudo": sudo})
    allowed = _trace_allowed_owners(probe.run, [item["path"] for item in out if item["sudo"]])
    return [item for item in out if not item["sudo"] or item["path"] in allowed]


def vanished_items(result: dict, probe: CommandProbe) -> list[dict]:
    """The traced paths of ``result["vanished_paths"]`` (made and removed again by the command's own processes)
    worth recording: only those the command's words name, or a folder above one. A temporary file a tool makes and
    removes by itself is not a path the chat will ever delete."""
    raw = result.get("vanished_paths")
    if not isinstance(raw, list) or not raw:
        return []
    candidates = _trace_candidates(raw)
    roots = probe.caches(candidates)
    if not probe.home:
        return []
    home = posixpath.normpath(probe.home)
    named = [p if kind == "abs" else posixpath.join(home, p)
             for kind, p in probe.cands["paths"] + _word_paths(probe.command, probe.cwd)]
    out = []
    for item in candidates:
        path = posixpath.normpath(item["path"])
        if not _trace_excluded(path, home, roots) and any(_within(n, path) for n in named):
            out.append({"path": path, "dir": False, "exact": True, "size": 0, "gone": True,
                        "uid": _trace_uid(item.get("uid")), "sudo": False})
    return out


def record_vanished(agent: Any, command: str, result: dict, probe: Optional[CommandProbe]) -> None:
    """Record, as the chat's own and gone, the paths the traced command made and removed again."""
    if agent is None or not isinstance(result, dict) or probe is None:
        return
    found = vanished_items(result, probe)
    if found:
        record(agent, found, "terminal", command, source="trace")


def _trace_overflow(trace: dict, raw: Any) -> int:
    more = trace.get("more")
    return (more if type(more) is int and more > 0 else 0) + (
        max(0, len(raw) - MAX_TRACE_ITEMS) if isinstance(raw, list) else 0
    )


def _untraced_fallback(items: list[dict], raw: Any, probe: CommandProbe) -> list[dict]:
    """An incomplete trace permits fallback for missing paths, not for ones the trace already reported."""
    seen = {posixpath.normpath(item["path"]) for item in raw[:MAX_TRACE_ITEMS]
            if isinstance(item, dict) and item.get("source") == "trace" and _valid_path(item.get("path"))
            } if isinstance(raw, list) else set()
    roots = probe.caches(items) if items else set()
    return [item for item in items if not _trace_excluded(item["path"], probe.home, roots)
            and not any(_within(item["path"], path) or _within(path, item["path"]) for path in seen)]


@phase_function("tool.paths.command")
def record_command(agent: Any, command: str, result: dict, probe: Optional[CommandProbe]) -> None:
    """After a foreground terminal command: what a trace of it, or else its own words, proved it created. With a
    trace (``result["trace"]``) only its items count, even for a command that failed; the command patterns are
    the fallback for a command that was not traced, or whose trace may miss paths (lost or incomplete). A
    device's inotify report of what appeared while it ran is never used: it names no process."""
    if agent is None or not isinstance(result, dict) or probe is None:
        return
    trace = result.get("trace")
    raw = result.get("created_paths")
    if isinstance(trace, dict):
        found = traced_items(result, probe)
        if probe.home:
            remember_home(chat_key(agent), probe.home)
        omitted = _trace_overflow(trace, raw)
        if found or omitted:
            record(agent, found, "terminal", command, source="trace", trace_paths_omitted=omitted)
        record_vanished(agent, command, result, probe)
        lost = trace.get("lost")
        if trace.get("incomplete") is not True and not (isinstance(lost, int) and not isinstance(lost, bool)
                                                        and lost > 0):
            ok = result.get("returncode", result.get("exit_code")) == 0
            if ok and probe.volumes:  # docker's daemon makes a volume, not the command's processes
                _record_volumes(agent, [{"path": f"{VOLUME_PREFIX}{v}"} for v in probe.volumes], command)
            return
    elif probe.home:
        remember_home(chat_key(agent), probe.home)
    items = probe.after(result)
    volumes = [i for i in items if i["path"].startswith(VOLUME_PREFIX)]
    items = [i for i in items if not i["path"].startswith(VOLUME_PREFIX)]
    if isinstance(trace, dict):
        items = _untraced_fallback(items, raw, probe)
    if items:
        record(agent, items, "terminal", command)
    if volumes:
        _record_volumes(agent, volumes, command)


def _record_volumes(agent: Any, volumes: list[dict], command: str) -> None:
    key = chat_key(agent)
    with _LOCK:
        data = _snapshot(key)
        have = {e.get("path") for e in _all_entries(data)}
        added = []
        for v in volumes:
            if v["path"] not in have:
                added.append({"path": v["path"], "by": creator_id(agent), "tool": "terminal",
                              "command": command[:300], "time": time.time(), "size": 0, "dir": False,
                              "exists": True, "checked": time.time(), "exact": True, "kind": "volume",
                              "source": "command"})
        if added:
            data = {**data, "entries": [*data["entries"], *added]}
        _save(key, data)


# --- the file tools -----------------------------------------------------------------------------------------

def before_write(file_ops: Any, paths: list[str]) -> dict[str, str]:
    """Path -> top-most new path, for each of ``paths`` that does not exist yet (probed on the backend)."""
    if current_agent() is None:
        return {}
    try:
        return missing_tops(file_ops_run(file_ops), [p for p in paths if p]) or {}
    except Exception:
        logger.debug("created paths: write probe failed", exc_info=True)
        return {}


def reported_tops(path: str, top: Optional[str]) -> dict[str, str]:
    """``before_write``'s answer for ``path`` from what the write itself found missing before it wrote."""
    if current_agent() is None or not top or not _valid_path(path):
        return {}
    return {path: top}


@phase_function("tool.paths.write")
def after_write(tool: str, tops: dict[str, str], sizes: Optional[dict[str, int]] = None) -> None:
    agent = current_agent()
    if agent is None or not tops:
        return
    sizes = sizes or {}
    items = [{"path": top, "dir": top != path, "size": int(sizes.get(path) or 0), "exact": True}
             for path, top in tops.items()]
    try:
        record(agent, items, tool)
    except Exception:
        logger.debug("created paths: record failed", exc_info=True)


# --- the notice and the tool --------------------------------------------------------------------------------

def human_size(n: int) -> str:
    size = float(n or 0)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def _age(t: Any) -> str:
    try:
        secs = max(0, time.time() - float(t))
    except (TypeError, ValueError):
        return "?"
    if secs < 3600:
        return f"{int(secs // 60)}m"
    if secs < 86400:
        return f"{int(secs // 3600)}h"
    return f"{int(secs // 86400)}d"


NOTICE_TITLE = "Files this agent created that still exist"


def notice_text(items: list[dict], me: str, names: Optional[dict] = None, attempt: int = 1,
                inner: Optional[list[dict]] = None, sudo_roots: Iterable[str] = ()) -> str:
    lines = [NOTICE_TITLE, ""]
    if attempt > 1:
        lines += [f"You have not decided these yet (request {attempt}). You cannot finish until every item below "
                  "is deleted, kept with a reason, or handed to the user with a reason. Do that now, with tool "
                  "calls, before any other text.", ""]
    lines += [
             "Before you report done, decide each item below:",
             "A directory path can decide its tracked descendants in one call.",
             "- delete it: leftovers(action=\"delete\", paths=[...]) (no approval; it works for what your subagents "
             "made too),",
             "- keep it: leftovers(action=\"keep\", paths=[...], reason=\"one line why\"),",
             "- or, when only the user can judge it, leftovers(action=\"hand_over\", paths=[...], reason=\"...\"): it is "
             "kept and listed on the user's Leftovers page; nobody is asked in the chat.",
             "Keep what is the work product (files the user asked for, repos, commits). Delete scratch, "
             "worktrees and build output you no longer need. An item marked kept was decided earlier, by a "
             "subagent or a day or more ago: delete it, or keep it again with a fresh reason. Your answer above is "
             "already shown to the user: do not repeat or restate it. When every item is decided, end with one "
             "short line saying what you deleted, kept or handed over.", ""]
    for e in items[:MAX_NOTICE_ITEMS]:
        by = e.get("by") or "?"
        name = (names or {}).get(by) or ""
        who = "" if by == me else f", by {name[:60] + ('…' if len(name) > 60 else '') if name else 'a subagent'}"
        what = e.get("tool") or "?"
        if what == "terminal" and e.get("command"):
            what = (e["command"].split("\n", 1)[0])[:60]
        d = e.get("decision") if isinstance(e.get("decision"), dict) else None
        if d and temporary_reason(d.get("reason")) and not d.get("handed_over") and not _work_product(d.get("reason")):
            what += f'; you kept it "{d.get("reason")}", which is not a decision now that you are done'
        elif d:
            dby = str(d.get("by") or "")
            who_kept = "you" if dby == me else ((names or {}).get(dby) or "a subagent")
            what += f'; kept by {who_kept[:60]} {_age(d.get("time"))} ago: "{str(d.get("reason") or "")[:120]}"'
        root = ("; root-owned: delete it with sudo rm -rf yourself"
                if e.get("sudo") is True and _sudo_ok(e.get("path"), sudo_roots) else
                "; root-owned: hand it over, do not sudo it" if e.get("sudo") is True else "")
        lines.append(f"- {e['path']}{'/' if e.get('dir') else ''} ({human_size(e.get('size') or 0)}, "
                     f"{_age(e.get('time'))} ago{who}; {what}{root})")
    if len(items) > MAX_NOTICE_ITEMS:
        lines.append(f"- and {len(items) - MAX_NOTICE_ITEMS} more: leftovers(action=\"list\")")
    lines += _inner_lines(inner or [])
    return "\n".join(lines)


REVIEW_TITLE = "Tidy up your leftovers now"


def review_request(chat: str) -> Optional[dict]:
    """What the hub's \"Tidy up\" button sends to one chat: ``{"kind", "text"}``, the text of a short turn that
    only reviews the chat's leftovers with the ``leftovers`` tool and reports what it deleted and kept. The hub
    submits it as an injected kind (``agent/authorship.py``), so it never shows as the user's message. ``None``
    when the chat has nothing left to review. Every existing item is listed, decided or not: the user asked."""
    from agent.authorship import LEFTOVERS_REVIEW
    data = _snapshot(chat)
    items = [e for e in data["entries"] if e.get("exists", True) and e.get("user") != "keep"]
    if not items:
        return None
    items.sort(key=lambda e: -(e.get("size") or 0))
    names = data.get("names") or {}
    lines = [REVIEW_TITLE, "",
             "The user asked you to review everything your agents created that still exists. Do only this: no "
             "other work, no other tools than leftovers (and a read of a file when you must know what it is).",
             "- delete what is scratch or no longer needed: leftovers(action=\"delete\", paths=[...]),",
             "- keep the work product with a fresh one-line reason: leftovers(action=\"keep\", paths=[...], reason=...),",
             "- or, when only the user can judge, leftovers(action=\"hand_over\", paths=[...], reason=...).",
             "Then report in one or two lines what you deleted and what you kept, and why. Skip an item a "
             "subagent that is still running works in.", ""]
    for e in items[:MAX_NOTICE_ITEMS]:
        by = str(e.get("by") or "")
        d = e.get("decision") if isinstance(e.get("decision"), dict) else None
        note = f'; kept {_age(d.get("time"))} ago: "{str(d.get("reason") or "")[:120]}"' if d else "; undecided"
        who = "" if by == chat else f", by {(names.get(by) or 'a subagent')[:60]}"
        lines.append(f"- {e['path']}{'/' if e.get('dir') else ''} ({human_size(e.get('size') or 0)}, "
                     f"{_age(e.get('time'))} ago{who}{note})")
    if len(items) > MAX_NOTICE_ITEMS:
        lines.append(f"- and {len(items) - MAX_NOTICE_ITEMS} more: leftovers(action=\"list\")")
    lines += _inner_lines(inner_items(None, data, items))
    return {"kind": LEFTOVERS_REVIEW, "text": "\n".join(lines)}


def _inner_lines(inner: list[dict]) -> list[str]:
    """The prompt lines for build output inside kept folders: each with its size and what it is."""
    if not inner:
        return []
    lines = ["", "Regenerable build output and other large folders inside the folders above are listed on their own "
                 "(largest first). Delete the output you no longer need: leftovers(action=\"delete\", "
                 "paths=[...]). Keep the folder, its source, its commits and anything you still need. "
                 "leftovers(action=\"list\") shows the current sizes."]
    for i in inner[:MAX_NOTICE_ITEMS]:
        lines.append(f"- {i['path']}/ ({human_size(i['size'])}; {i.get('label') or 'regenerable build output'})")
    if len(inner) > MAX_NOTICE_ITEMS:
        lines.append(f"- and {len(inner) - MAX_NOTICE_ITEMS} more: leftovers(action=\"list\")")
    return lines


# --- build output inside a recorded folder --------------------------------------------------------------------

MIN_INNER_BYTES = 100 * 1024 * 1024
BIG_INNER_BYTES = 1024 * 1024 * 1024
INNER_TTL_S = 3600
MAX_INNER_ITEMS = 60
_INNER_NAMES = ("target", "target-*", "ci-target-*", "build", "runs", "bins", "tmp", ".cache", "node_modules",
                "CMakeFiles")
_INNER_FIND = (
    r'''d=$1; find "$d" -mindepth 1 -maxdepth 6 \( -name .git -prune \) -o -type d \( '''
    + " -o ".join(f"-name {shlex.quote(n)}" for n in _INNER_NAMES) +
    r''' \) -prune -print 2>/dev/null | head -200 | while IFS= read -r p; do
  if [ -n "$(git -C "$(dirname -- "$p")" ls-files -- "$(basename -- "$p")" 2>/dev/null | head -1)" ]; then continue; fi
  printf 'C\t%s\n' "$p"; done
if [ -e "$d/.git" ]; then git -C "$d" ls-files -o --directory 2>/dev/null | head -200 |
  while IFS= read -r p; do case $p in */) printf 'U\t%s\n' "$d/${p%/}";; esac; done; fi
''')
# Folders by size, whatever they are called (dumps/, game/, cache/, run/ ...): a capped ``du`` keeps what it counted
# when the cap hits. A folder that holds a checkout (a ``.git`` inside), tracked files, or sits in a checkout
# without being git-ignored, is source: never listed.
_INNER_BIG = (
    r'''timeout 45 du -k -x --max-depth=4 -- "$d" 2>/dev/null | awk -F'\t' -v m=@MIN_KB@ '$1 >= m' | sort -rn |
  head -300 | while IFS=$'\t' read -r k p; do
  [ "$p" = "$d" ] && continue
  [ -e "$p/.git" ] && continue
  if git -C "$p" rev-parse --show-toplevel >/dev/null 2>&1 && ! git -C "$p" check-ignore -q -- "$p" 2>/dev/null; then continue; fi
  if [ -n "$(find "$p" -maxdepth 4 -name .git -print -quit 2>/dev/null)" ]; then continue; fi
  if [ -n "$(git -C "$(dirname -- "$p")" ls-files -- "$(basename -- "$p")" 2>/dev/null | head -1)" ]; then continue; fi
  printf 'B\t%s\t%s\n' "$k" "$p"; done
''')


def _inner_script() -> str:
    return _INNER_FIND + _INNER_BIG.replace("@MIN_KB@", str(max(1, BIG_INNER_BYTES // 1024))) + "echo DONE\n"


_SIZE_SCRIPT = (
    'p=$1; o=$(timeout 15 du -k -x -d1 -- "$p" 2>/dev/null); rc=$?; '
    'if [ $rc -eq 124 ]; then printf \'L\\t%s\\n\' "$(printf %s "$o" | awk -v p="$p" \'$2 != p {s += $1} END {print s + 0}\')"; '
    'else printf \'S\\t%s\\n\' "$(printf %s "$o" | tail -n 1 | cut -f1)"; fi')
INNER_BUDGET_S = 40.0
INNER_SCAN_DEADLINE_S = 150.0


def _walk_size(run: Run, path: str) -> Optional[int]:
    """Bytes under ``path``; a walk that hits its 15 s cap reports what it had counted (a lower bound, which is
    enough to tell a huge folder from a small one). ``None`` when the folder is gone or the probe failed."""
    try:
        code, out = run(f"set -- {_q(path)}; " + _SIZE_SCRIPT)
    except Exception:
        return None
    if code != 0:
        return None
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) == 2 and parts[0] in ("S", "L"):
            try:
                return int(parts[1]) * 1024
            except ValueError:
                return None
    return None


def _scan_inner(run: Run, folder: str, budget_s: float = INNER_BUDGET_S) -> Optional[list[dict]]:
    """The regenerable subfolders of ``folder`` (build output by name, or untracked/git-ignored folders of a
    worktree, never one that holds a tracked file), with their sizes, largest first; ``None`` when the probe
    failed. Each folder is sized with a capped walk and the whole scan stops sizing at ``budget_s``; the ones
    left unsized are not listed this time (the next scan, an hour on, starts with them)."""
    try:
        code, out = run(f"set -- {_q(folder)}; " + _inner_script())
    except Exception:
        logger.debug("created paths: inner scan failed", exc_info=True)
        return None
    if code != 0 or "DONE" not in out:
        return None
    named, loose, big = [], [], {}
    for line in out.splitlines():
        if line[:2] in ("C\t", "U\t"):
            p = posixpath.normpath(line[2:])
            if _valid_path(p) and p != folder and _within(p, folder):
                (named if line[0] == "C" else loose).append(p)
        elif line.startswith("B\t"):
            _, _, rest = line.partition("\t")
            kb, _, raw = rest.partition("\t")
            p = posixpath.normpath(raw)
            if kb.isdigit() and _valid_path(p) and p != folder and _within(p, folder):
                big[p] = int(kb) * 1024
    # An untracked folder that holds a build folder is listed by that build folder, the more precise item.
    loose = [p for p in loose if not any(_within(q, p) for q in named)]
    found = list(dict.fromkeys(named + loose))
    found = [p for p in found if not any(q != p and _within(p, q) for q in found)]
    # A large folder is listed by what holds its size: one that a single subfolder fills by half or more gives
    # way to that subfolder. A named or git-ignored item beats a large folder it holds or sits inside.
    big = {p: n for p, n in big.items() if not any(q != p and _within(q, p) and m * 2 >= n for q, m in big.items())
           and not any(_within(p, q) or _within(q, p) for q in found)}
    start = time.monotonic()
    items = [{"path": p, "size": n, "big": True} for p, n in big.items()]
    for p in found:
        if time.monotonic() - start >= budget_s:
            break
        size = _walk_size(run, p)
        if size is not None:
            items.append({"path": p, "size": size})
    items.sort(key=lambda i: -i["size"])
    return items[:MAX_INNER_ITEMS]


def inner_items(agent: Any, data: dict, entries: list[dict], run: Optional[Run] = None) -> list[dict]:
    """Build output inside the existing recorded folders of ``entries``, as rows of their own (``inside`` names
    the folder). Re-scanned on the backend at most once an hour per folder; cached in the record."""
    cache = data.get("inner") or {}
    now = time.time()
    changed = False
    rows: list[dict] = []
    # Folders never scanned go first, then the stalest, so a scan cut off by its overall deadline resumes where it
    # stopped on the next call instead of re-scanning the same first folders every time.
    entries = sorted(entries, key=lambda e: float((cache.get(e.get("path")) or {}).get("checked") or 0)
                     if isinstance(e, dict) else 0.0)
    started = time.monotonic()
    for e in entries:
        if not (isinstance(e, dict) and e.get("dir") and e.get("exists", True) and _valid_path(e.get("path"))):
            continue
        folder = e["path"]
        got = cache.get(folder)
        stale = not isinstance(got, dict) or now - float(got.get("checked") or 0) >= INNER_TTL_S
        if run is not None and stale and time.monotonic() - started < INNER_SCAN_DEADLINE_S:
            items = _scan_inner(run, folder)
            if items is not None:
                if not changed:
                    cache = dict(cache)
                got = cache[folder] = {"checked": now, "items": items}
                changed = True
        for i in (got or {}).get("items") or []:
            if int(i.get("size") or 0) >= MIN_INNER_BYTES:
                big = i.get("big") is True
                rows.append({"path": i["path"], "size": int(i["size"]), "dir": True, "inside": folder,
                             "by": e.get("by"), "kind": "large folder" if big else "build output",
                             "label": (f"large folder inside {folder}, not recognised as build output: check what it "
                                       "holds first" if big else f"regenerable build output inside {folder}")})
    if changed:
        with _editing(data.get("chat") or chat_key(agent)) as edit:
            edit.set["inner"] = {**(edit.data.get("inner") or {}), **cache}
    rows.sort(key=lambda r: -r["size"])
    return list({r["path"]: r for r in reversed(rows)}.values())[::-1]


def _forget_inner_edit(edit: _Edit, deleted: list[str]) -> None:
    inner = edit.get("inner")
    if not inner or not isinstance(inner, dict):
        return
    exact = set(deleted)
    prefixes = {p.rstrip("/") for p in deleted}

    def removed(path: str) -> bool:
        if path in exact:
            return True
        slash = path.rfind("/")
        while slash >= 0:
            if path[:slash] in prefixes:
                return True
            slash = path.rfind("/", 0, slash)
        return False

    out, changed = {}, False
    for folder, got in inner.items():
        if isinstance(got, dict) and isinstance(got.get("items"), list):
            kept = [i for i in got["items"] if not removed(str(i.get("path")))]
            if len(kept) != len(got["items"]):
                got, changed = {**got, "items": kept}, True
        out[folder] = got
    if changed:
        edit.set["inner"] = out


def _forget_inner(data: dict, path: str) -> None:
    for got in (data.get("inner") or {}).values():
        if isinstance(got, dict) and isinstance(got.get("items"), list):
            got["items"] = [i for i in got["items"] if not _within(str(i.get("path")), path)]


@dataclass(frozen=True)
class _ListPage:
    total_size: int
    count: int
    top: list[dict]
    listed: set
    folders: list[dict]


def _list_page(agent: Any, data: dict) -> _ListPage:
    ledger = _published(chat_key(agent), data)
    key = ("list", creator_id(agent))
    if ledger is not None:
        with _LOADED_LOCK:
            hit = ledger.lane_rows.get(key)
        if hit is not None:
            return hit
        live = list(map(cold.read, ledger.live_lane(key[1], top=True)))
    else:
        live = [e for e in _lane_entries(agent, data) if e.get("exists", True)]
    total = sum(int(e.get("size") or 0) for e in uncovered_entries(live))
    folders = [e for e in live if e.get("dir")]
    listed = {e.get("path") for e in live} if folders else set()
    live.sort(key=lambda e: -(e.get("size") or 0))
    page = _ListPage(total, len(live), live[:200], listed, folders)
    if ledger is not None:
        with _LOADED_LOCK:
            ledger.lane_rows[key] = page
    return page


@phase_function("tool.paths.leftovers")
def leftovers_tool(action: str = "list", paths: Optional[list] = None, reason: str = "", agent: Any = None) -> str:
    agent = agent if agent is not None else current_agent()
    key = chat_key(agent)
    if not key:
        return json.dumps({"ok": False, "error": "no chat to read"})
    action = (action or "list").strip().lower()
    if action == "list":
        ledger = _ledger(key)
        _settle_candidates(ledger, creator_id(agent), collect_traces=True)
        data = _retire_caches(agent, ledger.data)
        if settle_gone(agent):
            data = _snapshot(key)
        me, names = creator_id(agent), data.get("names") or {}
        page = _list_page(agent, data)
        rows = []
        for e in page.top:
            row = {k: e.get(k) for k in ("path", "by", "tool", "size", "dir", "exists", "decision")}
            row["exists"] = True
            row["goal"] = "" if row["by"] == key else str(names.get(row["by"]) or "")
            row["creator"] = "this chat" if row["by"] == key else row["by"]
            row["mine"] = row["by"] == me
            row["age"] = _age(e.get("time"))
            if e.get("sudo") is True:
                row["sudo"] = True
            rows.append(row)
        count = page.count
        for i in inner_items(agent, data, page.folders, agent_run(agent)):
            if i["path"] in page.listed:
                continue
            count += 1
            rows.append({"path": i["path"], "by": i["by"], "size": i["size"], "dir": True, "exists": True,
                         "inside": i["inside"], "kind": i["kind"], "mine": i["by"] == me,
                         "creator": "this chat" if i["by"] == key else i["by"],
                         "note": f"{i['label']}: delete it to free space; the folder, its source and commits stay"})
        rows.sort(key=lambda r: -(r.get("size") or 0))
        mine = _lane_test(data, me)
        omitted = sum(n for by, n in (data.get("trace_paths_omitted") or {}).items() if mine({"by": by}))
        result = {"ok": True, "chat": key, "count": count, "total_size": page.total_size, "entries": rows[:200]}
        if omitted:
            result["trace_paths_omitted"] = omitted
        return json.dumps(result, ensure_ascii=False)
    if action == "delete":
        if not isinstance(paths, list) or not paths:
            return json.dumps({"ok": False, "error": "paths is required"})
        return json.dumps(delete(agent, [str(p) for p in paths]), ensure_ascii=False)
    if action in _DECISIONS:
        if not isinstance(paths, list) or not paths:
            return json.dumps({"ok": False, "error": "paths is required"})
        if not (reason or "").strip():
            return json.dumps({"ok": False, "error": "reason is required: one line on why"})
        return json.dumps(decide(agent, [str(p) for p in paths], action, reason), ensure_ascii=False)
    return json.dumps({"ok": False, "error": f"unknown action {action!r}"})

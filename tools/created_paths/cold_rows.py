"""In-memory representation of proven Leftovers snapshots, independent of their wire format.

A cold record is an exact tuple of ownership fields, gate eligibility, keys and values.
Unlike dicts, tuples of scalars leave CPython's cyclic GC after collection. Live top-level
rows stay dicts: callers use their identity across revisions to detect changed files.
"""
import threading
from collections.abc import MutableMapping, Sequence
from itertools import chain

MIN_ROWS = 50_000


def read(raw):
    if type(raw) is not tuple:
        return raw
    keys, values = raw[-2:]
    row = dict(zip(keys, values))
    decision = row.get("decision")
    if type(decision) is tuple:
        row["decision"] = dict(zip(*decision))
    return row


def stored(entries):
    return entries.raw if isinstance(entries, Rows) else entries


def ownership(row):
    if type(row) is tuple:
        return row[:6]
    return (row.get("path"), row.get("exists", True), row.get("by"), row.get("source"),
            row.get("exact", True), row.get("dir"))


def path_of(raw):
    return raw[0] if type(raw) is tuple else raw.get("path")


def exists(raw):
    return raw[1] if type(raw) is tuple else raw.get("exists", True)


def recorded_times(entries):
    for row in stored(entries):
        if type(row) is tuple:
            keys, values = row[-2:]
            value = values[keys.index("time")] if "time" in keys else None
        elif isinstance(row, dict):
            value = row.get("time")
        else:
            continue
        yield float(value or 0.0)


def children(raw):
    return () if type(raw) is tuple else stored(raw.get("covered", ()))


def records(entries):
    for raw in stored(entries):
        yield raw
        yield from children(raw)


class Rows(Sequence):
    """Gone and covered rows are scalar tuples. Keep live roots as dicts for identity-based updates."""

    def __init__(self, raw):
        self.raw = raw

    def __len__(self):
        return len(self.raw)

    def __eq__(self, other):
        if not isinstance(other, (Rows, list)):
            return NotImplemented
        return self is other or len(self) == len(other) and all(a == b for a, b in zip(self, other))

    def __iter__(self):
        return map(read, self.raw)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return list(map(read, self.raw[i]))
        return read(self.raw[i])

    def __setitem__(self, i, value):
        self.raw[i] = value

    def __delitem__(self, i):
        del self.raw[i]

    def append(self, row):
        self.raw.append(row)

    def insert(self, i, row):
        self.raw.insert(i, row)


def copy_entries(entries):
    return Rows(entries.raw.copy()) if isinstance(entries, Rows) else list(entries)


def compress(entries, may_ask):
    shapes = {}
    decisions = {}

    def pack(row):
        ask = may_ask(row)
        keys = tuple(row)
        decision = row.get("decision")
        if type(decision) is dict:
            key = id(decision)
            if key not in decisions:
                decisions[key] = tuple(decision), tuple(decision.values())
            row = {**row, "decision": decisions[key]}
        return (*ownership(row), ask, shapes.setdefault(keys, keys), tuple(row.values()))

    for i, row in enumerate(entries):
        if not row.get("exists", True):
            entries[i] = pack(row)
        elif children := row.get("covered"):
            row["covered"] = Rows([pack(child) for child in children])
    return Rows(entries)


class RowMap(MutableMapping):
    def __init__(self, rows):
        self.rows = rows

    def __getitem__(self, path):
        return read(self.rows[path])

    def __setitem__(self, path, row):
        self.rows[path] = row

    def __delitem__(self, path):
        del self.rows[path]

    def __iter__(self):
        return iter(self.rows)

    def __len__(self):
        return len(self.rows)

    def __contains__(self, path):
        return path in self.rows


def open_by(entries, may_ask):
    top = {}
    traces = {}
    for i, row in enumerate(stored(entries)):
        if isinstance(row, dict) and may_ask(row):
            top.setdefault(str(row.get("by") or ""), []).append(i)
    for raw in records(entries):
        if type(raw) is tuple:
            if raw[3] == "trace" and raw[6]:
                traces.setdefault(str(raw[2] or ""), []).append(raw)
        elif raw.get("source") == "trace" and may_ask(raw):
            traces.setdefault(str(raw.get("by") or ""), []).append(raw)
    return {"top": top, "traces": {k: Rows(v) for k, v in traces.items()}}


class LiveByCreator:
    def __init__(self, entries):
        self._entries = entries
        self._lock = threading.Lock()
        self._cache = {}

    def matching(self, mine, *, top=False):
        with self._lock:
            if top not in self._cache:
                live, groups = [], {}
                for raw in stored(self._entries) if top else records(self._entries):
                    if not exists(raw):
                        continue
                    by = raw[2] if type(raw) is tuple else raw.get("by")
                    groups.setdefault(str(by or ""), []).append(len(live))
                    live.append(raw)
                self._cache[top] = live, groups
            live, groups = self._cache[top]
        picked = [positions for by, positions in groups.items() if mine({"by": by})]
        if len(picked) == len(groups):
            return iter(live)
        order = picked[0] if len(picked) == 1 else sorted(chain.from_iterable(picked))
        return map(live.__getitem__, order)


def lane_traces(rows, valid_path):
    return Rows([raw for raw in rows if (raw[3] if type(raw) is tuple else raw.get("source")) == "trace"
                 and valid_path(path_of(raw))])


def lane_paths(rows, *, valid_path, traces=None):
    for raw in rows:
        path = path_of(raw)
        if traces is not None and (raw[3] if type(raw) is tuple else raw.get("source")) == "trace" and valid_path(path):
            traces.append(raw)
        yield path

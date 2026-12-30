"""In-memory representation of proven Leftovers snapshots, independent of their wire format.

A cold record is an exact tuple of ownership fields, gate eligibility, keys and values.
Unlike dicts, tuples of scalars leave CPython's cyclic GC after collection. Live top-level
rows stay dicts: callers use their identity across revisions to detect changed files.
"""
import threading
from bisect import bisect_right
from collections.abc import MutableMapping, Sequence
from itertools import accumulate, chain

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


class _Span(Sequence):
    __slots__ = ("base", "indices")

    def __init__(self, base, indices):
        self.base = base
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __iter__(self):
        return map(self.base.__getitem__, self.indices)

    def __getitem__(self, i):
        at = self.indices[i]
        if isinstance(at, range):
            return _Span(self.base, at)
        return self.base[at]


class _Covered(Sequence):
    __slots__ = ("ends", "last_length", "parts")
    _FANOUT = 32

    def __init__(self, parts):
        self.parts = parts
        self.ends = tuple(accumulate(map(len, parts)))
        self.last_length = self._end_length(parts[-1])

    @staticmethod
    def _end_length(part):
        return part.last_length if isinstance(part, _Covered) else len(path_of(part[-1]))

    def __len__(self):
        return self.ends[-1]

    def __iter__(self):
        return chain.from_iterable(self.parts)

    def copy(self):
        return list(self)

    def _locate(self, i):
        part = bisect_right(self.ends, i)
        return part, i - (self.ends[part - 1] if part else 0)

    def __getitem__(self, i):
        if isinstance(i, slice):
            start, stop, step = i.indices(len(self))
            if step != 1:
                return [self[j] for j in range(start, stop, step)]
            part, at = self._locate(start)
            out = []
            while start < stop:
                end = min(stop, self.ends[part])
                out.extend(self.parts[part][at:at + end - start])
                start, at, part = end, 0, part + 1
            return out
        part, at = self._locate(range(len(self))[i])
        return self.parts[part][at]

    def inserted(self, length, row):
        part = bisect_right(self.parts, length, hi=len(self.parts) - 1, key=self._end_length)
        target = self.parts[part]
        if isinstance(target, _Covered):
            replacement = target.inserted(length, row)
        else:
            at = bisect_right(target, length, key=lambda child: len(path_of(child)))
            replacement = tuple(p for p in (target[:at], (row,), target[at:]) if p)
        parts = self.parts[:part] + replacement + self.parts[part + 1:]
        if len(parts) <= self._FANOUT:
            return (_Covered(parts),)
        mid = len(parts) // 2
        return _Covered(parts[:mid]), _Covered(parts[mid:])


def cover(entries, row):
    raw = stored(entries)
    if not raw:
        return Rows(_Covered(((row,),)))
    if not isinstance(raw, _Covered):
        raw = _Covered((_Span(raw, range(len(raw))),))
    parts = raw.inserted(len(row["path"]), row)
    return Rows(parts[0] if len(parts) == 1 else _Covered(parts))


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

"""Legacy created-paths base encoding and atomic replacement."""

from __future__ import annotations

import contextlib
import json
import os
import posixpath
import threading
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from tools.created_paths import packed

_BATCH_ROWS = 128
_JSON_OPTIONS = {"ensure_ascii": False, "separators": (",", ":")}


def decode_record(raw: str | bytes):
    """Pool repeated strings and copy-on-write decisions within a large read."""
    if len(raw) < 1 << 20:
        return json.loads(raw)
    strings = {}
    decisions = {}

    def share(row):
        if "path" not in row:
            return row
        for field in ("by", "command", "tool", "source", "deleted_by"):
            value = row.get(field)
            if type(value) is str:
                if len(strings) >= 65536:
                    strings.clear()
                row[field] = strings.setdefault(value, value)
        decision = row.get("decision")
        if type(decision) is dict and not any(type(v) in (dict, list) for v in decision.values()):
            if len(decisions) >= 32768:
                decisions.clear()
            row["decision"] = decisions.setdefault(repr(decision), decision)
        return row

    return json.loads(raw, object_hook=share)


def unpack_covered(data: dict, valid_path: Callable[[object], bool]) -> None:
    for entry in data["entries"]:
        if not isinstance(entry, dict) or "covered" not in entry:
            continue
        children = entry.pop("covered")
        if not isinstance(children, list) or not valid_path(entry.get("path")):
            continue
        prefix = entry["path"].rstrip("/") + "/"
        entry["covered"] = [{**child, "path": prefix + p} for child in children if isinstance(child, dict)
                            and isinstance(p := child.get("path"), str) and p and not posixpath.isabs(p)
                            and posixpath.normpath(p) == p and p not in (".", "..") and not p.startswith("../")]
        if entry["covered"]:
            entry["exact"] = True


def _relative_children(rows: list[dict], prefix: int) -> list[dict]:
    return [{**child, "path": child["path"][prefix:]} for child in rows]


def _object_chunks(data: dict, stream_key: str, stream: Iterable[str]) -> Iterator[str]:
    """Stream metadata too, preserving the legacy ordering of fields."""
    encoder = json.JSONEncoder(**_JSON_OPTIONS)
    yield "{"
    for i, (key, value) in enumerate(data.items()):
        yield ("," if i else "") + encoder.encode(key) + ":"
        if key == stream_key:
            yield from stream
        else:
            yield from encoder.iterencode(value)
    yield "}"


def _covered_chunks(covered: list[dict], prefix: int) -> Iterator[str]:
    yield "["
    for start in range(0, len(covered), _BATCH_ROWS):
        group = _relative_children(covered[start:start + _BATCH_ROWS], prefix)
        yield ("," if start else "") + json.dumps(group, **_JSON_OPTIONS)[1:-1]
    yield "]"


def _entry_chunks(entries: list[dict]) -> Iterator[str]:
    """Bound each C encode by row count, including children of large covered directories."""
    yield "["
    batch: list[dict] = []
    rows = 0
    sep = ""
    for entry in entries:
        covered = entry.get("covered")
        weight = 1 + (len(covered) if covered else 0)
        if batch and rows + weight > _BATCH_ROWS:
            yield sep + json.dumps(batch, **_JSON_OPTIONS)[1:-1]
            batch.clear()
            rows = 0
            sep = ","
        if not covered:
            batch.append(entry)
            rows += 1
            continue
        prefix = len(entry["path"].rstrip("/")) + 1
        if weight <= _BATCH_ROWS:
            batch.append({**entry, "exact": False, "covered": _relative_children(covered, prefix)})
            rows += weight
        else:
            yield sep
            yield from _object_chunks({**entry, "exact": False}, "covered", _covered_chunks(covered, prefix))
            sep = ","
    if batch:
        yield sep + json.dumps(batch, **_JSON_OPTIONS)[1:-1]
    yield "]"


def _encode_metadata(data):
    return ''.join(json.JSONEncoder(**_JSON_OPTIONS).iterencode(data)).encode()


def replace_base(path: Path, data: dict, entries: list[dict], token: str, journal_fd: int, *, proof=None) -> None:
    """Commit the replacement base before discarding the journal; the new token fences old lines."""
    tmp = path.with_name(path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
    if os.fstat(journal_fd).st_size:
        os.fsync(journal_fd)
    try:
        record = {**data, "entries": entries, "log": token}
        if proof is not None:
            del record["entries"]
            chunks = packed.chunks(record, entries, proof, _encode_metadata)
        else:
            chunks = (piece.encode() for piece in _object_chunks(record, "entries", _entry_chunks(entries)))
        with open(tmp, "wb") as f:
            f.writelines(chunks)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise
    sync_parent(path)
    os.ftruncate(journal_fd, 0)


def sync_parent(path: Path) -> None:
    dir_fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)

"""Disposable, read-only listing projections. Never a source of ownership or deletion records."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
from pathlib import Path

_VERSION = 1
_MIN_BYTES = 1 << 20
_MAX_BYTES = 32 << 20


def _identity(path: Path):
    st = path.stat()
    return st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def generation(path: Path, journal: Path):
    try:
        base = _identity(path)
        try:
            log = _identity(journal)
        except FileNotFoundError:
            log = None
        return str(path), base, log
    except OSError:
        return None


def eligible(stamp):
    return stamp is not None and stamp[1][1] + (stamp[2][1] if stamp[2] else 0) >= _MIN_BYTES


def _digest(key, stamp, mounts, payload):
    header = json.dumps([_VERSION, key, stamp, sorted(mounts)]).encode()
    digest = hashlib.sha256(header)
    digest.update(payload)
    return digest.digest()


def read(path, key, stamp, mounts):
    try:
        with path.with_suffix('.listing').open('rb') as stream:
            digest = stream.read(32)
            payload = stream.read(_MAX_BYTES + 1)
        if len(payload) <= _MAX_BYTES and digest == _digest(key, stamp, mounts, payload):
            return json.loads(payload, object_hook=lambda row: row)
    except (OSError, ValueError, RecursionError):
        pass
    return None


def write(path, key, stamp, mounts, listing):
    try:
        encode = json.JSONEncoder(default=dict, separators=(',', ':')).encode
        payload = bytearray(b'{"names":')
        payload.extend(encode(listing['names']).encode())
        payload.extend(b',"entries":[')
        entries = listing['entries']
        for start in range(0, len(entries), 128):
            if start:
                payload.extend(b',')
            payload.extend(encode(entries[start:start + 128])[1:-1].encode())
            if len(payload) >= _MAX_BYTES:
                return
        payload.extend(b']}')
        if len(payload) > _MAX_BYTES or len(payload) >= stamp[1][1]:
            return
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            try:
                stream.write(_digest(key, stamp, mounts, payload))
                stream.write(payload)
                stream.close()
                os.replace(stream.name, path.with_suffix('.listing'))
            finally:
                with contextlib.suppress(OSError):
                    os.unlink(stream.name)
    except (OSError, TypeError, ValueError, RecursionError):
        pass

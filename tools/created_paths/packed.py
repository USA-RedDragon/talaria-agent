"""Indexed, immutable pages of canonical Leftovers rows.

Enable writes only once every overlapping and rollback image can read them.
"""
from __future__ import annotations

import bisect
import json
import struct
import threading
import zlib
from collections.abc import Iterator, Sequence
from itertools import chain

try:
    from compression import zstd
except ImportError:
    zstd = None

MAGIC = b'\x89LFT'
_VERSION = b'\x01'
_TRAILER = struct.Struct('<II')
_PAGE_ROWS = 4096
_MIN_ROWS = 50_000
LEGACY_BYTES = 32 << 20
WRITE_PACKED = False


class InvalidBase(OSError):
    pass


def should_convert(path, legacy):
    if not legacy and (not WRITE_PACKED or zstd is None or path.stat().st_size < LEGACY_BYTES):
        return False
    with path.open('rb') as f:
        header = f.read(len(MAGIC))
        if not header or len(header) < len(MAGIC) and MAGIC.startswith(header):
            raise InvalidBase('truncated Leftovers base')
        return (header == MAGIC) == legacy


def large(entries):
    if not WRITE_PACKED or zstd is None:
        return False
    if isinstance(entries, Entries):
        return True
    count = len(entries)
    if count < _MIN_ROWS:
        for row in entries:
            count += len(row.get('covered') or ())
            if count >= _MIN_ROWS:
                break
    return count >= _MIN_ROWS


def _pages(entries):
    page = []
    weight = 0
    for row in entries:
        size = 1 + len(row.get('covered') or ())
        if page and weight + size > _PAGE_ROWS:
            yield page
            page, weight = [], 0
        page.append(row)
        weight += size
    if page:
        yield page


def _encode(page):
    encode = json.JSONEncoder(ensure_ascii=False, separators=(',', ':')).encode
    templates = {}
    paths, sizes, ids, groups = [], [], [], []
    for root in page:
        children = root.get('covered', ())
        if children:
            groups.append((len(paths), len(children)))
        for entry in chain((root,), children):
            fields = entry.copy()
            fields.pop('covered', None)
            paths.append(fields.pop('path'))
            sizes.append(fields.pop('size'))
            key = encode(fields)
            ids.append(templates.setdefault(key, len(templates)))
    raw = '[[' + ','.join(templates) + '],'
    for column in (paths, sizes, ids):
        raw += '[' + ','.join(encode(column[i:i+512])[1:-1] for i in range(0, len(column), 512)) + '],'
    return zstd.compress((raw + encode(groups) + ']').encode(), level=3)


def _blocks(page):
    if len(page) == 1 and len(page[0].get('covered', ())) >= _PAGE_ROWS:
        parent = page[0].copy()
        children = parent.pop('covered')
        yield _encode([parent])
        for i in range(0, len(children), _PAGE_ROWS):
            yield _encode(children[i:i + _PAGE_ROWS])
    else:
        yield _encode(page)


def chunks(meta, entries, proof, encode_meta):
    index = []
    header = MAGIC + _VERSION
    yield header
    crc = zlib.crc32(header)
    pages = entries.blocks if isinstance(entries, Entries) else ((len(page), _blocks(page)) for page in _pages(entries))
    for count, blocks in pages:
        sizes = []
        for body in blocks:
            crc = zlib.crc32(body, crc)
            sizes.append(len(body))
            yield body
        index.append((count, sizes))
    directory = zstd.compress(encode_meta(dict(meta=meta, proof=proof, index=index)), level=3)
    yield directory
    yield _TRAILER.pack(len(directory), zlib.crc32(directory, crc))


def _decode(body, decode):
    templates, paths, sizes, ids, groups = decode(zstd.decompress(body))
    rows = [{**templates[i], 'path': path, 'size': size} for i, path, size in zip(ids, paths, sizes, strict=True)]
    if not groups:
        return rows
    out = []
    start = 0
    for root, count in groups:
        out.extend(rows[start:root + 1])
        start = root + 1 + count
        rows[root]['covered'] = rows[root + 1:start]
    out.extend(rows[start:])
    return out


class Entries(Sequence):
    def __init__(self, raw, index, end, proof, decode):
        self.proof = proof
        self._decode = decode
        self._lock = threading.Lock()
        self.blocks = []
        self._pages = []
        self._ends = []
        pos = len(MAGIC) + len(_VERSION)
        total = 0
        for count, sizes in index:
            if count <= 0 or not sizes or len(sizes) > 1 and count != 1:
                raise InvalidBase('invalid Leftovers page directory')
            blocks = []
            for size in sizes:
                if size <= 0 or pos + size > end:
                    raise InvalidBase('invalid Leftovers block size')
                blocks.append(raw[pos:pos + size])
                pos += size
            self.blocks.append((count, blocks))
            self._pages.append(None)
            total += count
            self._ends.append(total)
        if pos != end:
            raise InvalidBase('incomplete Leftovers page directory')

    def _page(self, i):
        with self._lock:
            page = self._pages[i]
            if page is None:
                count, blocks = self.blocks[i]
                page = _decode(blocks[0], self._decode)
                if len(page) != count:
                    raise InvalidBase('invalid Leftovers page length')
                if len(blocks) > 1:
                    page[0]['covered'] = [row for block in blocks[1:] for row in _decode(block, self._decode)]
                self._pages[i] = page
            return page

    def __len__(self):
        return self._ends[-1] if self._ends else 0

    def __iter__(self) -> Iterator[dict]:
        for i in range(len(self._pages)):
            yield from self._page(i)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        i = bisect.bisect_right(self._ends, index)
        return self._page(i)[index - (self._ends[i - 1] if i else 0)]


def read(raw, decode):
    if zstd is None or not raw.startswith(MAGIC + _VERSION):
        raise InvalidBase('unsupported Leftovers format; restore with the matching gateway version')
    try:
        size, crc = _TRAILER.unpack_from(raw, -_TRAILER.size)
        content = memoryview(raw)[:-_TRAILER.size]
        if not size or zlib.crc32(content) != crc:
            raise InvalidBase('damaged Leftovers base')
        directory = decode(zstd.decompress(content[-size:]))
        entries = Entries(raw, directory['index'], len(content) - size, directory['proof'], decode)
        return {**directory['meta'], 'entries': entries}
    except Exception as exc:
        raise InvalidBase('cannot read Leftovers base') from exc

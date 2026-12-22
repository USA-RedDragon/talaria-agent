from __future__ import annotations

import mimetypes
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from blob_storage import BlobInfo, Filesystem, Storage, storage_for_home
from hermes_constants import PROFILE_ID_RE, get_hermes_home, profile_name_for_home

_SEEN = re.compile(r"seen_images/([a-f0-9]{2})/([a-f0-9]{64})\.(img|thumb|json)")
_STAGED = re.compile(r"uploads/web-[a-f0-9]{16}-[^/]+")
_NATIVE = re.compile(r"(?:cache/documents|document_cache)/native-inputs/[a-f0-9]{64}/[^/]+")
_NATIVE_PREFIX = "cache/documents/native-inputs/"
_OLD_NATIVE_PREFIX = "document_cache/native-inputs/"
_PICKED_IMAGES = ("cache/images/dashboard_", "image_cache/dashboard_", "cache/images/upload_",
                  "image_cache/upload_", "images/upload_", "images/pdf_p", "images/clip_")
_AVATARS = frozenset({"assets/avatar.png", "assets/avatar.jpg", "assets/avatar.webp"})
_ARCHIVED_BOARD = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}-[0-9]+(?:-[1-9][0-9]*)?")
_COPY_CHUNK = 1024 * 1024


@dataclass(frozen=True)
class MigrationResult:
    blobs: int
    size: int
    copied: int
    existing: int


def _eligible(key: str, prefix: str) -> bool:
    if prefix == "seen_images/":
        match = _SEEN.fullmatch(key)
        return match is not None and match[1] == match[2][:2]
    if prefix == "uploads/":
        return _STAGED.fullmatch(key) is not None
    if prefix == "assets/avatar":
        return key in _AVATARS
    if prefix == "pets/":
        from agent.pet.store import is_pet_asset

        return is_pet_asset(key)
    if prefix.startswith("kanban/"):
        return key[len(prefix):].count("/") == 1
    if prefix == "attachments/" or prefix in _PICKED_IMAGES:
        return "/" not in key[len(prefix):]
    return _NATIVE.fullmatch(key) is not None


def _kanban_prefixes(source: Filesystem) -> Iterator[str]:
    if profile_name_for_home(source.root) not in {None, "default"}:
        return
    yield "kanban/attachments/"
    for parent, slug in (("kanban/boards", PROFILE_ID_RE), ("kanban/boards/_archived", _ARCHIVED_BOARD)):
        directory = source.local_path(parent)
        if directory.is_dir():
            for board in sorted(directory.iterdir()):
                if not board.is_symlink() and slug.fullmatch(board.name) and board.is_dir():
                    yield f"{parent}/{board.name}/attachments/"


def _source_objects(source: Filesystem) -> Iterator[tuple[BlobInfo, str]]:
    from persistence_assembly import legacy_attachment_keys

    for local, target in legacy_attachment_keys(source.root):
        yield source.stat(local), target
    prefixes = ("seen_images/", "uploads/", "attachments/", _NATIVE_PREFIX, _OLD_NATIVE_PREFIX,
                *_PICKED_IMAGES, "assets/avatar", "pets/", *_kanban_prefixes(source))
    for prefix in prefixes:
        cursor = None
        while True:
            page = source.list(prefix, cursor=cursor)
            for item in page.items:
                if _eligible(item.key, prefix):
                    key = _NATIVE_PREFIX + item.key.removeprefix(prefix) if prefix == _OLD_NATIVE_PREFIX else item.key
                    yield item, key
            cursor = page.cursor
            if cursor is None:
                break


def _content_type(key: str, stream: BinaryIO) -> str:
    if key.startswith("seen_images/"):
        if key.endswith(".thumb"):
            return "image/jpeg"
        if key.endswith(".img"):
            from tools.seen_images import _sniff

            detected = _sniff(stream.read(16))
            stream.seek(0)
            return detected or "application/octet-stream"
    return mimetypes.guess_type(key)[0] or "application/octet-stream"


def _check_existing(source: Filesystem, item: BlobInfo, destination: Storage, key: str) -> None:
    if destination.stat(key).size != item.size:
        raise ValueError(f"destination differs from source for blob {key!r}")
    with source.get(item.key) as original, destination.get(key) as uploaded:
        while True:
            chunk = original.read(_COPY_CHUNK)
            if chunk != uploaded.read(len(chunk) or 1):
                raise ValueError(f"destination differs from source for blob {key!r}")
            if not chunk:
                break


def migrate_blobs(home: Path, destination: Storage | None, *, dry_run: bool = False) -> MigrationResult:
    if destination is None and not dry_run:
        raise ValueError("missing blob migration destination")
    source = Filesystem(home)
    blobs = size = copied = existing = 0
    for info, key in _source_objects(source):
        blobs += 1
        size += info.size
        if dry_run:
            continue
        if not destination.exists(key):
            try:
                with source.get(info.key) as stream:
                    destination.put(key, stream, content_type=_content_type(key, stream), if_absent=True)
            except FileExistsError:
                pass
            else:
                copied += 1
                continue
        _check_existing(source, info, destination, key)
        existing += 1
    return MigrationResult(blobs, size, copied, existing)


def cmd_migrate_blobs(args) -> None:
    home = get_hermes_home()
    try:
        destination = None if args.dry_run else storage_for_home(home)
        if destination is not None and destination.local_path("seen_images") is not None:
            raise ValueError("set blob_storage.driver to s3 to apply the migration")
        report = migrate_blobs(home, destination, dry_run=args.dry_run)
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"Blob migration failed: {exc}") from exc
    if args.dry_run:
        print(f"Dry run: {report.blobs} blob(s), {report.size} byte(s) eligible; no writes performed.")
    else:
        print(f"Blob migration: {report.copied} copied, {report.existing} already identical; "
              f"{report.size} byte(s) total.")

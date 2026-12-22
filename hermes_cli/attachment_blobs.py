"""Filesystem views of profile attachment blobs for consumers that require paths.

Callers select a live, authorized profile and allowed directories before doing I/O.
Only the known flat attachment namespaces can be restored by path.
"""
from __future__ import annotations

import os
import re
import stat
from contextlib import suppress
from pathlib import Path

from blob_storage import Filesystem, Storage
from hermes_constants import assert_named_profile_home_live

_IMAGE_NAME = re.compile(
    r"(?:upload_[0-9A-Za-z_-]+|pdf_p[0-9]+_[0-9A-Za-z_-]+|clip_[0-9A-Za-z_-]+|"
    r"dashboard_[0-9]{8}_[0-9]{6}_[a-f0-9]{8}_[A-Za-z0-9_.-]+)"
    r"\.(?:png|jpe?g|gif|webp|bmp|tiff?|svg|ico)", re.IGNORECASE,
)
_IMAGE_DIRS = {"images", "cache/images", "image_cache"}


def storage_for_home(home: Path) -> Storage:
    # Keep driver/config loading out of the web and TUI import paths.
    from blob_storage import storage_for_home as configured_storage

    return configured_storage(home)


def put_attachment(home: Path, store: Storage, key: str, data, *, content_type: str) -> None:
    """Publish a new key, rolling it back if a concurrent profile deletion won."""
    assert_named_profile_home_live(home)
    store.put(key, data, content_type=content_type, if_absent=True)
    try:
        assert_named_profile_home_live(home)
    except FileNotFoundError:
        with suppress(OSError):
            store.delete(key)
        raise


def attachment_blob_key(home: Path, path: Path | str, *, allowed_dirs: tuple[str, ...]) -> str | None:
    """Match a lexical attachment name; aliases to other profile paths are not candidates."""
    from agent.file_safety import is_nt_namespace_path

    if is_nt_namespace_path(str(path)):
        return None
    path = Path(path)
    if not path.is_absolute() or not path.name or any(c in path.name for c in ("\\", ":", "\x00")):
        return None
    if path.name.rstrip(" .") != path.name or (os.name == "nt" and path.is_reserved()):
        return None
    canonical = None
    for directory in allowed_dirs:
        if path.parent.name != Path(directory).name:
            continue
        if path.parent != home / directory:
            if canonical is None:
                canonical = home.resolve()
            if path.parent != canonical / directory:
                continue
        if directory in _IMAGE_DIRS:
            if not _IMAGE_NAME.fullmatch(path.name):
                continue
        elif directory == "uploads":
            if not path.name.startswith("web-"):
                continue
        elif directory != "attachments":
            continue
        return f"{directory}/{path.name}"
    return None


class _LimitedReader:
    def __init__(self, stream, limit: int):
        self.stream = stream
        self.remaining = limit

    def read(self, size: int) -> bytes:
        chunk = self.stream.read(min(size, self.remaining + 1))
        self.remaining -= len(chunk)
        if self.remaining < 0:
            raise ValueError("attachment exceeds the size limit")
        return chunk


def materialize_attachment(
    home: Path, path: Path | str, *, allowed_dirs: tuple[str, ...], max_bytes: int | None = None,
    store: Storage | None = None,
) -> Path | None:
    """Return a checked local view, None for a non-candidate, or raise if a blob is missing.

    Existing regular files (including pre-migration files) keep their local path. A cache miss
    publishes a 0600 file atomically, never overwriting another materializer or a local edit.
    """
    key = attachment_blob_key(home, path, allowed_dirs=allowed_dirs)
    if key is None:
        return None
    assert_named_profile_home_live(home)
    local = Filesystem(home.resolve())
    target = local.local_path(key)  # rejects symlinks / junctions within the profile
    try:
        info = target.lstat()
    except FileNotFoundError:
        if store is None:
            store = storage_for_home(home)
        metadata = store.stat(key)
        if max_bytes is not None and metadata.size > max_bytes:
            raise ValueError("attachment exceeds the size limit")
        with store.get(key) as stream:
            try:
                local.put(key, _LimitedReader(stream, metadata.size), if_absent=True)
            except FileExistsError:
                pass  # another worker published it while we fetched
        assert_named_profile_home_live(home)
        info = local.local_path(key).lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("attachment is no longer a regular file")
    if max_bytes is not None and info.st_size > max_bytes:
        raise ValueError("attachment exceeds the size limit")
    return target

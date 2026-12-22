"""A kept copy of every image Hermes loads for the model.

A client that draws a tool card (the Talaria hub, a desktop app) must be able to show the image the model
saw even when the file it came from is gone, outside the chat's folder, on another machine, or only a
subagent's. So when a tool result carries image content, ``collect`` stores exactly those bytes here,
content-addressed by sha256, and returns the ids to record in the tool row's ``display_metadata``
(``seen_images``). ``GET /api/seen-images/<id>`` serves a copy to an authenticated caller.

Blob keys: ``seen_images/<id[:2]>/<id>.img`` (full image), ``<id>.thumb`` (bounded JPEG) and ``<id>.json``
(mime, sizes). The default filesystem backend keeps these keys at their original paths under ``$HERMES_HOME``.
Copies are kept ``RETENTION_DAYS`` after their last write or read (age refreshed at most once per day) and
at most ``MAX_TOTAL_BYTES`` in all, oldest first. ``HERMES_SEEN_IMAGES_RETENTION_DAYS`` and
``HERMES_SEEN_IMAGES_MAX_BYTES`` override both.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import logging
import os
import re
import threading
import time
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from blob_storage import BlobInfo, Storage

logger = logging.getLogger(__name__)

DIR_NAME = "seen_images"
ID_RE = re.compile(r"[0-9a-f]{64}")
_KEY_RE = re.compile(rf"{DIR_NAME}/([0-9a-f]{{2}})/({ID_RE.pattern})\.(img|thumb|json)")
MIME_TYPES = ("image/png", "image/jpeg", "image/gif", "image/webp")
MAX_IMAGE_BYTES = 24 * 1024 * 1024
MAX_PER_RESULT = 8
THUMB_EDGE = 640
THUMB_BYTES = 96 * 1024
RETENTION_DAYS = 400
MAX_TOTAL_BYTES = 4 * 1024 ** 3
_PRUNE_EVERY_S = 3600
_TOUCH_EVERY_S = 86400

_DATA_URL = re.compile(r"data:(image/[a-z0-9.+-]+);base64,([A-Za-z0-9+/=\s]+)", re.IGNORECASE)
_prune_lock = threading.Lock()
_last_prune = 0.0


def _env_number(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, ""))
    except ValueError:
        return default
    return value if value > 0 else default


def _storage() -> Storage:
    from blob_storage import storage_for_home

    return storage_for_home()


def _keys(image_id: str) -> tuple[str, str, str]:
    stem = f"{DIR_NAME}/{image_id[:2]}/{image_id}"
    return f"{stem}.img", f"{stem}.thumb", f"{stem}.json"


def _read_bytes(storage: Storage, key: str) -> bytes:
    with storage.get(key) as handle:
        return handle.read()


def _sniff(data: bytes) -> Optional[str]:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def _thumb(data: bytes) -> tuple[Optional[bytes], int, int]:
    """(JPEG thumbnail or None, width, height) of the image; None when it is small already or Pillow cannot
    read it."""
    try:
        from PIL import Image
    except Exception:
        return None, 0, 0
    try:
        with Image.open(BytesIO(data)) as im:
            width, height = im.size
            if max(width, height) <= THUMB_EDGE and len(data) <= THUMB_BYTES:
                return None, width, height
            im.seek(0)
            im = im.convert("RGBA") if im.mode in ("P", "LA", "RGBA") else im.convert("RGB")
            if im.mode == "RGBA":
                from PIL import Image as _I

                bg = _I.new("RGB", im.size, (255, 255, 255))
                bg.paste(im, mask=im.getchannel("A"))
                im = bg
            im.thumbnail((THUMB_EDGE, THUMB_EDGE))
            for quality in (82, 70, 58, 46, 34):
                out = BytesIO()
                im.save(out, "JPEG", quality=quality, optimize=True)
                if out.tell() <= THUMB_BYTES:
                    break
            return out.getvalue(), width, height
    except Exception as exc:
        logger.debug("seen_images: no thumbnail: %s", exc)
        return None, 0, 0


def store(data: bytes, mime: Optional[str] = None) -> Optional[dict]:
    """Keep *data* (the image bytes the model got) and return its record, or None when it is not an image
    or too large. Storing the same bytes again only refreshes its age."""
    if not data or len(data) > MAX_IMAGE_BYTES:
        return None
    kind = _sniff(data)  # the bytes decide the type, never a declared one
    if kind is None:
        return None
    image_id = hashlib.sha256(data).hexdigest()
    storage = _storage()
    full, thumb, meta = _keys(image_id)
    record = None
    try:
        raw_record = _read_bytes(storage, meta)
        record = json.loads(raw_record)
    except (FileNotFoundError, ValueError):
        pass
    if isinstance(record, dict) and record.get("id") == image_id and storage.exists(full):
        _refresh_metadata(storage, meta, raw_record)
    else:
        small, width, height = _thumb(data)
        record = {"id": image_id, "mime": kind, "bytes": len(data), "w": width, "h": height,
                  "thumb": small is not None}
        storage.put(full, data, content_type=kind)
        if small is not None:
            storage.put(thumb, small, content_type="image/jpeg")
            record["thumb_bytes"] = len(small)
        storage.put(meta, json.dumps(record).encode(), content_type="application/json")
    _maybe_prune(storage)
    return {k: record[k] for k in ("id", "mime", "bytes", "w", "h", "thumb") if k in record}


def _refresh_metadata(storage: Storage, key: str, data: Optional[bytes] = None) -> None:
    """Refresh the small retention marker, not the immutable image payloads."""
    try:
        if time.time() - storage.stat(key).mtime > _TOUCH_EVERY_S:
            storage.put(key, _read_bytes(storage, key) if data is None else data,
                        content_type="application/json")
    except FileNotFoundError:
        pass
    except Exception as exc:
        logger.debug("seen_images: retention refresh failed: %s", exc)


def _data_url_bytes(url: Any) -> Optional[tuple[bytes, str]]:
    if not isinstance(url, str) or not url.startswith("data:"):
        return None
    m = _DATA_URL.fullmatch(url.strip())
    if not m:
        return None
    try:
        return base64.b64decode(re.sub(r"\s+", "", m.group(2)), validate=False), m.group(1).lower()
    except (binascii.Error, ValueError):
        return None


def _part_images(part: Any):
    """The (bytes, mime) of one content part that carries an image inline."""
    if not isinstance(part, dict):
        return
    kind = part.get("type")
    if kind in ("image_url", "input_image"):
        v = part.get("image_url")
        got = _data_url_bytes(v.get("url") if isinstance(v, dict) else v)
        if got:
            yield got
    elif kind == "image":
        src = part.get("source")
        if isinstance(src, dict) and src.get("type") == "base64" and isinstance(src.get("data"), str):
            try:
                yield base64.b64decode(src["data"]), str(src.get("media_type") or "")
            except (binascii.Error, ValueError):
                pass


def collect(result: Any) -> list[dict]:
    """Store the images a tool result gives the model and return their records (at most MAX_PER_RESULT).

    Reads a multimodal envelope (``{"_multimodal": True, "content": [...]}``) or a bare content list, and the
    ``seen_images`` a tool put in its own JSON result when the image never reached the main model (the
    auxiliary-model path of vision_analyze). Never raises: a failure to keep a copy must not fail the call."""
    try:
        parts: Any = None
        if isinstance(result, dict):
            parts = result.get("content") if result.get("_multimodal") else None
        elif isinstance(result, list):
            parts = result
        elif isinstance(result, str) and result.lstrip().startswith("{") and "\"seen_images\"" in result[:200000]:
            data = json.loads(result)
            return clean(data.get("seen_images")) if isinstance(data, dict) else []
        out: list[dict] = []
        for part in parts if isinstance(parts, list) else ():
            for data, mime in _part_images(part):
                rec = store(data, mime)
                if rec and all(rec["id"] != o["id"] for o in out):
                    out.append(rec)
                if len(out) >= MAX_PER_RESULT:
                    return out
        return out
    except Exception as exc:
        logger.warning("seen_images: could not keep a copy: %s", exc)
        return []


def collect_files(paths: Any) -> list[dict]:
    """Store the images in the local files a text-mode user message names (the auxiliary vision model looked
    at them for the main model). Unreadable, blocked, oversized or non-image files are skipped; never raises."""
    out: list[dict] = []
    try:
        from agent.file_safety import raise_if_read_blocked

        for raw in paths if isinstance(paths, (list, tuple)) else ():
            try:
                path = Path(str(raw)).expanduser()
                if not path.is_file() or path.stat().st_size > MAX_IMAGE_BYTES:
                    continue
                raise_if_read_blocked(str(path))
                rec = store(path.read_bytes())
            except Exception:
                continue
            if rec and all(rec["id"] != o["id"] for o in out):
                out.append(rec)
            if len(out) >= MAX_PER_RESULT:
                break
    except Exception as exc:
        logger.warning("seen_images: could not keep a copy of an attachment: %s", exc)
    return out


def clean(records: Any) -> list[dict]:
    """The well-formed records of *records*, so metadata read back from a tool result is never trusted."""
    out: list[dict] = []
    for r in records if isinstance(records, list) else ():
        if isinstance(r, dict) and isinstance(r.get("id"), str) and ID_RE.fullmatch(r["id"]):
            out.append({"id": r["id"], "mime": r.get("mime") if r.get("mime") in MIME_TYPES else "image/png",
                        **{k: r[k] for k in ("bytes", "w", "h") if isinstance(r.get(k), int)},
                        "thumb": bool(r.get("thumb"))})
    return out[:MAX_PER_RESULT]


def read(image_id: str, size: str = "full") -> Optional[tuple[str, bytes]]:
    """(mime, bytes) of a kept copy: the thumbnail for size "thumb" when there is one, else the full image.
    None when the id is not a stored copy."""
    if not isinstance(image_id, str) or not ID_RE.fullmatch(image_id):
        return None
    storage = _storage()
    full, thumb, meta = _keys(image_id)
    try:
        if size == "thumb":
            try:
                data = _read_bytes(storage, thumb)
            except FileNotFoundError:
                pass
            else:
                _refresh_metadata(storage, meta)
                return "image/jpeg", data
        data = _read_bytes(storage, full)
    except FileNotFoundError:
        return None
    _refresh_metadata(storage, meta)
    return _sniff(data) or "image/png", data


def _maybe_prune(storage: Storage) -> None:
    global _last_prune
    now = time.time()
    if now - _last_prune < _PRUNE_EVERY_S or not _prune_lock.acquire(blocking=False):
        return
    try:
        if now - _last_prune < _PRUNE_EVERY_S:
            return
        _last_prune = now
        threading.Thread(target=_prune_safely, args=(storage,), daemon=True, name="seen-images-prune").start()
    finally:
        _prune_lock.release()


def _prune_safely(storage: Storage) -> None:
    try:
        _prune(storage)
    except Exception as exc:
        logger.debug("seen_images: prune failed: %s", exc)


def prune(now: Optional[float] = None) -> int:
    """Drop copies unused for RETENTION_DAYS, then the oldest until the total fits MAX_TOTAL_BYTES. Returns
    how many images it removed."""
    return _prune(_storage(), now)


def _prune(storage: Storage, now: Optional[float] = None) -> int:
    now = time.time() if now is None else now
    keep_s = _env_number("HERMES_SEEN_IMAGES_RETENTION_DAYS", RETENTION_DAYS) * 86400
    cap = int(_env_number("HERMES_SEEN_IMAGES_MAX_BYTES", MAX_TOTAL_BYTES))
    by_image: dict[str, dict[str, BlobInfo]] = {}
    cursor = None
    while True:
        page = storage.list(prefix=f"{DIR_NAME}/", cursor=cursor)
        for obj in page.items:
            match = _KEY_RE.fullmatch(obj.key)
            if match:
                shard, image_id, ext = match.groups()
                if shard == image_id[:2]:
                    by_image.setdefault(image_id, {})[ext] = obj
        cursor = page.cursor
        if cursor is None:
            break

    # The metadata is written last. Ignore unfinished writes and use the most recent
    # metadata/full-image time, including copies that predate blob storage.
    entries = [
        (max(obj.mtime for ext, obj in parts.items() if ext != "thumb"),
         sum(obj.size for obj in parts.values()), image_id)
        for image_id, parts in by_image.items() if "json" in parts
    ]
    removed, total = 0, sum(size for _, size, _ in entries)
    for last_used, size, image_id in sorted(entries):
        if now - last_used <= keep_s and total <= cap:
            break
        for key in _keys(image_id):
            storage.delete(key)
        total -= size
        removed += 1
    return removed

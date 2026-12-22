"""A kept copy of every image Hermes loads for the model.

A client that draws a tool card (the Talaria hub, a desktop app) must be able to show the image the model
saw even when the file it came from is gone, outside the chat's folder, on another machine, or only a
subagent's. So when a tool result carries image content, ``collect`` stores exactly those bytes here,
content-addressed by sha256, and returns the ids to record in the tool row's ``display_metadata``
(``seen_images``). ``GET /api/seen-images/<id>`` serves a copy to an authenticated caller.

Layout: ``$HERMES_HOME/seen_images/<id[:2]>/<id>.img`` (the full image), ``<id>.thumb`` (a JPEG of at most
``THUMB_EDGE`` px and ``THUMB_BYTES``) and ``<id>.json`` (mime, sizes). Copies are kept ``RETENTION_DAYS``
days after the last write or read (longer than any chat is displayed for) and at most ``MAX_TOTAL_BYTES`` in
all, oldest first. ``HERMES_SEEN_IMAGES_RETENTION_DAYS`` and ``HERMES_SEEN_IMAGES_MAX_BYTES`` override both.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import logging
import os
import re
import stat
import threading
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

DIR_NAME = "seen_images"
ID_RE = re.compile(r"[0-9a-f]{64}")
_SHARD_RE = re.compile(r"[0-9a-f]{2}")
MIME_TYPES = ("image/png", "image/jpeg", "image/gif", "image/webp")
MAX_IMAGE_BYTES = 24 * 1024 * 1024
MAX_PER_RESULT = 8
THUMB_EDGE = 640
THUMB_BYTES = 96 * 1024
RETENTION_DAYS = 400
MAX_TOTAL_BYTES = 4 * 1024 ** 3
_PRUNE_EVERY_S = 3600
_PRUNE_RETRY_S = 60
_PRUNE_STAMP = ".pruned-v1"
_TOUCH_EVERY_S = 86400

_DATA_URL = re.compile(r"data:(image/[a-z0-9.+-]+);base64,([A-Za-z0-9+/=\s]+)", re.IGNORECASE)
_prune_lock = threading.Lock()
_last_prune = 0.0
_last_routed_prune: dict[Path, float] = {}


def _env_number(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, ""))
    except ValueError:
        return default
    return value if value > 0 else default


def root() -> Path:
    from hermes_constants import get_hermes_home

    return Path(get_hermes_home()) / DIR_NAME


def _paths(image_id: str, base: Optional[Path] = None) -> tuple[Path, Path, Path]:
    d = (base or root()) / image_id[:2]
    return d / f"{image_id}.img", d / f"{image_id}.thumb", d / f"{image_id}.json"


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


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    os.replace(tmp, path)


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
    base = root()
    full, thumb, meta = _paths(image_id, base)
    record = None
    try:
        if meta.is_file() and full.is_file():
            record = json.loads(meta.read_text())
            _touch(full, thumb, meta)
    except Exception:
        record = None
    if not isinstance(record, dict) or record.get("id") != image_id:
        small, width, height = _thumb(data)
        record = {"id": image_id, "mime": kind, "bytes": len(data), "w": width, "h": height,
                  "thumb": small is not None}
        _write(full, data)
        if small is not None:
            _write(thumb, small)
            record["thumb_bytes"] = len(small)
        _write(meta, json.dumps(record).encode())
    _maybe_prune(base)
    return {k: record[k] for k in ("id", "mime", "bytes", "w", "h", "thumb") if k in record}


def _touch(*paths: Path) -> None:
    now = time.time()
    for p in paths:
        try:
            if now - p.stat().st_mtime > _TOUCH_EVERY_S:
                os.utime(p, (now, now))
        except OSError:
            pass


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
    full, thumb, meta = _paths(image_id)
    try:
        if size == "thumb" and thumb.is_file():
            data = thumb.read_bytes()
            _touch(full, thumb, meta)
            return "image/jpeg", data
        data = full.read_bytes()
        mime = _sniff(data) or "image/png"
        _touch(full, thumb, meta)
        return mime, data
    except OSError:
        return None


def _set_last_prune(key: Optional[Path], when: float) -> None:
    global _last_prune
    if key is None:
        _last_prune = when
    else:
        _last_routed_prune[key] = when


def _prune_due(key: Optional[Path], now: float) -> bool:
    last = _last_prune if key is None else _last_routed_prune.get(key, 0.0)
    return not 0 <= now - last < _PRUNE_EVERY_S


def _maybe_prune(base: Path) -> None:
    from hermes_constants import get_hermes_home_override

    key = base if get_hermes_home_override() else None
    now = time.time()
    if not _prune_due(key, now) or not _prune_lock.acquire(blocking=False):
        return
    try:
        if not _prune_due(key, now):
            return
        _set_last_prune(key, now)
        threading.Thread(target=_prune_safely, args=(base, key), daemon=True, name="seen-images-prune").start()
    finally:
        _prune_lock.release()


def _prune_safely(base: Path, key: Optional[Path]) -> None:
    from pm.filesystem import lock_path

    last = time.time() - (_PRUNE_EVERY_S - _PRUNE_RETRY_S)
    try:
        fd = lock_path(base / ".prune.lock", timeout=0)
        if fd is None:
            return
        try:
            keep_s, cap = _prune_limits()
            stamp = base / _PRUNE_STAMP
            policy = repr((keep_s, cap)).encode("ascii")
            now = time.time()
            try:
                info = stamp.stat(follow_symlinks=False)
                if stat.S_ISREG(info.st_mode) and 0 <= now - info.st_mtime < _PRUNE_EVERY_S:
                    with stamp.open("rb") as handle:
                        if handle.read(len(policy) + 1) == policy:
                            last = info.st_mtime
                            return
            except OSError:
                pass
            _prune(base, now, keep_s, cap)
            last = time.time()
            _write(stamp, policy)
        finally:
            os.close(fd)
    except Exception as exc:
        logger.debug("seen_images: prune failed: %s", exc)
    finally:
        with _prune_lock:
            _set_last_prune(key, last)


def _prune_limits() -> tuple[float, int]:
    keep_s = _env_number("HERMES_SEEN_IMAGES_RETENTION_DAYS", RETENTION_DAYS) * 86400
    cap = int(_env_number("HERMES_SEEN_IMAGES_MAX_BYTES", MAX_TOTAL_BYTES))
    return keep_s, cap


def prune(now: Optional[float] = None) -> int:
    """Drop copies unused for RETENTION_DAYS, then the oldest until the total fits MAX_TOTAL_BYTES. Returns
    how many images it removed."""
    base = root()
    if not base.is_dir():
        return 0
    return _prune(base, time.time() if now is None else now, *_prune_limits())


def _prune(base: Path, now: float, keep_s: float, cap: int) -> int:
    entries: list[tuple[float, int, str]] = []
    with os.scandir(base) as shards:
        for shard in shards:
            if not _SHARD_RE.fullmatch(shard.name) or not shard.is_dir(follow_symlinks=False):
                continue
            try:
                with os.scandir(shard.path) as files:
                    names = {entry.name for entry in files}
            except FileNotFoundError:
                continue
            for name in names:
                if not name.endswith(".json") or not name.startswith(shard.name):
                    continue
                image_id = name[:-5]
                if not ID_RE.fullmatch(image_id):
                    continue
                try:
                    meta = os.stat(os.path.join(shard.path, name), follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if not stat.S_ISREG(meta.st_mode):
                    continue
                age, size = meta.st_mtime, meta.st_size
                for suffix in (".img", ".thumb"):
                    companion = image_id + suffix
                    if companion not in names:
                        continue
                    try:
                        info = os.stat(os.path.join(shard.path, companion), follow_symlinks=False)
                    except FileNotFoundError:
                        continue
                    if stat.S_ISREG(info.st_mode):
                        size += info.st_size
                        if suffix == ".img":
                            age = max(age, info.st_mtime)
                entries.append((age, size, image_id))
    removed, total = 0, sum(e[1] for e in entries)
    error = None
    for age, size, image_id in sorted(entries):
        if now - age <= keep_s and total <= cap:
            break
        for p in _paths(image_id, base):
            try:
                p.unlink()
            except FileNotFoundError:
                pass
            except OSError as exc:
                error = exc
                break
        else:
            removed += 1
        total -= size
    if error is not None:
        raise error
    return removed

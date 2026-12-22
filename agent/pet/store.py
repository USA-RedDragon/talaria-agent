"""Profile blob store — install / list / resolve pets.

Pets live under ``get_hermes_home()/pets/<slug>/`` (profile-scoped; NOT petdex's
``~/.codex/pets``, which its CLI owns): ``pet.json`` ({id, displayName,
description, spritesheetPath}) plus ``spritesheet.webp`` (or .png). The active
pet comes from the caller-supplied ``display.pet.slug``. Remote sheets are
materialized under cache/pet-assets for path-based renderers, never for discovery.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import json
import logging
import re
import shutil
import tempfile
import threading
import zipfile

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO
from urllib.parse import urlparse

import blob_storage
from blob_storage import BlobInfo, Filesystem, Storage
from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)

_DOWNLOAD_TIMEOUT = 60.0
_HTTP_HEADERS = {"User-Agent": "hermes-agent-petdex"}
_THUMB_FRAME_W = 192
_THUMB_FRAME_H = 208
_THUMB_W = 96  # rendered ~40px; 2x+ keeps it crisp on HiDPI


class PetStoreError(RuntimeError):
    """Raised on install/IO failures."""


@dataclass(frozen=True)
class InstalledPet:
    """A pet present on disk."""

    slug: str
    display_name: str
    description: str
    directory: Path
    spritesheet: Path
    created_by: str = ""  # "generator" for pets hatched locally; "" for petdex installs

    @property
    def exists(self) -> bool:
        return self.spritesheet.is_file()

    @property
    def generated(self) -> bool:
        return self.created_by == "generator"


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def pets_dir() -> Path:
    """Return the profile-scoped pets directory (created on demand)."""
    return _ensure_dir(Filesystem(get_hermes_home()).local_path("pets"))


def _read_pet_json(storage: Storage, info: BlobInfo) -> dict:
    source, key = storage, info.key
    if storage.local_path(key) is None:
        path = _materialize(storage, info)
        source = Filesystem(get_hermes_home())
        key = path.relative_to(source.root).as_posix()
    try:
        with source.get(key) as manifest:
            return json.load(manifest)
    except (OSError, ValueError) as exc:
        logger.debug("unreadable manifest %s: %s", key, exc)
        return {}


def _write_manifest(storage: Storage, slug: str, meta: dict, *, if_absent: bool = False) -> None:
    storage.put(f"pets/{slug}/pet.json", json.dumps(meta, indent=2).encode(), "application/json", if_absent=if_absent)
    with _revision_lock:
        _revisions.pop(get_hermes_home() / "cache/pet-assets" / slug / "pet.json", None)


def _safe_slug(slug: str) -> str:
    """Reject aliases, hidden directories and non-portable path components."""
    if not slug or slug != slug.strip() or slug.startswith(".") or slug.endswith("."):
        return ""
    return "" if any(c in slug for c in "/\\:\x00") else slug


def is_pet_asset(key: str) -> bool:
    """Shared migration and runtime allowlist, including legacy and custom sheets."""
    parts = key.split("/")
    return (len(parts) == 3 and parts[0] == "pets" and bool(_safe_slug(parts[1]))
            and bool(_safe_slug(parts[2])) and (parts[2] == "pet.json" or parts[2].lower().endswith((".png", ".webp"))))


def _storage() -> Storage:
    return blob_storage.storage_for_home(get_hermes_home())


def _inventory(storage: Storage, slug: str = "") -> dict[str, dict[str, BlobInfo]]:
    prefix = f"pets/{slug}/" if slug else "pets/"
    pets = {}
    cursor = None
    while True:
        page = storage.list(prefix, cursor=cursor)
        for info in page.items:
            if info.key.startswith(prefix) and is_pet_asset(info.key):
                _, owner, name = info.key.split("/")
                pets.setdefault(owner, {})[name] = info
        cursor = page.cursor
        if cursor is None:
            return pets


# The change watcher polls every two seconds. Reuse a materialization only
# while BOTH the authoritative object revision and local file are unchanged.
_revisions: dict[Path, tuple[BlobInfo, int]] = {}
_revision_lock = threading.Lock()


def _materialize(storage: Storage, info: BlobInfo) -> Path:
    path = storage.local_path(info.key)
    if path is not None:
        return path
    cache = Filesystem(get_hermes_home())
    key = "cache/pet-assets/" + info.key.removeprefix("pets/")
    path = cache.local_path(key)
    if info.etag and path.is_file():
        with _revision_lock:
            if _revisions.get(path) == (info, path.stat().st_ctime_ns):
                return path
    with storage.get(info.key) as source:
        cache.put(key, source)
    with _revision_lock:
        if len(_revisions) >= 512:
            _revisions.pop(next(iter(_revisions)))
        _revisions[path] = (info, path.stat().st_ctime_ns)
    return path


def _load(storage: Storage, slug: str, assets: dict[str, BlobInfo]) -> InstalledPet | None:
    try:
        meta = _read_pet_json(storage, assets["pet.json"]) if "pet.json" in assets else {}
        if not isinstance(meta, dict):
            meta = {}
        declared = str(meta.get("spritesheetPath") or "").strip()
        names = (declared, "spritesheet.webp", "spritesheet.png", "sprite.webp", "sprite.png")
        sheet = next((assets[n] for n in names if n in assets and n != "pet.json"), None)
        if not sheet:
            return None
        path = _materialize(storage, sheet)
    except FileNotFoundError:
        return None
    name, desc, by = (str(meta.get(k, "") or d) for k, d in (("displayName", slug), ("description", ""), ("createdBy", "")))
    return InstalledPet(slug, name, desc, path.parent, path, by)


def load_pet(slug: str) -> InstalledPet | None:
    """Return the :class:`InstalledPet` for *slug*, or ``None`` if absent."""
    if not _safe_slug(slug):
        return None
    storage = _storage()
    return _load(storage, slug, _inventory(storage, slug).get(slug, {}))


def _usable_pet(slug: str, error: str = "") -> InstalledPet | None:
    """:func:`load_pet` result only when its spritesheet is on disk; raises :class:`PetStoreError` *error* if given."""
    if (pet := load_pet(slug)) and pet.exists:
        return pet
    if error:
        raise PetStoreError(error)
    return None


def installed_pets() -> list[InstalledPet]:
    """Return every installed pet (dirs containing a usable spritesheet)."""
    storage = _storage()
    return [pet for slug, assets in sorted(_inventory(storage).items()) if (pet := _load(storage, slug, assets)) and pet.exists]


def resolve_active_pet(configured_slug: str | None = None) -> InstalledPet | None:
    """The configured slug (``display.pet.slug``) if installed, else the first pet alphabetically."""
    if configured_slug and (pet := _usable_pet(configured_slug.strip())):
        return pet
    return next(iter(installed_pets()), None)


def install_pet(slug: str, *, force: bool = False, timeout: float = _DOWNLOAD_TIMEOUT) -> InstalledPet:
    """Download *slug* from the manifest; idempotent unless *force*. Raises :class:`PetStoreError` / ``ManifestError``."""
    from agent.pet.manifest import find_entry

    slug = _safe_slug(slug)
    if not slug:
        raise PetStoreError("invalid pet slug")
    if not force and (existing := _usable_pet(slug)):
        return existing
    entry = find_entry(slug, timeout=timeout)
    if entry is None:
        raise PetStoreError(f"pet '{slug}' is not in the petdex manifest")
    # Host-pin asset URLs so a compromised/spoofed manifest can't redirect the
    # download to an arbitrary host (matches thumbnail_png).
    if not _is_petdex_host(entry.spritesheet_url):
        raise PetStoreError(f"refusing non-petdex spritesheet host for '{slug}'")

    sprite_ext = ".png" if entry.spritesheet_url.lower().split("?")[0].endswith(".png") else ".webp"

    # Prefer the upstream pet.json; else synthesize one so the layout is self-describing.
    meta: dict = {}
    if entry.pet_json_url and _is_petdex_host(entry.pet_json_url):
        try:
            meta = data if isinstance(data := _http_get(entry.pet_json_url, timeout).json(), dict) else {}
        except Exception as exc:
            logger.debug("pet.json fetch failed for %s: %s", slug, exc)
    meta = meta or {"id": slug, "displayName": entry.display_name, "description": ""}
    meta["spritesheetPath"] = f"spritesheet{sprite_ext}"
    meta.setdefault("id", slug)
    meta.setdefault("displayName", entry.display_name)
    with tempfile.TemporaryDirectory(prefix="pet-download-") as staging:
        sprite_path = Path(staging) / meta["spritesheetPath"]
        _download(entry.spritesheet_url, sprite_path, timeout=timeout)
        with sprite_path.open("rb") as sheet:
            return _publish(slug, sheet, meta)


def slugify(name: str) -> str:
    """Lowercase, hyphenate, and strip a display name into a filesystem slug."""
    return re.sub(r"[^a-z0-9]+", "-", (name or "").strip().lower()).strip("-") or "pet"


def unique_slug(name: str) -> str:
    """A :func:`slugify` result that doesn't collide with an existing pet dir."""
    base = slugify(name)
    candidates = (base if i == 1 else f"{base}-{i}" for i in itertools.count(1))
    storage = _storage()
    taken = _inventory(storage)
    return next(slug for slug in candidates if slug not in taken and not (
        (path := storage.local_path(f"pets/{slug}")) is not None and path.exists()))


def _publish(slug: str, sheet: bytes | BinaryIO, meta: dict) -> InstalledPet:
    storage = _storage()
    name = meta["spritesheetPath"]
    key = f"pets/{slug}/pet.json"
    # A sheet alone is installable (legacy pets); a manifest alone is not.
    # Publish the sheet last and retain the small old manifest for rollback.
    try:
        previous = None
        with contextlib.suppress(FileNotFoundError), storage.get(key) as source:
            previous = source.read()
        _write_manifest(storage, slug, meta, if_absent=previous is None)
        try:
            storage.put(f"pets/{slug}/{name}", sheet, "image/png" if name.endswith(".png") else "image/webp")
        except OSError:
            if previous is None:
                storage.delete(key)
            else:
                storage.put(key, previous, "application/json")
            raise
    except OSError as exc:
        raise PetStoreError(f"could not install '{slug}': {exc}") from exc
    _clear_local(storage, slug)
    return _usable_pet(slug, f"install of '{slug}' did not produce a spritesheet")


def register_local_pet(spritesheet, *, slug: str, display_name: str = "", description: str = "") -> InstalledPet:
    """Write a locally-generated pet (PIL image, WebP/PNG bytes, or path) into the store as lossless WebP.

    Appears in :func:`installed_pets` immediately (no manifest entry needed).
    """
    slug = slugify(slug)
    try:
        if isinstance(spritesheet, (bytes, bytearray)):
            sheet = bytes(spritesheet)
        else:
            from agent.pet.generate.atlas import _load_rgba

            buf = io.BytesIO()
            _load_rgba(spritesheet).save(buf, format="WEBP", lossless=True, quality=100, method=6, exact=True)
            sheet = buf.getvalue()
    except Exception as exc:
        raise PetStoreError(f"could not write spritesheet for '{slug}': {exc}") from exc
    return _publish(slug, sheet, {"id": slug, "displayName": display_name or slug, "description": description or "",
                                  "spritesheetPath": "spritesheet.webp", "createdBy": "generator"})


def export_pet(slug: str) -> tuple[str, bytes]:
    """Zip an installed pet's folder → ``(filename, bytes)``; dotfiles (thumbs, backups) skipped."""
    if not _safe_slug(slug):
        raise PetStoreError("invalid pet slug")
    storage = _storage()
    directory = storage.local_path(f"pets/{slug}")
    if directory is not None:
        # Local pet bundles may include author-supplied license/readme files.
        if not directory.is_dir():
            raise PetStoreError(f"pet '{slug}' is not installed")
        names = [p.name for p in directory.iterdir()
                 if not p.name.startswith(".") and not p.is_symlink() and p.is_file()]
    else:
        names = list(_inventory(storage, slug).get(slug, {}))
        if not names:
            raise PetStoreError(f"pet '{slug}' is not installed")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(names):
            with storage.get(f"pets/{slug}/{name}") as source, archive.open(f"{slug}/{name}", "w") as target:
                shutil.copyfileobj(source, target)
    return f"{slug}.zip", buf.getvalue()


def _is_petdex_host(url: str) -> bool:
    """True only for petdex.dev hosts — bounds server-side fetch (anti-SSRF)."""
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return False
    return host == "petdex.dev" or host.endswith(".petdex.dev")


def thumbnail_png(slug: str, *, source_url: str = "", timeout: float = 30.0) -> bytes | None:
    """Small idle-frame (top-left cell) PNG for *slug*, cached on disk; ``None`` on any failure.

    Source: the installed sheet, else *source_url* only when petdex-hosted (the gateway
    never fetches arbitrary client URLs). Server-side so it rides the authenticated
    gateway as a same-origin data URL, sidestepping CSP/hotlink limits.
    """
    if not _safe_slug(slug):
        return None
    local = Filesystem(get_hermes_home())
    key = f"pets/.thumbs/{slug}.png"
    pet = _usable_pet(slug)
    with contextlib.suppress(OSError):
        if ((pet and local.stat(key).mtime >= pet.spritesheet.stat().st_mtime)
                or (not pet and source_url and _is_petdex_host(source_url))):
            with local.get(key) as thumb:
                return thumb.read()
    sheet_bytes = None
    if pet:
        with contextlib.suppress(OSError):
            with local.get(pet.spritesheet.relative_to(local.root).as_posix()) as source:
                sheet_bytes = source.read()
    if sheet_bytes is None and source_url and _is_petdex_host(source_url):
        try:
            sheet_bytes = _http_get(source_url, timeout).content
        except Exception as exc:
            logger.debug("thumb fetch failed for %s: %s", slug, exc)
    if not sheet_bytes:
        return None
    try:
        from PIL import Image

        with Image.open(io.BytesIO(sheet_bytes)) as im:
            frame = im.convert("RGBA").crop((0, 0, min(_THUMB_FRAME_W, im.width), min(_THUMB_FRAME_H, im.height)))
        frame = frame.resize((_THUMB_W, round(_THUMB_W * _THUMB_FRAME_H / _THUMB_FRAME_W)), Image.NEAREST)
        buf = io.BytesIO()
        frame.save(buf, format="PNG")
    except Exception as exc:
        logger.debug("thumb crop failed for %s: %s", slug, exc)
        return None
    with contextlib.suppress(OSError):
        local.put(key, buf.getvalue(), "image/png")
    return buf.getvalue()


def _clear_local(storage: Storage, slug: str) -> None:
    # Never delete a pre-migration pets/<slug>/ when S3 is authoritative.
    local = Filesystem(get_hermes_home())
    with contextlib.suppress(OSError):
        local.delete(f"pets/.thumbs/{slug}.png")
    with contextlib.suppress(OSError):
        if storage.local_path(f"pets/{slug}") is None:
            shutil.rmtree(local.local_path(f"cache/pet-assets/{slug}"))


def _delete_assets(storage: Storage, slug: str, assets: dict[str, BlobInfo]) -> None:
    # Remove metadata last: a retry can still identify a partially removed pet.
    for name in sorted(assets, key=lambda name: name == "pet.json"):
        storage.delete(assets[name].key)
    _clear_local(storage, slug)


def remove_pet(slug: str) -> bool:
    """Remove a local bundle (including sidecars) or a remote pet's owned objects."""
    if not _safe_slug(slug):
        return False
    storage = _storage()
    if (directory := storage.local_path(f"pets/{slug}")) is not None:
        _clear_local(storage, slug)
        if not directory.is_dir():
            return False
        shutil.rmtree(directory, ignore_errors=True)
        return not directory.exists()
    if not (assets := _inventory(storage, slug).get(slug)):
        return False
    _delete_assets(storage, slug, assets)
    return True


def rename_pet(slug: str, display_name: str) -> str | None:
    """Change the display name and move to its slug unless it is occupied."""
    display_name = (display_name or "").strip()
    if not _safe_slug(slug) or not display_name:
        return None
    storage = _storage()
    assets = _inventory(storage, slug).get(slug, {})
    if "pet.json" not in assets:
        return None
    with storage.get(assets["pet.json"].key) as source:
        meta = json.loads(source.read().decode("utf-8-sig"))
    if not isinstance(meta, dict):
        return None
    meta["displayName"] = display_name
    desired = slugify(display_name)
    local = storage.local_path(f"pets/{desired}")
    if desired == slug or (local is not None and local.exists()) or _inventory(storage, desired):
        _write_manifest(storage, slug, meta)
        return slug

    if local is not None:
        # Preserve the entire filesystem bundle, including nested sidecars.
        source_dir = storage.local_path(f"pets/{slug}")
        try:
            source_dir.rename(local)
        except OSError:
            _write_manifest(storage, slug, meta)
            return slug
        try:
            _write_manifest(storage, desired, {**meta, "id": desired})
        except OSError:
            local.rename(source_dir)
            raise
        with contextlib.suppress(OSError):
            thumb = storage.local_path(f"pets/.thumbs/{slug}.png")
            thumb.rename(storage.local_path(f"pets/.thumbs/{desired}.png"))
        return desired

    # Copy first, manifest last. Never overwrite a competing install or retire
    # the old identity until all objects are durable at their destination.
    copied = []
    try:
        for name, info in assets.items():
            if name == "pet.json":
                continue
            key = f"pets/{desired}/{name}"
            mime = "image/png" if name.lower().endswith(".png") else "image/webp"
            with storage.get(info.key) as source:
                storage.put(key, source, mime, if_absent=True)
                copied.append(key)
        _write_manifest(storage, desired, {**meta, "id": desired}, if_absent=True)
    except Exception:
        for key in copied:
            with contextlib.suppress(OSError):
                storage.delete(key)
        raise
    _clear_local(storage, desired)
    _delete_assets(storage, slug, assets)
    return desired


def _http_get(url: str, timeout: float):
    """GET *url* with the petdex UA, following redirects; raises on HTTP errors.
    Manifest-derived URLs are remote-party-controlled — SSRF-checked first."""
    from tools.url_safety import create_ssrf_safe_client, is_safe_url

    if not is_safe_url(url):
        raise ValueError(f"Pet store URL failed the SSRF safety check: {url}")
    with create_ssrf_safe_client(timeout=timeout, follow_redirects=True) as client:
        resp = client.get(url, headers=_HTTP_HEADERS)
    resp.raise_for_status()
    return resp


def _download(url: str, dest: Path, *, timeout: float) -> None:
    """Stream *url* to *dest* via a ``.part`` temp file so a failed download never leaves a truncated sheet."""
    try:
        from tools.url_safety import create_ssrf_safe_client, is_safe_url

        if not is_safe_url(url):
            raise ValueError(f"Pet store URL failed the SSRF safety check: {url}")
        with create_ssrf_safe_client(timeout=timeout, follow_redirects=True) as client, \
                client.stream("GET", url, headers=_HTTP_HEADERS) as resp:
            resp.raise_for_status()
            tmp = dest.with_suffix(dest.suffix + ".part")
            with tmp.open("wb") as fh:
                for chunk in resp.iter_bytes():
                    fh.write(chunk)
            tmp.replace(dest)
    except Exception as exc:
        raise PetStoreError(f"download failed for {url}: {exc}") from exc

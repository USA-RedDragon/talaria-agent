"""Which files ``image.render`` may read (``security.image_render_paths``).

``any`` (the default) reads any local image file. ``media`` reads only images Hermes stored
itself: attachment staging and the media caches that tools write screenshots, vision inputs and
generated images to. ``workspace`` also reads under the working directory of a session the
requesting connection is attached to, when that directory is on this host. The path is resolved
(``~``, ``..`` and symlinks) before the check. In both confined modes nothing else under a Hermes
home is readable, so a workspace that contains the home never exposes ``.env``, ``auth.json`` or
``state.db``.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

MODES = ("any", "workspace", "media")
#: Listed in ``runtime.describe`` capabilities while a confined mode is on.
CAPABILITY = "image-render-confined-v1"

# Hermes-home subdirectories (current and legacy names) that hold only files Hermes wrote:
# image uploads (tui_gateway/prompt_attachments.py, gateway/session_images.py), inbound and
# computer_use images, browser screenshots, vision downloads and generated images.
_MEDIA_SUBDIRS = (
    "images", "cache/images", "image_cache", "cache/screenshots", "browser_screenshots",
    "cache/vision", "temp_vision_images", "cache/generated")


def configured_mode(cfg: Any) -> str:
    """The configured mode; an unknown value confines to ``media`` rather than reading anything."""
    security = cfg.get("security") if isinstance(cfg, dict) else None
    raw = security.get("image_render_paths") if isinstance(security, dict) else None
    if raw is None:
        return "any"
    mode = str(raw).strip().lower()
    return mode if mode in MODES else "media"


def _resolve(path: str | os.PathLike) -> Path | None:
    try:
        return Path(os.path.expanduser(os.fspath(path))).resolve()
    except (OSError, RuntimeError, ValueError):
        return None


def _within(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def media_roots(homes: Iterable[str | os.PathLike]) -> list[Path]:
    """The resolved media directories of each Hermes home in *homes*."""
    roots = (_resolve(Path(home) / sub) for home in homes if home for sub in _MEDIA_SUBDIRS)
    return [root for root in roots if root is not None]


def allowed_path(candidate: str, *, mode: str, homes: Iterable[str | os.PathLike],
                 workspaces: Iterable[str | os.PathLike] = (),
                 protected: Iterable[str | os.PathLike] = ()) -> Path | None:
    """The resolved path of *candidate* when *mode* lets ``image.render`` read it, else ``None``.

    *homes* are the Hermes homes serving the request: their media directories are readable and
    the rest of each home is not. *protected* are further trees that stay closed (the Hermes root
    and the launch home). *workspaces* are the host working directories of the connection's
    sessions, read only in ``workspace`` mode; one that resolves to a filesystem root is ignored.
    """
    resolved = _resolve(candidate)
    if resolved is None:
        return None
    homes = [home for home in homes if home]
    if any(_within(resolved, root) for root in media_roots(homes)):
        return resolved
    if mode != "workspace":
        return None
    closed = (_resolve(tree) for tree in (*homes, *protected) if tree)
    if any(_within(resolved, tree) for tree in closed if tree is not None):
        return None
    for workspace in workspaces:
        root = _resolve(workspace) if workspace else None
        if root is not None and root != Path(root.anchor) and root.is_dir() and _within(resolved, root):
            return resolved
    return None

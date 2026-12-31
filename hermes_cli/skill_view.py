"""Read side of the dashboard Skills view: detail, linked files, last-changed, provenance.

Everything here is read-only and runs inside the caller's profile scope.  The write side
(validate, delete, export, import, draft) lives in ``hermes_cli.skill_view_io``.
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager, suppress
from datetime import datetime, timezone, UTC
from pathlib import Path
from typing import Any, Iterator, Optional

from fastapi import HTTPException

LINKED_SUBDIRS = ("references", "templates", "scripts", "assets")
MAX_FILE_VIEW_BYTES = 512 * 1024
_LANGS = {
    "md": "md", "sh": "sh", "bash": "bash", "py": "py", "js": "js", "ts": "ts", "json": "json",
    "yaml": "yaml", "yml": "yaml", "toml": "toml", "txt": "txt"}


def imported_manifest_path(root: Optional[Path] = None) -> Path:
    if root is None:
        from tools.skills_tool import _skills_dir
        root = _skills_dir()
    return root / ".imported.json"


def read_imported(root: Optional[Path] = None) -> dict[str, dict[str, Any]]:
    """``{name: {source, source_kind, at}}``; a missing or damaged manifest reads as empty."""
    try:
        data = json.loads(imported_manifest_path(root).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): v for k, v in data.items() if isinstance(v, dict)}


def record_imported(root: Path, name: str, entry: dict[str, Any]) -> None:
    data = read_imported(root)
    data[name] = entry
    write_imported(data, root)


def write_imported(data: dict[str, dict[str, Any]], root: Optional[Path] = None) -> None:
    path = imported_manifest_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def provenance_sets() -> tuple[set[str], set[str], set[str], dict[str, dict[str, Any]]]:
    """``(hub, bundled, external, imported)`` names for the active profile."""
    from tools.skill_usage import _external_skill_names, _read_bundled_names, _read_hub_installed_names
    bundled = _read_bundled_names()
    hub = _read_hub_installed_names()
    external = _external_skill_names() - bundled - hub
    return hub, bundled, external, read_imported()


def classify(name: str, sets) -> str:
    hub, bundled, external, imported = sets
    return ("hub" if name in hub else "bundled" if name in bundled else "external" if name in external
            else "imported" if name in imported else "agent")


def _iter_files(skill_dir: Path) -> Iterator[Path]:
    """Regular files below ``skill_dir``, skipping dot-dirs and symlinks."""
    for dirpath, dirnames, filenames in os.walk(skill_dir, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".")
                             and not os.path.islink(os.path.join(dirpath, d)))
        for fn in sorted(f for f in filenames if not f.startswith(".")):
            p = Path(dirpath) / fn
            if not p.is_symlink():
                yield p


def last_changed(skill_dir: Path) -> str:
    """ISO 8601 UTC of the newest mtime in the skill folder (dot-dirs ignored)."""
    newest = 0.0
    for p in _iter_files(skill_dir):
        with suppress(OSError):
            newest = max(newest, p.stat().st_mtime)
    if not newest:
        with suppress(OSError):
            newest = skill_dir.stat().st_mtime
    return datetime.fromtimestamp(newest, UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _is_script(path: Path, rel: str) -> bool:
    if rel.startswith("scripts/"):
        return True
    with suppress(OSError):
        if path.stat().st_mode & 0o111:
            return True
        with path.open("rb") as fh:
            return fh.read(2) == b"#!"
    return False


def _imported_files(skill_dir: Path) -> set[str]:
    paths = read_imported(skill_dir.parent).get(skill_dir.name, {}).get("files")
    return {p for p in paths if isinstance(p, str)} if isinstance(paths, list) else set()


def linked_paths(skill_dir: Path) -> Iterator[tuple[str, Path]]:
    imported = _imported_files(skill_dir)
    paths = imported.copy()
    for sub in LINKED_SUBDIRS:
        base = skill_dir / sub
        if not base.is_symlink() and base.is_dir():
            paths.update(p.relative_to(skill_dir).as_posix() for p in _iter_files(base))
    for rel in sorted(paths):
        if target := resolve_linked_file(skill_dir, rel, imported):
            yield rel, target


def linked_files(skill_dir: Path) -> list[dict[str, Any]]:
    out = []
    for rel, target in linked_paths(skill_dir):
        with suppress(OSError):
            out.append({"path": rel, "size": target.stat().st_size, "script": _is_script(target, rel)})
    return out


def resolve_linked_file(skill_dir: Path, rel: str, imported: Optional[set[str]] = None) -> Optional[Path]:
    from tools.skill_import import ignored_path, validate_path

    try:
        validate_path(rel)
    except ValueError:
        return None
    if rel == "SKILL.md" or ignored_path(rel):
        return None
    parts = rel.split("/")
    if parts[0] not in LINKED_SUBDIRS or any(p.startswith(".") for p in parts):
        if rel not in (imported if imported is not None else _imported_files(skill_dir)):
            return None
    cur = skill_dir
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            return None
    try:
        if not cur.is_file() or not cur.resolve().is_relative_to(skill_dir.resolve()):
            return None
    except OSError:
        return None
    return cur


def lang_of(rel: str) -> str:
    base = rel.rsplit("/", 1)[-1]
    return _LANGS.get(base.rsplit(".", 1)[-1].lower(), "") if "." in base else ""


def read_file_view(skill_dir: Path, rel: str) -> dict[str, Any]:
    target = resolve_linked_file(skill_dir, rel)
    if target is None:
        raise HTTPException(status_code=404, detail=f"File '{rel}' is not part of this skill.")
    size = target.stat().st_size
    content, binary = "", False
    if size > MAX_FILE_VIEW_BYTES:
        binary = True
    else:
        raw = target.read_bytes()
        try:
            if b"\x00" in raw:
                raise UnicodeDecodeError("utf-8", b"", 0, 1, "nul")
            content = raw.decode("utf-8")
        except UnicodeDecodeError:
            binary = True
    return {"path": rel, "content": content, "size": size, "binary": binary,
            "script": _is_script(target, rel), "lang": lang_of(rel)}


def project_skills_dir(slug: str) -> Optional[Path]:
    from agent import skill_utils
    provider = skill_utils._SKILLS_PROVIDER
    if provider is None:
        return None
    try:
        return provider[1](slug)
    except Exception:
        return None


@contextmanager
def project_lookup(project: Optional[str]):
    """Inside the block, ``_find_skill(name, scope='project')`` looks in ``project``'s skills dir."""
    from agent.skill_utils import project_skills_project
    with project_skills_project(project):
        yield


def locate(name: str, project: Optional[str] = None) -> dict[str, Any]:
    """``{dir, scope, project}`` of a skill, or 404.  With ``project`` only that project's dir is searched."""
    from tools.skill_manager_tool import _find_skill
    if project:
        pdir = project_skills_dir(project)
        if pdir is None:
            raise HTTPException(status_code=404, detail=f"Project '{project}' not found.")
        with project_lookup(project):
            found = _find_skill(name, scope="project")
        if not found:
            raise HTTPException(status_code=404, detail=f"Skill '{name}' not found in project '{project}'.")
        return {"dir": found["path"], "scope": "project", "project": project}
    found = _find_skill(name, scope="global")
    if not found:
        raise HTTPException(status_code=404, detail=f"Skill '{name}' not found.")
    return {"dir": found["path"], "scope": "global", "project": ""}


def relative_to_root(skill_dir: Path) -> str:
    """Folder of a skill relative to the skills root that holds it (``writing/release-notes``)."""
    from agent.skill_utils import get_all_skills_dirs
    roots = list(get_all_skills_dirs())
    pdirs = []
    with suppress(Exception):
        from agent.skill_utils import get_project_skills_dirs
        pdirs = list(get_project_skills_dirs())
    for root in [*roots, *pdirs]:
        with suppress(ValueError, OSError):
            return skill_dir.resolve().relative_to(Path(root).resolve()).as_posix()
    return skill_dir.name


def skill_detail(name: str, project: Optional[str] = None) -> dict[str, Any]:
    from hermes_cli.config import load_config
    from hermes_cli.skills_config import get_disabled_skills
    from tools.skill_usage import activity_count, load_usage
    from tools.skills_tool import _read_skill_text, _safe_frontmatter

    loc = locate(name, project)
    skill_dir: Path = loc["dir"]
    skill_md = skill_dir / "SKILL.md"
    try:
        content = _read_skill_text(skill_md)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not read SKILL.md: {exc}") from exc
    fm = _safe_frontmatter(content=content)
    shown = str(fm.get("name") or skill_dir.name)
    sets = provenance_sets()
    if loc["scope"] == "project":
        sets = (set(), set(), set(), read_imported(skill_dir.parent))
    prov = classify(shown, sets)
    rel = relative_to_root(skill_dir)
    parts = rel.split("/")
    imported = sets[3].get(shown, {}) if prov == "imported" else {}
    return {
        "name": shown, "description": str(fm.get("description") or ""),
        "category": parts[0] if len(parts) > 1 else "",
        "path": f"{rel}/SKILL.md", "provenance": prov,
        "source": str(imported.get("source", "")), "source_kind": str(imported.get("source_kind", "")),
        "enabled": shown not in get_disabled_skills(load_config()),
        "usage": activity_count(load_usage().get(shown, {})),
        "last_changed": last_changed(skill_dir), "scope": loc["scope"], "project": loc["project"],
        "deletable": prov in ("agent", "imported", "hub") and loc["scope"] == "global",
        "editable": prov != "external", "content": content, "files": linked_files(skill_dir)}

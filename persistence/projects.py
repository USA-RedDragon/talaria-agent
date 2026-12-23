"""Per-profile Projects and repository discovery contracts."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional, Protocol

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9\-_]{0,63}$")
_BRANCH_SAFE_RE = re.compile(r"[^a-z0-9._-]+")
_OPTIONAL_ROW_FIELDS = ("description", "icon", "color", "board_slug", "primary_path")


@dataclass
class ProjectFolder:
    path: str
    label: Optional[str] = None
    is_primary: bool = False
    added_at: int = 0

    def to_dict(self) -> dict:
        return {"path": self.path, "label": self.label, "is_primary": bool(self.is_primary), "added_at": self.added_at}


@dataclass
class Project:
    id: str
    slug: str
    name: str
    created_at: int
    description: Optional[str] = None
    icon: Optional[str] = None
    color: Optional[str] = None
    board_slug: Optional[str] = None
    primary_path: Optional[str] = None
    archived: bool = False
    folders: list[ProjectFolder] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {k: getattr(self, k) for k in ("id", "slug", "name", *_OPTIONAL_ROW_FIELDS)}
        return {**d, "archived": bool(self.archived), "created_at": self.created_at, "folders": [f.to_dict() for f in self.folders]}


def _slugify(name: str) -> str:
    """Derive a slug candidate from a human name (best-effort)."""
    s = re.sub(r"[^a-z0-9]+", "-", str(name or "").strip().lower()).strip("-_")
    return s[:64].strip("-_") or "project"


def normalize_slug(slug: Optional[str]) -> Optional[str]:
    """Lowercase + strip a slug; validate; return ``None`` for empty."""
    s = str(slug).strip().lower() if slug is not None else ""
    if not s:
        return None
    if not _SLUG_RE.match(s):
        raise ValueError(
            f"invalid project slug {slug!r}: must be 1-64 chars, lowercase "
            f"alphanumerics / hyphens / underscores, not starting with "
            f"'-' or '_'"
        )
    return s


def branch_name_for(project: Project, task_id: str, *, title: str = "") -> str:
    """Deterministic ``<project-slug>/<task-id>[-<title-slug>]`` branch name for a project-linked kanban
    task (stable and human-meaningful, replacing the random ``wt/<task-id>`` fallback)."""
    base = f"{project.slug or _slugify(project.name)}/{task_id}"
    tslug = _BRANCH_SAFE_RE.sub("-", str(title).strip().lower()).strip("-")[:40].strip("-") if title else ""
    return f"{base}-{tslug}" if tslug else base

class ProjectRepository(Protocol):
    """A scoped handle to a single profile’s projects and repo discovery cache."""

    def find_by_primary_path(self, path: str, *, include_archived: bool = False) -> Optional[Project]:
        ...

    def create_project(
        self, *, name: str, slug: Optional[str] = None, folders: Optional[Iterable[str]] = None,
        primary_path: Optional[str] = None, description: Optional[str] = None, icon: Optional[str] = None,
        color: Optional[str] = None, board_slug: Optional[str] = None, allow_duplicate_path: bool = False,
    ) -> str:
        ...

    def list_projects(self, *, include_archived: bool = False) -> list[Project]:
        ...

    def get_project(self, id_or_slug: str) -> Optional[Project]:
        """Look up a project by id first, then by slug."""
        ...

    def update_project(
        self, project_id: str, *, name: Optional[str] = None, description: Optional[str] = None,
        icon: Optional[str] = None, color: Optional[str] = None, board_slug: Optional[str] = None,
    ) -> bool:
        ...

    def add_folder(self, project_id: str, path: str, *, label: Optional[str] = None, is_primary: bool = False) -> str:
        """Add a folder to a project. Returns the normalized path."""
        ...

    def remove_folder(self, project_id: str, path: str) -> bool:
        """Remove a folder from a project. Repoints primary if it was primary."""
        ...

    def set_primary(self, project_id: str, path: str) -> bool:
        ...

    def archive_project(self, project_id: str) -> bool:
        ...

    def restore_project(self, project_id: str) -> bool:
        ...

    def delete_project(self, project_id: str) -> bool:
        """Hard-delete a project and its folders (cascade)."""
        ...

    def set_active(self, project_id: Optional[str]) -> None:
        """Set (or clear, when ``None``) the active project pointer."""
        ...

    def get_active_id(self) -> Optional[str]:
        ...

    def get_discovery_policy_key(self) -> Optional[str]:
        ...

    def reconcile_discovered_repos_policy(self, policy_key: str, *, preserve_unversioned: bool = False) -> bool:
        ...

    def clear_discovered_repos(self, *, policy_key: Optional[str] = None) -> None:
        ...

    def record_discovered_repos(
        self, repos: Iterable[tuple[str, Optional[str]]], *, replace: bool = False,
        policy_key: Optional[str] = None,
    ) -> int:
        ...

    def list_discovered_repos(self) -> list[dict]:
        """All cached discovered repo roots, most-recently-seen first."""
        ...

    def project_for_path(self, path: str, *, include_archived: bool = False) -> Optional[Project]:
        ...

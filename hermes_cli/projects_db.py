"""Open Projects for the active profile, unless an explicit profile home is supplied."""

from contextlib import AbstractContextManager
from pathlib import Path

from hermes_constants import get_hermes_home
from persistence.projects import Project, ProjectFolder, ProjectRepository, branch_name_for, normalize_slug

__all__ = ["Project", "ProjectFolder", "branch_name_for", "normalize_slug", "open_projects"]


def open_projects(home: Path | None = None) -> AbstractContextManager[ProjectRepository]:
    from persistence_assembly import open_projects as assemble_projects

    return assemble_projects(home if home is not None else get_hermes_home())

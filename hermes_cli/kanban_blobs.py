"""Board-bound attachment storage. SQL and worker prompts retain absolute paths.

Kanban is shared across profiles. Only the standard board layouts belong to
root storage; an operator's custom attachment directory remains local.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager, suppress
from functools import cached_property
from pathlib import Path
from sqlite3 import Connection

import blob_storage
from hermes_constants import get_default_hermes_root


def is_attachment_path(path: Path, board: str | None) -> bool:
    """Never treat a cached attachment on another board as a legacy local file."""
    from hermes_cli import kanban_db as kb

    home = kb.kanban_home() / "kanban"
    root = kb.attachments_root(board)
    for candidate, base, selected in ((path.absolute(), home.absolute(), root.absolute()),
                                      (path.resolve(), home.resolve(), root.resolve())):
        if candidate.is_relative_to(selected) or candidate.is_relative_to(base / "attachments"):
            return True
        if candidate.is_relative_to(base / "boards"):
            parts = candidate.relative_to(base / "boards").parts
            index = 2 if parts[:1] == ("_archived",) else 1
            if len(parts) > index and parts[index] == "attachments":
                return True
    return False


class AttachmentStore:
    def __init__(self, board: str | None, conn: Connection | None = None):
        from hermes_cli import kanban_db as kb

        home = kb.kanban_home().absolute()
        # Workers may have opened a specific DB while the current board is
        # different. Never infer board identity from an attachment row.
        self.bound = True
        if conn is not None:
            db = Path(conn.execute("PRAGMA database_list").fetchone()[2])
            if board is None and db != kb.kanban_db_path().resolve():
                if db == home.resolve() / "kanban.db":
                    board = kb.DEFAULT_BOARD
                elif db.parent.parent == home.resolve() / "kanban/boards" and db.name == "kanban.db":
                    board = kb._require_slug(db.parent.name)
            self.bound = db == kb.kanban_db_path(board).resolve()
        root = kb.attachments_root(board).absolute()
        managed = root == home / "kanban/attachments" or (
            root.name == "attachments" and root.parent.parent == home / "kanban/boards"
            and kb._BOARD_SLUG_RE.fullmatch(root.parent.name)
        )
        self.home: Path | None = None
        if managed and home == get_default_hermes_root().absolute():
            self.home = home
            self.cache = blob_storage.Filesystem(home.resolve())
            self.prefix = root.relative_to(home)
        else:
            self.cache = blob_storage.Filesystem(root.resolve())
            self.prefix = Path()
        self.root = self.cache.root / self.prefix

    @cached_property
    def storage(self) -> blob_storage.Storage:
        # Policy construction may validate paths without opening the backend.
        return blob_storage.storage_for_home(self.home) if self.home is not None else self.cache

    def _key(self, task_id: str, path: Path) -> str:
        if (not self.bound or not task_id or task_id in {".", ".."} or Path(task_id).name != task_id
                or path.parent != self.root / task_id):
            raise ValueError("attachment outside task directory")
        key = (self.prefix / task_id / path.name).as_posix()
        try:
            self.cache.local_path(key)  # reject symlinks/junctions before any remote operation
        except OSError as exc:
            raise ValueError("unsafe attachment path") from exc
        return key

    def create(self, task_id: str, name: str, data: bytes, content_type: str | None = None,
               *, artifact: bool = False) -> Path:
        """Reserve with conditional PUT; a cold cache cannot establish uniqueness."""
        stem, dot, ext = name.partition(".")
        n = 0
        candidate = name
        while True:
            path = self.root / task_id / candidate
            key = self._key(task_id, path)
            try:
                if path.exists():  # pre-migration files still occupy their names
                    raise FileExistsError(path)
                self.storage.put(key, data, content_type or "application/octet-stream", if_absent=True)
                if self.storage.local_path(key) is None:
                    try:
                        self.cache.put(key, data, if_absent=True)
                    except Exception:
                        self.storage.delete(key)
                        raise
            except FileExistsError:
                n += 1
                candidate = (f"{Path(name).stem}_{n}{Path(name).suffix}" if artifact
                             else f"{stem} ({n}){dot}{ext}")
                continue
            return path

    def materialize(self, task_id: str, path: Path, *, validate_only: bool = False) -> Path:
        """Restore cold bytes atomically, never replacing an existing worker file."""
        key = self._key(task_id, path)
        if validate_only:
            return path
        if not path.exists() and self.storage.local_path(key) is None:
            with self.storage.get(key) as source:
                with suppress(FileExistsError):
                    self.cache.put(key, source, if_absent=True)
        if not self.cache.local_path(key).is_file():
            raise FileNotFoundError(path)
        return path

    def delete(self, task_id: str, path: Path) -> None:
        with suppress(ValueError, OSError):
            key = self._key(task_id, path)
            self.storage.delete(key)
            if self.storage.local_path(key) is None:
                self.cache.delete(key)

    @property
    def remote(self) -> bool:
        return self.storage.local_path((self.prefix / "probe").as_posix()) is None

    def export(self, snapshot: Connection, destination: Path) -> int:
        """Copy registered objects from the snapshot, not a partial or stale cache."""
        from hermes_cli.archive_safe import copy_regular_files
        if not self.remote:
            return copy_regular_files(self.root, destination)
        output = blob_storage.Filesystem(destination)
        count = 0
        for task_id, stored_path in snapshot.execute("SELECT DISTINCT task_id, stored_path FROM task_attachments"):
            path = Path(stored_path)
            key = self._key(task_id, path)
            with self.storage.get(key) as source:
                output.put(path.relative_to(self.root).as_posix(), source, if_absent=True)
            count += 1
        return count

    def import_files(self, directory: Path, rollback: ExitStack) -> None:
        """Read only the regular-file tree extracted in private staging, never DB paths."""
        if not self.remote:
            return
        for path in directory.glob("*/*"):
            if not path.is_file():
                continue
            key = self._key(path.parent.name, self.root / path.relative_to(directory))
            with path.open("rb") as source:
                self.storage.put(key, source, if_absent=True)
            rollback.callback(self.storage.delete, key)

    @contextmanager
    def removing(self, board_dir: Path, archive: Path | None = None):
        """Stage an archive before the local rename. Purge only the old board's keys."""
        if not self.remote or self.root != board_dir.resolve() / "attachments":
            yield
            return
        prefix = self.prefix.as_posix() + "/"
        originals = []
        with ExitStack() as rollback:
            cursor = None
            while True:
                page = self.storage.list(prefix, cursor=cursor)
                for item in page.items:
                    relative = Path(item.key).relative_to(self.prefix)
                    if len(relative.parts) != 2:
                        continue
                    key = self._key(relative.parts[0], self.root / relative)
                    if key != item.key:
                        raise ValueError("invalid board attachment key")
                    if archive is not None:
                        target = self.prefix.parent.parent / "_archived" / archive.name / "attachments" / relative
                        with self.storage.get(key) as source:
                            self.storage.put(target.as_posix(), source, if_absent=True)
                        rollback.callback(self.storage.delete, target.as_posix())
                    originals.append(key)
                cursor = page.cursor
                if not cursor:
                    break
            yield
            rollback.pop_all()
        for key in originals:
            self.storage.delete(key)

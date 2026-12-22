"""Desktop's stable preflight entry point and compatibility names for archive utilities."""

from contextlib import suppress
from pathlib import Path


def _close_quietly(conn) -> None:
    if conn is not None:
        with suppress(Exception):
            conn.close()


def _safe_copy_db(src: Path, dst: Path, *, timeout_seconds: float = 10.0) -> bool:
    from persistence_assembly import copy_local_database

    return copy_local_database(src, dst, timeout_seconds=timeout_seconds)


def preflight_state_db(home: Path) -> dict:
    from persistence.core.admin import AdminUnsupported
    from persistence_assembly import open_store_admin

    admin = open_store_admin(home / "state.db")
    if isinstance(admin, AdminUnsupported):
        raise RuntimeError(f"{admin.capability} is unsupported by the {admin.backend_kind} storage backend")
    return admin.preflight_backup()


if __name__ == "__main__":
    import runpy

    runpy.run_path(str(Path(__file__).resolve().parents[1] / "persistence" / "standalone_backup.py"), run_name="__main__")

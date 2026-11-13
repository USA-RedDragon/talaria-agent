"""The session-trash marker shared by every SQL read that hides a trashed chat (see ``_store/trash``)."""
from session_rules.trash import configured_trash_days, soft_delete_enabled

__all__ = ["TRASH_PREFIX", "configured_trash_days", "not_trashed_sql", "soft_delete_enabled"]

TRASH_PREFIX = "gateway.trash.v1."


def not_trashed_sql(alias: str = "s", column: str = "id") -> str:
    """Predicate for ``alias`` rows that are not in the trash (a primary-key probe on state_meta)."""
    return f"NOT EXISTS (SELECT 1 FROM state_meta _trash WHERE _trash.key = '{TRASH_PREFIX}' || {alias}.{column})"

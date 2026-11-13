"""``sessions.trash_days``: how long a deleted chat stays in the trash (restorable) before a purge removes it."""
import os

TRASH_DAYS_DEFAULT = 7.0


def configured_trash_days() -> float:
    """Days a deleted chat stays restorable; 0 = delete at once (upstream)."""
    try:
        raw = os.environ.get("HERMES_SESSIONS_TRASH_DAYS")  # overrides config.yaml
        if raw is None or not raw.strip():
            from hermes_cli.config import load_config_readonly
            raw = (load_config_readonly().get("sessions") or {}).get("trash_days", TRASH_DAYS_DEFAULT)
        days = float(raw)
    except Exception:
        return TRASH_DAYS_DEFAULT
    return days if days > 0 else 0.0


def soft_delete_enabled() -> bool:
    return configured_trash_days() > 0

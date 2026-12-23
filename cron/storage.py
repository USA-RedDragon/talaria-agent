"""Resolve cron persistence against the active (or explicitly named) profile."""

from pathlib import Path

import persistence_assembly
from hermes_constants import get_hermes_home
from persistence.cron import CronPersistence


def cron_store(home: Path | None = None, *, cron_dir: Path | None = None,
               executions_file: Path | None = None, incidents_file: Path | None = None,
               deliveries_file: Path | None = None, notepad_file: Path | None = None) -> CronPersistence:
    if cron_dir is None:
        cron_dir = (get_hermes_home() if home is None else Path(home)).resolve() / "cron"
    return persistence_assembly.open_cron_store(
        cron_dir, executions_file=executions_file, incidents_file=incidents_file,
        deliveries_file=deliveries_file, notepad_file=notepad_file,
    )

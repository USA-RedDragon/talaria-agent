from functools import cached_property
from pathlib import Path

from ._delivery import SQLiteCronDelivery
from ._executions import SQLiteCronExecutions
from ._incidents import SQLiteCronIncidents
from ._notepad import SQLiteCronNotepad
from ._occurrences import FileCronOccurrences


class SQLiteCronPersistence:
    """Bind the profile's existing cron files without opening or initializing them."""

    def __init__(self, cron_dir: Path, *, executions_file: Path | None = None,
                 incidents_file: Path | None = None, deliveries_file: Path | None = None,
                 notepad_file: Path | None = None) -> None:
        self._cron_dir = cron_dir
        self._executions_file = executions_file
        self._incidents_file = incidents_file
        self._deliveries_file = deliveries_file
        self._notepad_file = notepad_file

    @cached_property
    def executions(self) -> SQLiteCronExecutions:
        return SQLiteCronExecutions(Path(self._executions_file or self._cron_dir / "executions.db"))

    @cached_property
    def incidents(self) -> SQLiteCronIncidents:
        return SQLiteCronIncidents(Path(self._incidents_file or self._executions_file or self._cron_dir / "executions.db"))

    @cached_property
    def delivery(self) -> SQLiteCronDelivery:
        return SQLiteCronDelivery(Path(self._deliveries_file or self._cron_dir / "deliveries.db"))

    @cached_property
    def notepad(self) -> SQLiteCronNotepad:
        return SQLiteCronNotepad(Path(self._notepad_file or self._cron_dir / "notepad.db"))

    @cached_property
    def occurrences(self) -> FileCronOccurrences:
        return FileCronOccurrences(self._cron_dir)

"""The legacy stale-schedule catch-up counter marker."""

from pathlib import Path


class FileCronOccurrences:
    def __init__(self, cron_dir: Path) -> None:
        self._cron_dir = cron_dir
        self._path = cron_dir / "catch_up_occurrences"

    def catch_up_count(self) -> int:
        try:
            return max(0, int(self._path.read_text(encoding="utf-8-sig").strip()))
        except (OSError, ValueError):
            return 0

    def record_catch_up(self) -> None:
        from cron.jobs import _ensure_cron_dir, _secure_dir
        from utils import atomic_write_text

        try:
            count = self.catch_up_count() + 1
            output = self._cron_dir / "output"
            _ensure_cron_dir(self._cron_dir)
            _ensure_cron_dir(output)
            _secure_dir(self._cron_dir)
            _secure_dir(output)
            atomic_write_text(self._path, str(count), tmp_prefix=".count_", mode=0o600)
        except OSError:
            pass

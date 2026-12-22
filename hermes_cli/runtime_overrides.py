from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from hermes_constants import PROFILE_ID_RE
from hermes_cli.config_backend import ConfigValueError, ConfigWriteError


@dataclass(frozen=True)
class OverrideSnapshot:
    version: int
    document: dict[str, Any]


class OverrideConflict(ConfigWriteError):
    def __init__(self) -> None:
        super().__init__("Runtime overrides changed; re-read before retrying", code="override_conflict")


class RuntimeOverrideStore(Protocol):
    def read(self, profile: str) -> OverrideSnapshot: ...

    def compare_and_set(self, profile: str, version: int, document: dict[str, Any]) -> OverrideSnapshot: ...


def open_override_store(driver: str = "filesystem", *, root: Path) -> RuntimeOverrideStore:
    if driver == "filesystem":
        return _FilesystemOverrideStore(Path(root))
    raise ValueError(f"unknown runtime override driver: {driver!r}")


class _FilesystemOverrideStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, profile: str) -> Path:
        if not PROFILE_ID_RE.fullmatch(profile):
            raise ValueError("invalid runtime override profile")
        return self.root / f"{profile}.json"

    def read(self, profile: str) -> OverrideSnapshot:
        try:
            text = self._path(profile).read_text(encoding="utf-8")
        except FileNotFoundError:
            return OverrideSnapshot(0, {})
        try:
            record = json.loads(text)
            version, document = record["version"], record["document"]
            if type(version) is not int or version < 1 or not isinstance(document, dict):
                raise ValueError
        except (KeyError, TypeError, ValueError):
            raise OSError("Invalid runtime override record") from None
        return OverrideSnapshot(version, document)

    def compare_and_set(self, profile: str, version: int, document: dict[str, Any]) -> OverrideSnapshot:
        from hermes_cli.auth import _file_lock
        from plugins.config_backends.remote.values import secret_literal_path, to_wire
        from utils import atomic_write_text

        if not isinstance(document, dict):
            raise ConfigValueError("Runtime overrides must be a mapping")
        document = to_wire(document)
        if secret_literal_path((), document) is not None:
            raise ConfigValueError("Use secret references, not literal credentials, in runtime overrides")
        path = self._path(profile)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with _file_lock(path.with_suffix(".lock"), threading.local(), 15, "Runtime override lock timed out"):
            if self.read(profile).version != version:
                raise OverrideConflict()
            record = {"version": version + 1, "document": document}
            atomic_write_text(path, json.dumps(record, allow_nan=False), mode=0o600, fsync_dir=True)
        return OverrideSnapshot(version + 1, document)

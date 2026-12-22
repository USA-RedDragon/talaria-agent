from __future__ import annotations

import os
import re
from pathlib import Path

from agent.secret_sources.base import ErrorKind, FetchResult, SecretSource, get_source_environment, is_valid_env_name

_FILES_ENV = "HERMES_SECRET_FILES_DIR"
_FILE_KEY = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")


class _MappedSecretSource(SecretSource):
    def fetch(self, cfg: dict, home_path: Path) -> FetchResult:
        mapping = cfg.get("env_map") if isinstance(cfg, dict) else None
        if not isinstance(mapping, dict) or not mapping:
            return FetchResult().fail("Configure a nonempty env_map", ErrorKind.NOT_CONFIGURED)
        values = {}
        for dest, ref in mapping.items():
            if not isinstance(dest, str) or not is_valid_env_name(dest) or not isinstance(ref, str):
                return FetchResult().fail("Invalid secret mapping", ErrorKind.REF_INVALID)
            try:
                value = self._read(ref, home_path)
            except (ValueError, RuntimeError):
                return FetchResult().fail("Invalid secret reference", ErrorKind.REF_INVALID)
            except FileNotFoundError:
                value = None
            except OSError:
                return FetchResult().fail("Cannot read projected secret", ErrorKind.REF_INVALID)
            if not value:
                return FetchResult().fail("A projected secret is missing or empty", ErrorKind.EMPTY_VALUE)
            values[dest] = value
        return FetchResult(secrets=values)


class _MountedSecretSource(_MappedSecretSource):
    name = "mounted"
    label = "Mounted secrets"

    def _read(self, name: str, home: Path) -> str:
        from hermes_constants import PROFILE_ID_RE, get_process_hermes_home, profile_name_for_home

        if not _FILE_KEY.fullmatch(name):
            raise ValueError
        root_option = os.environ.get(_FILES_ENV, "")
        root = Path(root_option)
        if not root.is_absolute():
            raise ValueError
        if home == get_process_hermes_home():
            profile = os.environ.get("HERMES_PROFILE_NAME") or profile_name_for_home(home) or "default"
        else:
            profile = profile_name_for_home(home)
        if not profile or not PROFILE_ID_RE.fullmatch(profile):
            raise ValueError
        profile_dir = root.resolve() / profile
        if profile_dir.is_symlink() or not (profile_dir / name).resolve().is_relative_to(profile_dir):
            raise ValueError
        return (profile_dir / name).read_text(encoding="utf-8")


class _EnvironmentSecretSource(_MappedSecretSource):
    name = "env"
    label = "Environment secrets"

    def _read(self, name: str, home: Path) -> str | None:
        if not is_valid_env_name(name):
            raise ValueError
        return get_source_environment().get(name)


def open_secret_source(driver: str) -> SecretSource:
    if driver == "mounted":
        return _MountedSecretSource()
    if driver == "env":
        return _EnvironmentSecretSource()
    raise ValueError(f"unknown secret source driver: {driver!r}")

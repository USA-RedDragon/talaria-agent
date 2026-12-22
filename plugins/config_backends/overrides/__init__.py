from __future__ import annotations

import contextvars
import os
from contextlib import contextmanager
from pathlib import Path

from hermes_cli.config_backend import Changes, ConfigBackendUnavailable, FileBackend
from hermes_cli.runtime_overrides import OverrideSnapshot, open_override_store

_ROOT_ENV = "HERMES_RUNTIME_OVERRIDES_DIR"
_DRIVER_ENV = "HERMES_RUNTIME_OVERRIDES_DRIVER"
_active = contextvars.ContextVar("runtime_override_transaction", default=None)


class _OverridesBackend(FileBackend):
    name = "overrides"

    def _scope(self, home: Path) -> str:
        from hermes_cli.profiles import current_profile_name
        from hermes_constants import get_hermes_home, profile_name_for_home

        if home == get_hermes_home():
            return current_profile_name("default") or "default"
        if profile := profile_name_for_home(home):
            return profile
        raise ConfigBackendUnavailable("Cannot identify the profile for runtime overrides")

    def _store(self):
        root = os.environ.get(_ROOT_ENV, "")
        if not root or not Path(root).is_absolute():
            raise ConfigBackendUnavailable(f"{_ROOT_ENV} must be an absolute path")
        driver = os.environ.get(_DRIVER_ENV, "filesystem")
        try:
            return open_override_store(driver, root=Path(root))
        except ValueError as exc:
            raise ConfigBackendUnavailable(str(exc)) from None

    def _read(self, home: Path) -> OverrideSnapshot:
        profile = self._scope(home)
        transaction = _active.get()
        if transaction is not None and transaction[0] == profile:
            return transaction[1]
        return self._store().read(profile)

    @contextmanager
    def write_transaction(self, home: Path):
        profile = self._scope(home)
        current = _active.get()
        if current is not None and current[0] == profile:
            yield
            return
        token = _active.set((profile, self._store().read(profile)))
        try:
            yield
        finally:
            _active.reset(token)

    def read_user_doc(self, home: Path):
        from copy import deepcopy

        return deepcopy(self._read(home).document)

    read_user_doc_readonly = read_user_doc

    def version(self, home: Path) -> tuple:
        return (self._read(home).version,)

    def cache_version(self, home: Path, version: tuple) -> tuple:
        return (self.name, self._scope(home), os.environ.get(_ROOT_ENV), *version)

    def exists(self, home: Path) -> bool:
        return bool(self._read(home).version)

    def probe_readable(self, home: Path) -> None:
        self._read(home)

    def write_changes(self, home: Path, changes: Changes) -> None:
        from copy import deepcopy

        from hermes_cli.config import _set_nested, _unset_nested

        profile = self._scope(home)
        current = self._read(home)
        document = deepcopy(current.document if changes.document is None else changes.document)
        for key, value in changes.set.items():
            _set_nested(document, key, value)
        for key in changes.unset:
            _unset_nested(document, key)
        committed = self._store().compare_and_set(profile, current.version, document)
        transaction = _active.get()
        if transaction is not None and transaction[0] == profile:
            _active.set((profile, committed))

    def supports_file_tooling(self) -> bool:
        return False

    def boot(self, home: Path) -> None:
        self._read(home)

    def apply_in_memory(self, home: Path, doc: dict) -> None:
        return None

    def deployment_env_names(self) -> frozenset:
        return frozenset({_ROOT_ENV, _DRIVER_ENV})

    bootstrap_env_names = deployment_env_names

    def describe(self, home: Path) -> str:
        return f"runtime overrides ({self._scope(home)})"

    destination = describe


_backend = _OverridesBackend()


def get_backend():
    return _backend

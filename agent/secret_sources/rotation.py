from __future__ import annotations

import asyncio
import base64
import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

from hermes_cli.deployment_identity import PodIdentity, pod_identity
from hermes_constants import PROFILE_ID_RE, get_process_hermes_home


@dataclass(frozen=True)
class CredentialSlot:
    provider: str
    account: str


@dataclass(frozen=True)
class CredentialSnapshot:
    version: int
    payload: bytes | None = field(repr=False)
    owner: PodIdentity | None = None


class RotationConflict(RuntimeError):
    """The slot is already fenced, is empty, or has changed since the read."""


class RotationFailed(RuntimeError):
    """The exchange or its commit failed; the old grant must not be used."""


class RotatingCredentialSource(Protocol):
    async def read(self, slot: CredentialSlot) -> CredentialSnapshot: ...

    async def provision(self, slot: CredentialSlot, version: int, payload: bytes) -> CredentialSnapshot:
        """Install freshly obtained credentials. Never use this to replay a quarantined grant."""
        ...

    async def rotate(self, slot: CredentialSlot, version: int,
                     exchange: Callable[[bytes], bytes]) -> CredentialSnapshot:
        """Fence before calling the blocking exchange; commit before returning its result."""
        ...


def open_rotating_credentials(driver: str = "filesystem", *, root: Path | None = None,
                              owner: PodIdentity | None = None) -> RotatingCredentialSource:
    if driver != "filesystem":
        raise ValueError(f"unknown rotating credential driver: {driver!r}")
    if root is None:
        configured = os.environ.get("HERMES_ROTATING_CREDENTIALS_DIR")
        if configured:
            root = Path(configured)
            if not root.is_absolute():
                raise ValueError("HERMES_ROTATING_CREDENTIALS_DIR must be absolute")
        else:
            root = get_process_hermes_home() / "runtime" / "rotating-credentials"
    return _FilesystemRotatingCredentials(Path(root), owner or pod_identity())


class _FilesystemRotatingCredentials:
    def __init__(self, root: Path, owner: PodIdentity) -> None:
        self._root = root
        self._owner = owner

    def _path(self, slot: CredentialSlot) -> Path:
        if not PROFILE_ID_RE.fullmatch(slot.provider) or not PROFILE_ID_RE.fullmatch(slot.account):
            raise ValueError("invalid rotating credential slot")
        return self._root / f"{slot.provider}.{slot.account}.json"

    def _read(self, path: Path) -> CredentialSnapshot:
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return CredentialSnapshot(0, None)
        try:
            record = json.loads(text)
            version = record["version"]
            if type(version) is not int or version < 1:
                raise ValueError
            owner = record["owner"]
            payload = record["payload"]
            if owner is not None:
                if payload is not None or not all(isinstance(owner[k], str) and owner[k] for k in ("pod_id", "epoch")):
                    raise ValueError
                return CredentialSnapshot(version, None, PodIdentity(owner["pod_id"], owner["epoch"]))
            decoded = base64.b64decode(payload, validate=True)
            if not decoded:
                raise ValueError
            return CredentialSnapshot(version, decoded)
        except (KeyError, TypeError, ValueError):
            raise RotationFailed("Credential slot record is invalid") from None

    def _write(self, path: Path, snapshot: CredentialSnapshot) -> CredentialSnapshot:
        from utils import atomic_json_write

        owner = snapshot.owner
        atomic_json_write(path, {
            "version": snapshot.version,
            "payload": base64.b64encode(snapshot.payload).decode("ascii") if snapshot.payload else None,
            "owner": {"pod_id": owner.pod_id, "epoch": owner.epoch} if owner is not None else None,
        }, mode=0o600, fsync_dir=True)
        return snapshot

    def _lock(self, path: Path):
        from hermes_cli.auth import _file_lock

        self._root.mkdir(mode=0o700, parents=True, exist_ok=True)
        return _file_lock(path.with_suffix(".lock"), threading.local(), 15, "Credential slot lock timed out")

    async def read(self, slot: CredentialSlot) -> CredentialSnapshot:
        return await asyncio.to_thread(self._read, self._path(slot))

    def _provision(self, path: Path, version: int, payload: bytes) -> CredentialSnapshot:
        if not isinstance(payload, bytes) or not payload:
            raise ValueError("A nonempty credential payload is required")
        with self._lock(path):
            if self._read(path).version != version:
                raise RotationConflict("Credential slot changed; re-read it before provisioning")
            return self._write(path, CredentialSnapshot(version + 1, payload))

    async def provision(self, slot: CredentialSlot, version: int, payload: bytes) -> CredentialSnapshot:
        return await asyncio.to_thread(self._provision, self._path(slot), version, payload)

    def _check_current(self, path: Path, version: int) -> bytes:
        current = self._read(path)
        if current.version != version or current.owner is not None or current.payload is None:
            raise RotationConflict("Credential slot is stale, missing, or already fenced")
        return current.payload

    def _rotate(self, path: Path, version: int, exchange: Callable[[bytes], bytes]) -> CredentialSnapshot:
        self._check_current(path, version)
        with self._lock(path):
            current = self._check_current(path, version)
            claim = self._write(path, CredentialSnapshot(version + 1, None, self._owner))
            try:
                replacement = exchange(current)
                if not isinstance(replacement, bytes) or not replacement or replacement == current:
                    raise ValueError
                if self._read(path) != claim:
                    raise RotationConflict("Credential slot fence changed")
                return self._write(path, CredentialSnapshot(claim.version + 1, replacement))
            except Exception:
                pass
            raise RotationFailed("Credential refresh could not be committed; re-authentication is required")

    async def rotate(self, slot: CredentialSlot, version: int,
                     exchange: Callable[[bytes], bytes]) -> CredentialSnapshot:
        return await asyncio.to_thread(self._rotate, self._path(slot), version, exchange)

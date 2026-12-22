from __future__ import annotations

import os
import socket
import uuid
from dataclasses import dataclass


@dataclass(frozen=True)
class PodIdentity:
    """Replica/process identity, distinct from an authority store's monotonic fence."""

    pod_id: str
    epoch: str


_process_identities: dict[int, PodIdentity] = {}


def pod_identity() -> PodIdentity:
    pid = os.getpid()
    if identity := _process_identities.get(pid):
        return identity
    uid = os.environ.get("HERMES_POD_UID", "").strip()
    return _process_identities.setdefault(pid, PodIdentity(uid or socket.gethostname(), uuid.uuid4().hex))

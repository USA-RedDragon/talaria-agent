"""``gateway.restart_ticket_handover`` (false = off): socket tickets outlive a restart handover.

A Webapp client mints a one-use socket ticket (``POST /api/webapp/socket-ticket``), then dials with it.
Tickets live in the minting process (``hermes_cli.dashboard_auth.ws_tickets``). When a rolling update
hands the profile to the next gateway between the mint and the dial, the dial reaches the new gateway,
either through the old listener's relay (``restart_listener_relay_seconds``) or forwarded after a hold
(``restart_listener_hold_seconds``), and the new gateway refuses a ticket it never minted.

With this key the stopping gateway writes the tickets it minted that are still unused and valid to
``$HERMES_HOME/.ws-ticket-handover.json`` (mode 0600) just before it releases the profile, and the
gateway that takes the profile over loads them before its listener opens and removes the file. A dial
the stopping gateway holds for the next one has not redeemed its ticket, so it is among them. Every
ticket keeps its expiry (30 s after its mint) and stays single-use: once the stop began the old gateway
mints and redeems none (both are held and forwarded).
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

FILE_NAME = ".ws-ticket-handover.json"
# A file older than this is from an earlier handover, not the one this gateway takes over from.
MAX_AGE_S = 60.0


def enabled(config: Any) -> bool:
    return bool(getattr(config, "restart_ticket_handover", False))


def _path(home) -> Path:
    return Path(home) / FILE_NAME


def export_tickets(home) -> int:
    """Write the valid tickets of this process for the next gateway; returns how many."""
    from hermes_cli.dashboard_auth import ws_tickets
    now = int(time.time())
    with ws_tickets._lock:
        tickets = {t: [exp, info] for t, (exp, info) in ws_tickets._tickets.items() if exp >= now}
    path = _path(home)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump({"written_at": time.time(), "tickets": tickets}, fh)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return len(tickets)


def import_tickets(home) -> int:
    """Load the tickets the previous gateway handed over, once; returns how many were still valid."""
    path = _path(home)
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return 0
    finally:
        path.unlink(missing_ok=True)
    try:
        doc = json.loads(raw)
        written_at = float(doc["written_at"])
        tickets = dict(doc["tickets"])
    except (ValueError, KeyError, TypeError):
        logger.warning("Ignoring an unreadable socket ticket handover file")
        return 0
    if abs(time.time() - written_at) > MAX_AGE_S:
        return 0
    from hermes_cli.dashboard_auth import ws_tickets
    now = int(time.time())
    loaded = 0
    with ws_tickets._lock:
        for ticket, entry in tickets.items():
            try:
                expires_at, info = int(entry[0]), dict(entry[1])
            except (ValueError, TypeError, IndexError):
                continue
            if expires_at >= now and isinstance(ticket, str) and ticket:
                ws_tickets._tickets.setdefault(ticket, (expires_at, info))
                loaded += 1
    return loaded


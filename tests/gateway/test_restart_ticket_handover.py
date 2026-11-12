"""gateway.restart_ticket_handover: socket tickets outlive a restart handover."""

import json
import os
import stat
import time
from types import SimpleNamespace

import pytest

from gateway import ticket_handover
from gateway.config import GatewayConfig
from hermes_cli.dashboard_auth import ws_tickets


@pytest.fixture(autouse=True)
def _fresh_tickets():
    ws_tickets._reset_for_tests()
    yield
    ws_tickets._reset_for_tests()


def _mint():
    return ws_tickets.mint_ticket(user_id="u", provider="basic", extra={"socket": "gateway"})


def test_config_key_defaults_off():
    assert GatewayConfig().restart_ticket_handover is False
    assert GatewayConfig.from_dict({"restart_ticket_handover": True}).restart_ticket_handover is True
    assert ticket_handover.enabled(GatewayConfig()) is False


def test_unused_tickets_reach_the_next_gateway_once(tmp_path):
    used, kept = _mint(), _mint()
    ws_tickets.consume_ticket(used)
    assert ticket_handover.export_tickets(tmp_path) == 1
    path = tmp_path / ticket_handover.FILE_NAME
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600

    ws_tickets._reset_for_tests()  # the next process starts with none
    assert ticket_handover.import_tickets(tmp_path) == 1
    assert not path.exists()
    info = ws_tickets.consume_ticket(kept)
    assert info["user_id"] == "u" and info["socket"] == "gateway"
    with pytest.raises(ws_tickets.TicketInvalid):
        ws_tickets.consume_ticket(kept)  # still single-use
    with pytest.raises(ws_tickets.TicketInvalid):
        ws_tickets.consume_ticket(used)
    assert ticket_handover.import_tickets(tmp_path) == 0  # the file is gone


def test_expired_tickets_and_old_files_are_dropped(tmp_path):
    now = int(time.time())
    path = tmp_path / ticket_handover.FILE_NAME
    path.write_text(json.dumps({"written_at": time.time(), "tickets": {
        "live": [now + 20, {"user_id": "u", "provider": "p"}], "dead": [now - 1, {"user_id": "u"}]}}))
    assert ticket_handover.import_tickets(tmp_path) == 1
    assert ws_tickets.consume_ticket("live")["user_id"] == "u"

    path.write_text(json.dumps({"written_at": time.time() - 3600, "tickets": {
        "old": [now + 20, {"user_id": "u", "provider": "p"}]}}))
    assert ticket_handover.import_tickets(tmp_path) == 0
    assert not path.exists()
    path.write_text("not json")
    assert ticket_handover.import_tickets(tmp_path) == 0
    assert not path.exists()


def test_bootstrap_hooks_follow_the_key(tmp_path, monkeypatch):
    from gateway import run_bootstrap
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("gateway.run.get_hermes_home", lambda: tmp_path)
    _mint()
    path = tmp_path / ticket_handover.FILE_NAME

    off = SimpleNamespace(config=GatewayConfig(), _restart_requested=True)
    run_bootstrap._export_tickets_for_successor(off)
    assert not path.exists()
    on = GatewayConfig.from_dict({"restart_ticket_handover": True})
    run_bootstrap._export_tickets_for_successor(SimpleNamespace(config=on, _restart_requested=False))
    assert not path.exists()  # not a restart: nobody takes over
    run_bootstrap._export_tickets_for_successor(SimpleNamespace(config=on, _restart_requested=True))
    assert path.exists()

    ws_tickets._reset_for_tests()
    run_bootstrap._import_handed_over_tickets(GatewayConfig())
    assert path.exists() and not ws_tickets._tickets  # off: left alone
    run_bootstrap._import_handed_over_tickets(on)
    assert not path.exists() and len(ws_tickets._tickets) == 1

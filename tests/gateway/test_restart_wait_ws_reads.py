"""gateway.restart_wait_ws_reads: a front end's read-only WebSocket verbs are answered during a restart's
after-turn wait instead of runtime_draining."""
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, load_gateway_config
from gateway.drain_control import RESTART_WAIT_WS_METHODS, RESTART_WAIT_WS_READS, ws_method_refused_while_draining


def test_off_by_default():
    assert GatewayConfig().restart_wait_ws_reads is False
    assert GatewayConfig.from_dict({"gateway": {"restart_wait_ws_reads": True}}).restart_wait_ws_reads is True


def test_config_yaml_key_reaches_the_runner_config(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("gateway:\n  restart_wait_ws_reads: true\n", encoding="utf-8")
    assert load_gateway_config().restart_wait_ws_reads is True


def _runner(reads, draining=True):
    return SimpleNamespace(_draining=draining, config=GatewayConfig(restart_wait_ws_reads=reads))


@pytest.mark.parametrize("method", sorted(RESTART_WAIT_WS_READS))
def test_reads_are_answered_only_with_the_key(method):
    assert ws_method_refused_while_draining(_runner(False), method)
    assert not ws_method_refused_while_draining(_runner(True), method)


@pytest.mark.parametrize("method", ["subagent.steer", "subagent.interrupt", "process.kill", "process.stop",
                                    "config.set", "delegation.pause", "session.mutate", "slash.exec",
                                    "prompt.background", "reload.mcp"])
def test_writes_are_still_refused(method):
    assert ws_method_refused_while_draining(_runner(True), method)


def test_the_wait_verbs_and_a_running_owner_are_unchanged():
    for method in RESTART_WAIT_WS_METHODS:
        assert not ws_method_refused_while_draining(_runner(False), method)
    assert not ws_method_refused_while_draining(_runner(True, draining=False), "config.set")
    assert not ws_method_refused_while_draining(SimpleNamespace(_draining=False), "subagent.list")
    assert ws_method_refused_while_draining(SimpleNamespace(_draining=True), "subagent.list")


def test_every_listed_read_is_a_registered_verb():
    from tui_gateway.contracts.registry import METHODS
    from gateway.session_stored_reads import handlers as stored_reads
    owner_only = set(stored_reads(None))  # served by the owner's stored reads, not a contract method
    missing = [m for m in RESTART_WAIT_WS_READS if m not in METHODS and m not in owner_only]
    assert not missing, missing

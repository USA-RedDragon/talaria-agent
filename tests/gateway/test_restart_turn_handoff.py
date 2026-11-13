"""gateway.restart_turn_handoff: a restart hands running turns to the next gateway instead of waiting."""
import asyncio
import json
import os
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway import turn_handoff
from gateway.config import GatewayConfig, load_gateway_config
from gateway.run import GatewayRunner
from gateway.run_shutdown import GatewayShutdownMixin
from tests.gateway.restart_test_helpers import make_restart_runner


@pytest.fixture(autouse=True)
def _not_handing_off(monkeypatch):
    monkeypatch.setattr(turn_handoff, "_handing_off", False)


def test_restart_notice_says_the_turn_continues_while_handing_off():
    from gateway.run import _INTERRUPT_REASON_GATEWAY_RESTART
    from gateway.session_settlement_recovery import RESTART_INTERRUPT_NOTICE, owner_stop_notice
    captured = {"result": {"interrupt_message": _INTERRUPT_REASON_GATEWAY_RESTART}}
    assert owner_stop_notice(captured, "interrupted") == RESTART_INTERRUPT_NOTICE
    turn_handoff._handing_off = True
    assert owner_stop_notice(captured, "interrupted") == turn_handoff.HANDOFF_NOTICE


def test_off_by_default():
    assert GatewayConfig().restart_turn_handoff is False
    assert GatewayConfig().restart_turn_handoff_wait_seconds == 0.0
    cfg = GatewayConfig.from_dict({"gateway": {"restart_turn_handoff": True,
                                               "restart_turn_handoff_wait_seconds": 7}})
    assert cfg.restart_turn_handoff is True
    assert cfg.restart_turn_handoff_wait_seconds == 7.0
    assert GatewayConfig.from_dict({"gateway": {"restart_turn_handoff_wait_seconds": -1}}
                                   ).restart_turn_handoff_wait_seconds == 0.0


def test_config_yaml_keys_reach_the_runner_config(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "gateway:\n  restart_turn_handoff: true\n  restart_turn_handoff_wait_seconds: 3\n", encoding="utf-8")
    cfg = load_gateway_config()
    assert cfg.restart_turn_handoff is True
    assert cfg.restart_turn_handoff_wait_seconds == 3.0


def test_enabled_only_for_a_restart():
    runner = SimpleNamespace(config=GatewayConfig(restart_turn_handoff=True), _restart_requested=False)
    assert turn_handoff.enabled(runner) is False
    runner._restart_requested = True
    assert turn_handoff.enabled(runner) is True
    runner.config = GatewayConfig()
    assert turn_handoff.enabled(runner) is False


@pytest.mark.asyncio
async def test_restart_does_not_wait_for_a_running_turn_with_the_key():
    runner, _adapter = make_restart_runner()
    runner.config.restart_turn_handoff = True
    runner.stop = AsyncMock()
    runner._restart_after_turn_timeout = 540.0
    runner._running_agents["agent:main:local:dm:s1"] = MagicMock()

    started = time.monotonic()
    assert runner.request_drain_restart(detached=False, via_service=True) is True
    await asyncio.wait_for(runner._restart_task, timeout=2.0)

    assert time.monotonic() - started < 1.0
    runner.stop.assert_awaited_once_with(restart=True, detached_restart=False, service_restart=True)
    assert runner._running_agents  # still running: the stop hands it over


@pytest.mark.asyncio
async def test_restart_waits_only_the_handoff_wait():
    runner, _adapter = make_restart_runner()
    runner.config.restart_turn_handoff = True
    runner.config.restart_turn_handoff_wait_seconds = 0.3
    runner.stop = AsyncMock()
    runner._restart_after_turn_timeout = 540.0
    runner._running_agents["agent:main:local:dm:s1"] = MagicMock()

    started = time.monotonic()
    assert runner.request_drain_restart(detached=False, via_service=True) is True
    await asyncio.sleep(0.1)
    runner.stop.assert_not_awaited()
    await asyncio.wait_for(runner._restart_task, timeout=2.0)
    assert 0.25 <= time.monotonic() - started < 1.5
    runner.stop.assert_awaited_once()


@pytest.mark.asyncio
async def test_without_the_key_the_restart_still_waits_for_the_turn():
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    runner._restart_after_turn_timeout = 540.0
    runner._running_agents["agent:main:local:dm:s1"] = MagicMock()

    assert runner.request_drain_restart(detached=False, via_service=True) is True
    await asyncio.sleep(0.3)
    runner.stop.assert_not_awaited()
    runner._restart_task.cancel()
    await asyncio.gather(runner._restart_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_stop_drains_chat_turns_with_no_budget_under_the_handoff(monkeypatch):
    runner, _adapter = make_restart_runner()
    runner._restart_requested = True
    runner.config.restart_turn_handoff = True
    runner._restart_drain_timeout = 30.0
    seen = []

    async def drain(timeout, cron_timeout=None):
        seen.append((timeout, cron_timeout))
        return {}, True

    runner._drain_active_agents = drain
    ctx = GatewayRunner._StopContext(deferred_count=lambda: 0)
    ctx.started_at = time.monotonic()
    await GatewayRunner._stop_drain_active_work(runner, 30.0, ctx, agent_timeout=0.0)
    assert seen[0][0] == 0.0
    assert seen[0][1] >= 30.0  # cron and API runs keep their floor
    seen.clear()
    await GatewayRunner._stop_drain_active_work(runner, 30.0, ctx)
    assert seen[0][0] == 30.0


@pytest.mark.asyncio
@pytest.mark.parametrize("handing_off", [True, False])
async def test_handed_off_agent_is_released_under_the_restart_cleanup_cap(monkeypatch, handing_off):
    runner, _adapter = make_restart_runner()
    runner._restart_requested = True
    runner.config.restart_agent_cleanup_seconds = 5
    turn_handoff._handing_off = handing_off
    runner._flush_agent_transcript_at_shutdown = MagicMock()
    runner._finalize_session_off_loop = AsyncMock(return_value=[])
    runner._deliver_session_end_messages = AsyncMock()
    runner._cleanup_agent_resources_off_loop = AsyncMock()
    flush = AsyncMock()
    defer = MagicMock()
    monkeypatch.setattr(GatewayShutdownMixin, "_flush_agent_memory_off_loop", flush)
    monkeypatch.setattr(GatewayShutdownMixin, "_defer_memory_shutdowns", defer)
    agent = MagicMock()
    await GatewayRunner._finalize_shutdown_agents(runner, {"agent:main:local:dm:s1": agent})
    kwargs = runner._cleanup_agent_resources_off_loop.await_args.kwargs
    if handing_off:
        assert kwargs["timeout"] == 5.0
        flush.assert_awaited_once()
        defer.assert_called_once()
    else:
        assert "timeout" not in kwargs
        flush.assert_not_awaited()
        defer.assert_not_called()


def _authority(sessions, profile_id="default"):
    return SimpleNamespace(profile_id=profile_id, sessions=sessions)


def _live(route, execution):
    return SimpleNamespace(route=route, event_stream=SimpleNamespace(execution=execution), source=None)


def test_export_names_only_running_canonical_turns(tmp_path, monkeypatch):
    sessions = {
        "s1": _live("agent:main:local:dm:s1", {"authority_epoch": 3, "execution_generation": 7, "admission_id": "a1"}),
        "s2": _live("agent:main:local:dm:s2", {"authority_epoch": 3, "admission_id": "a2"}),  # queued, not claimed
        "s3": _live("agent:main:local:dm:s3", {}),
    }
    runner = SimpleNamespace(session_authorities=None, session_authority=_authority(sessions))
    assert turn_handoff.export_turns(runner, tmp_path) == 1
    path = tmp_path / turn_handoff.FILE_NAME
    assert (os.stat(path).st_mode & 0o777) == 0o600
    turns = turn_handoff.take_turns(tmp_path)
    assert turns == [{"profile_id": "default", "session_id": "s1", "route": "agent:main:local:dm:s1",
                      "admission_id": "a1", "generation": 7}]
    assert not path.exists()
    assert turn_handoff.take_turns(tmp_path) == []  # once


def test_export_writes_nothing_when_no_turn_runs(tmp_path):
    runner = SimpleNamespace(session_authorities=None, session_authority=_authority({}))
    assert turn_handoff.export_turns(runner, tmp_path) == 0
    assert not (tmp_path / turn_handoff.FILE_NAME).exists()


def test_stale_or_damaged_file_is_ignored_and_removed(tmp_path):
    path = tmp_path / turn_handoff.FILE_NAME
    path.write_text(json.dumps({"written_at": time.time() - 3600, "turns": [
        {"session_id": "s1", "route": "r"}]}), encoding="utf-8")
    assert turn_handoff.take_turns(tmp_path) == []
    assert not path.exists()
    path.write_text("{not json", encoding="utf-8")
    assert turn_handoff.take_turns(tmp_path) == []
    assert not path.exists()


def test_stop_exports_before_the_interrupt(tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.run.get_hermes_home", lambda: tmp_path)
    sessions = {"s1": _live("agent:main:local:dm:s1", {"execution_generation": 1, "admission_id": "a1"})}
    runner = SimpleNamespace(config=GatewayConfig(restart_turn_handoff=True), _restart_requested=True,
                             session_authorities=None, session_authority=_authority(sessions))
    GatewayRunner._export_handed_off_turns(runner)
    assert (tmp_path / turn_handoff.FILE_NAME).exists()
    (tmp_path / turn_handoff.FILE_NAME).unlink()
    runner._restart_requested = False  # a plain shutdown hands nothing over
    GatewayRunner._export_handed_off_turns(runner)
    assert not (tmp_path / turn_handoff.FILE_NAME).exists()


class _FakeAuthority:
    def __init__(self, rows, live):
        self.profile_id = "default"
        self.db = object()
        self.rows = rows
        self.sessions = live
        self.resolved = []

    async def resolve_unknown_as_owner(self, ref, admission_id, generation, *, notice=None):
        self.resolved.append((ref.session_id, admission_id, generation))
        self.rows[admission_id] = {**self.rows[admission_id], "status": "terminal", "outcome": "interrupted"}


def _write(tmp_path, turns):
    (tmp_path / turn_handoff.FILE_NAME).write_text(
        json.dumps({"written_at": time.time(), "turns": turns}), encoding="utf-8")


@pytest.mark.asyncio
async def test_takeover_queues_one_continuation_per_interrupted_turn(tmp_path, monkeypatch):
    rows = {
        "a1": {"admission_id": "a1", "status": "terminal", "outcome": "interrupted", "generation": 7},
        "a2": {"admission_id": "a2", "status": "unknown", "outcome": None, "generation": 2},
        "a3": {"admission_id": "a3", "status": "terminal", "outcome": "completed", "generation": 4},
    }
    source = SimpleNamespace(platform="local")
    live = {sid: SimpleNamespace(source=source, route=f"agent:main:local:dm:{sid}") for sid in ("s1", "s2", "s3")}
    authority = _FakeAuthority(rows, live)
    runner = SimpleNamespace(config=GatewayConfig(restart_turn_handoff=True), session_authorities=None,
                             session_authority=authority, _adapter_for_source=lambda src: "adapter",
                             _delivery_adapter_for=lambda src: "not the owner")
    monkeypatch.setattr(turn_handoff, "_admission", lambda authority, admission_id: rows.get(admission_id))
    monkeypatch.setattr("gateway.session_local_recovery.restore_completion_route", lambda runner, key: None)
    wakes = []

    async def wake(runner, adapter, src, text, producer, metadata=None):
        assert adapter == "adapter"
        wakes.append((src, text, producer, metadata))
        return True

    monkeypatch.setattr("gateway.session_automation.admit_route_wake", wake)
    _write(tmp_path, [{"profile_id": "default", "session_id": sid, "route": f"agent:main:local:dm:{sid}",
                       "admission_id": aid, "generation": rows[aid]["generation"]}
                      for sid, aid in (("s1", "a1"), ("s2", "a2"), ("s3", "a3"))])

    assert await turn_handoff.continue_handed_off_turns(runner, tmp_path) == 2
    assert authority.resolved == [("s2", "a2", 2)]  # the one its owner could not settle
    assert len(wakes) == 2 and all(w[2] == turn_handoff.PRODUCER for w in wakes)
    assert wakes[0][1] == turn_handoff.CONTINUATION_TEXT
    # The wake's metadata passes the automation admission's own validation (a closed key set and card kinds).
    from gateway.session_automation import _AUTOMATION_METADATA, automation_display_metadata
    for wake_args in wakes:
        assert set(wake_args[3]) <= _AUTOMATION_METADATA
        assert automation_display_metadata(wake_args[3])["display_text"] == turn_handoff.DISPLAY_TEXT
    assert not (tmp_path / turn_handoff.FILE_NAME).exists()
    record = json.loads((tmp_path / turn_handoff.RESULT_FILE_NAME).read_text(encoding="utf-8"))
    assert [t["result"] for t in record["turns"]] == ["continued", "continued", "finished"]


@pytest.mark.asyncio
async def test_takeover_without_the_key_leaves_the_file(tmp_path):
    _write(tmp_path, [{"session_id": "s1", "route": "r", "admission_id": "a1"}])
    runner = SimpleNamespace(config=GatewayConfig())
    assert await turn_handoff.continue_handed_off_turns(runner, tmp_path) == 0
    assert (tmp_path / turn_handoff.FILE_NAME).exists()


@pytest.mark.asyncio
async def test_takeover_skips_another_profile_and_survives_a_failure(tmp_path, monkeypatch):
    rows = {"a1": {"admission_id": "a1", "status": "terminal", "outcome": "interrupted", "generation": 1}}
    authority = _FakeAuthority(rows, {"s1": SimpleNamespace(source=SimpleNamespace(), route="r1")})
    runner = SimpleNamespace(config=GatewayConfig(restart_turn_handoff=True), session_authorities=None,
                             session_authority=authority, _delivery_adapter_for=lambda src: None)
    monkeypatch.setattr(turn_handoff, "_admission", lambda authority, admission_id: rows.get(admission_id))
    monkeypatch.setattr("gateway.session_local_recovery.restore_completion_route", lambda runner, key: None)

    async def wake(*args, **kwargs):
        raise RuntimeError("refused")

    monkeypatch.setattr("gateway.session_automation.admit_route_wake", wake)
    _write(tmp_path, [{"profile_id": "other", "session_id": "s9", "route": "r9", "admission_id": "a9"},
                      {"profile_id": "default", "session_id": "s1", "route": "r1", "admission_id": "a1"}])
    assert await turn_handoff.continue_handed_off_turns(runner, tmp_path) == 0

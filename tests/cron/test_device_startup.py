import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from cron import scheduler
from gateway.session_context import bound_session_env
from tests.cron.test_cleanup_timeout import _RUNTIME, _owner_execution


@pytest.fixture
def fire(tmp_path, monkeypatch):
    from hermes_cli import runtime_provider

    job = {"id": "weekly", "name": "weekly", "prompt": "hello"}
    binding = {"device_id": "pc", "name": "office-pc", "user": "owner"}
    path = tmp_path / "device" / "browser.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"version": 1, "jobs": {job["id"]: binding}}))
    db = MagicMock(db_path=tmp_path / "state.db")
    monkeypatch.setattr(scheduler, "_hermes_home", tmp_path)
    monkeypatch.setattr(scheduler, "_reload_dotenv_and_publish_delivery_target", lambda job: None)
    monkeypatch.setattr(scheduler, "_open_cron_session_db", lambda job: db)
    monkeypatch.setattr(runtime_provider, "resolve_runtime_provider", lambda **kw: _RUNTIME)
    construct = MagicMock()
    turn = MagicMock(return_value={"final_response": "done"})
    monkeypatch.setattr(scheduler, "_construct_cron_agent", construct)
    monkeypatch.setattr(scheduler, "_run_agent_with_watchdog", turn)
    with _owner_execution(db, job):
        yield SimpleNamespace(job=job, construct=construct, turn=turn, binding=binding, path=path)


def test_fire_identifies_its_session_before_tool_discovery(fire):
    fire.path.unlink()
    seen = []

    def construct(*args, **kwargs):
        seen.append(bound_session_env("HERMES_SESSION_ID"))
        return MagicMock()

    fire.construct.side_effect = construct
    assert scheduler.run_job(fire.job)[0]
    assert seen == ["cleanup-session"]
    assert not bound_session_env("HERMES_SESSION_ID")


def test_fire_does_not_reuse_pre_reconnect_tool_list(fire, monkeypatch):
    import model_tools

    fire.path.unlink()
    available = []
    monkeypatch.setattr(model_tools, "_compute_tool_definitions", lambda *a, **kw: list(available))
    toolsets = ["test-device-startup"]
    seen = []

    def construct(*args, **kwargs):
        assert not model_tools.get_tool_definitions(toolsets, quiet_mode=True)
        available.append({"function": {"name": "browser_status"}})
        seen.extend(model_tools.get_tool_definitions(toolsets, quiet_mode=True))
        return MagicMock()

    fire.construct.side_effect = construct
    assert scheduler.run_job(fire.job)[0]
    assert seen == available


@pytest.fixture
def device(fire, monkeypatch):
    from tools.registry import registry

    names = {"browser_status", "browser_navigate", "browser_eval", "browser_allow_site"}
    browser = SimpleNamespace(
        SCHEMAS=dict.fromkeys(names), device_now=MagicMock(return_value=None),
        choices=lambda: SimpleNamespace(job=lambda job_id: fire.binding),
    )
    monkeypatch.setitem(sys.modules, "hermes_device_browser", browser)
    monkeypatch.setattr(registry, "get_tool_names_for_toolset", lambda key: sorted(names))
    fire.construct.return_value.valid_tool_names = names.copy()
    return browser


@pytest.mark.parametrize("absent", ["plugin", "connection", "manifest", "lost_after_snapshot"])
def test_bound_job_never_starts_degraded(fire, device, monkeypatch, absent):
    if absent == "plugin":
        monkeypatch.delitem(sys.modules, "hermes_device_browser")
    if absent in ("manifest", "lost_after_snapshot"):
        device.device_now.return_value = SimpleNamespace(user="owner", capabilities={"browser"})
    if absent == "manifest":
        fire.construct.return_value.valid_tool_names.remove("browser_eval")
    if absent == "lost_after_snapshot":
        def disconnect(*args, **kwargs):
            device.device_now.return_value = None
            return fire.construct.return_value

        fire.construct.side_effect = disconnect
    monkeypatch.setattr(scheduler, "_DEVICE_WAIT_SECONDS", 0)
    ok, output, _, error = scheduler.run_job(fire.job)
    fire.turn.assert_not_called()
    assert not ok
    assert "[CRON_FAILURE]" in output and "office-pc" in error
    assert fire.job["_transient_failure"]["reason"] == "device"


def test_waits_for_target_and_registration_before_snapshot(fire, device, monkeypatch):
    from tools.registry import registry

    registered = MagicMock(side_effect=[[], list(device.SCHEMAS), list(device.SCHEMAS)])
    monkeypatch.setattr(registry, "get_tool_names_for_toolset", registered)
    conn = SimpleNamespace(user="owner", capabilities={"browser"})
    device.device_now.side_effect = [None, conn, conn, conn]
    snapshots = []

    def construct(*args, **kwargs):
        snapshots.append((device.device_now.call_count, registered.call_count))
        return fire.construct.return_value

    fire.construct.side_effect = construct
    assert scheduler.run_job(fire.job)[0]
    assert snapshots == [(3, 2)]
    assert all(call.args == ("pc",) for call in device.device_now.call_args_list)
    fire.turn.assert_called_once()


def test_device_catchup_checks_device_not_provider(fire, device, monkeypatch):
    from cron import jobs, transient_catchup as catchup

    job = fire.job
    monkeypatch.setattr(jobs, "load_jobs", lambda: [job])
    monkeypatch.setattr(jobs, "save_jobs", lambda jobs: None)
    monkeypatch.setattr(catchup, "_check_due", lambda *args: True)
    job[catchup.STATE_KEY] = {"reason": "device", "scheduled_for": catchup._now().isoformat()}
    probe = MagicMock(return_value=True)
    catchup.service_pending(probe=probe)
    probe.assert_not_called()
    assert not job[catchup.STATE_KEY].get("ready")
    device.device_now.return_value = SimpleNamespace(user="owner", capabilities={"browser"})
    catchup.service_pending(probe=probe)
    assert job[catchup.STATE_KEY]["ready"]


@pytest.mark.parametrize("deferred", [True, False])
def test_browser_behind_tool_search_must_be_in_dispatch_scope(fire, device, monkeypatch, deferred):
    from agent import tool_executor
    from tools.tool_search_catalog import BRIDGE_TOOL_NAMES

    device.device_now.return_value = SimpleNamespace(user="owner", capabilities={"browser"})
    fire.construct.return_value.valid_tool_names = set(BRIDGE_TOOL_NAMES)
    names = frozenset(device.SCHEMAS) if deferred else frozenset()
    monkeypatch.setattr(tool_executor, "_tool_search_scoped_names", lambda agent: names)
    assert scheduler.run_job(fire.job)[0] is deferred
    assert fire.turn.called is deferred


def test_hub_tools_must_be_ready_when_enabled(fire, device, monkeypatch):
    from tools.registry import registry

    device.device_now.return_value = SimpleNamespace(user="owner", capabilities={"browser"})
    agents = SimpleNamespace(enabled=lambda: True, BUS=SimpleNamespace(connected=lambda: False))
    monkeypatch.setitem(sys.modules, "hermes_device_agents", agents)
    monkeypatch.setattr(registry, "get_tool_names_for_toolset", lambda key: (
        ["agent_send", "page_publish"] if key == "device-agents" else list(device.SCHEMAS)))
    fire.construct.return_value.enabled_toolsets = ["device-browser", "device-agents"]
    fire.construct.return_value.disabled_toolsets = []
    monkeypatch.setattr(scheduler, "_DEVICE_WAIT_SECONDS", 0)
    ok, _, _, error = scheduler.run_job(fire.job)
    assert not ok and "office-pc" in error
    fire.turn.assert_not_called()


def test_cold_plugin_registration_can_complete_before_the_wait_expires(fire, device, monkeypatch):
    from hermes_cli import plugins

    monkeypatch.delitem(sys.modules, "hermes_device_browser")
    device.device_now.return_value = SimpleNamespace(user="owner", capabilities={"browser"})
    monkeypatch.setattr(plugins, "start_background_plugin_discovery",
                        lambda: monkeypatch.setitem(sys.modules, "hermes_device_browser", device))
    monkeypatch.setattr(scheduler, "_DEVICE_WAIT_SECONDS", 0.1)
    assert scheduler.run_job(fire.job)[0]
    fire.turn.assert_called_once()


@pytest.mark.parametrize("policy", [{"fire_claim": {"extra_slot": "later"}}, {"retry_transient": False}])
def test_offline_manual_or_opted_out_fire_reports_without_rescheduling(fire, device, monkeypatch, policy):
    fire.job.update(policy)
    monkeypatch.setattr(scheduler, "_DEVICE_WAIT_SECONDS", 0)
    ok, _, _, error = scheduler.run_job(fire.job)
    assert not ok and "office-pc" in error
    assert "_transient_failure" not in fire.job
    fire.turn.assert_not_called()


def test_partially_loaded_plugin_fails_explicitly(fire, device, monkeypatch):
    del device.choices
    monkeypatch.setattr(scheduler, "_DEVICE_WAIT_SECONDS", 0)
    ok, _, _, error = scheduler.run_job(fire.job)
    assert not ok and "office-pc" in error
    assert fire.job["_transient_failure"]["reason"] == "device"
    fire.turn.assert_not_called()

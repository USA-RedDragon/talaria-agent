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
        SCHEMAS=dict.fromkeys(names), START_TIMEOUT_S=90, device_now=MagicMock(return_value=None),
        choices=lambda: SimpleNamespace(job=lambda job_id: fire.binding),
    )
    monkeypatch.setitem(sys.modules, "hermes_device_browser", browser)
    monkeypatch.setattr(registry, "get_tool_names_for_toolset", lambda key: sorted(names))
    fire.construct.return_value.valid_tool_names = names.copy()
    return browser


@pytest.mark.parametrize("capabilities", [set(), {"browser"}])
@pytest.mark.parametrize("explicit", [True, False])
def test_terminal_job_does_not_require_firefox(fire, device, monkeypatch, capabilities, explicit):
    from tools.registry import registry

    fire.binding["dir"] = "/fixture"
    fire.path.write_text(json.dumps({"version": 1, "jobs": {fire.job["id"]: fire.binding}}))
    agent = fire.construct.return_value
    agent.enabled_toolsets = ["terminal", "device-agents"]
    if explicit:
        fire.job["enabled_toolsets"] = agent.enabled_toolsets
    agent.disabled_toolsets = []
    agent.valid_tool_names = {"terminal", "process_manage", "agent_send", "page_publish"}
    monkeypatch.setitem(sys.modules, "hermes_device_agents", SimpleNamespace(
        enabled=lambda: True, BUS=SimpleNamespace(connected=lambda: True)))
    monkeypatch.setattr(registry, "get_tool_names_for_toolset", lambda key: (
        ["agent_send", "page_publish"] if key == "device-agents" else list(device.SCHEMAS)))
    device.device_now.return_value = SimpleNamespace(
        user="owner", capabilities=capabilities, browser={"connected": False, "can_start": True})
    device._core = MagicMock()
    monkeypatch.setattr(scheduler, "_DEVICE_WAIT_SECONDS", 0)
    ok, _, _, error = scheduler.run_job(fire.job)
    assert ok, error
    device._core.assert_not_called()
    fire.turn.assert_called_once()


@pytest.mark.parametrize("can_start", [False, True])
def test_browser_job_waits_for_firefox_before_turn(fire, device, monkeypatch, can_start):
    from cron import device_startup, jobs, transient_catchup as catchup

    fire.binding["dir"] = "/fixture"
    fire.path.write_text(json.dumps({"version": 1, "jobs": {fire.job["id"]: fire.binding}}))
    fire.job["enabled_toolsets"] = ["device-browser"]
    agent = fire.construct.return_value
    agent.enabled_toolsets = fire.job["enabled_toolsets"]
    agent.disabled_toolsets = []
    status = {"connected": False, "can_start": can_start}
    device.device_now.return_value = SimpleNamespace(user="owner", capabilities={"browser"}, browser=status)
    device._core = MagicMock()
    start = device._core.return_value.hub.return_value.browser_call
    elapsed = 0.0

    def wait(seconds):
        nonlocal elapsed
        fire.turn.assert_not_called()
        elapsed += seconds
        if start.called and elapsed >= 1.0:
            status["connected"] = True

    monkeypatch.setattr(device_startup, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=wait))
    monkeypatch.setattr(scheduler, "_DEVICE_WAIT_SECONDS", 3.0)
    ok, _, _, error = scheduler.run_job(fire.job)
    if can_start:
        assert ok, error
        start.assert_called_once_with("pc", "start", {}, 3.0, start=True, slack=0)
        assert elapsed == 1.0 and status["connected"]
        fire.turn.assert_called_once()
    else:
        assert not ok and "startup deadline expired (Firefox" in error
        assert elapsed == 3.0
        fire.turn.assert_not_called()
        assert fire.job["_transient_failure"]["reason"] == "device"
        monkeypatch.setattr(jobs, "load_jobs", lambda: [fire.job])
        monkeypatch.setattr(jobs, "save_jobs", lambda jobs: None)
        monkeypatch.setattr(catchup, "_check_due", lambda *args: True)
        fire.job[catchup.STATE_KEY] = {"reason": "device", "scheduled_for": catchup._now().isoformat()}
        catchup.service_pending()
        assert not fire.job[catchup.STATE_KEY].get("ready")
        status["can_start"] = True
        catchup.service_pending()
        assert fire.job[catchup.STATE_KEY]["ready"]
        start.assert_not_called()


@pytest.mark.parametrize("absent", ["plugin", "connection", "manifest", "lost_after_snapshot"])
def test_bound_job_never_starts_degraded(fire, device, monkeypatch, absent):
    if absent == "plugin":
        monkeypatch.delitem(sys.modules, "hermes_device_browser")
    if absent in ("manifest", "lost_after_snapshot"):
        device.device_now.return_value = SimpleNamespace(user="owner", capabilities={"browser"}, browser={"connected": True})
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


@pytest.mark.parametrize("missing", ["terminal", "read_file"])
def test_directory_binding_requires_selected_device_tools(fire, device, monkeypatch, missing):
    fire.binding["dir"] = "/fixture"
    fire.path.write_text(json.dumps({"version": 1, "jobs": {fire.job["id"]: fire.binding}}))
    device.device_now.return_value = SimpleNamespace(user="owner", capabilities={"browser"}, browser={"connected": True})
    agent = fire.construct.return_value
    agent.enabled_toolsets = ["device-browser", "terminal", "file"]
    agent.disabled_toolsets = []
    agent.valid_tool_names.update({"terminal", "process_manage", "read_file", "write_file", "search_files", "patch"})
    agent.valid_tool_names.remove(missing)
    monkeypatch.setattr(scheduler, "_DEVICE_WAIT_SECONDS", 0)
    ok, _, _, error = scheduler.run_job(fire.job)
    assert not ok and f"missing device tools: {missing}" in error
    fire.turn.assert_not_called()


def test_waits_for_target_and_registration_before_snapshot(fire, device, monkeypatch):
    from tools.registry import registry

    registered = MagicMock(side_effect=[[], list(device.SCHEMAS), list(device.SCHEMAS)])
    monkeypatch.setattr(registry, "get_tool_names_for_toolset", registered)
    conn = SimpleNamespace(user="owner", capabilities={"browser"}, browser={"connected": True})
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


@pytest.mark.parametrize("explicit_hub", [True, False])
def test_device_catchup_checks_required_services_not_provider(fire, device, monkeypatch, explicit_hub):
    from cron import jobs, transient_catchup as catchup
    from tools.registry import registry

    job = fire.job
    if explicit_hub:
        job["enabled_toolsets"] = ["device-browser", "device-agents"]
    connected = MagicMock(return_value=False)
    monkeypatch.setitem(sys.modules, "hermes_device_agents", SimpleNamespace(
        enabled=lambda: True, BUS=SimpleNamespace(connected=connected)))
    monkeypatch.setattr(registry, "get_tool_names_for_toolset", lambda key: (
        ["agent_send", "page_publish"] if key == "device-agents" else list(device.SCHEMAS)))
    monkeypatch.setattr(jobs, "load_jobs", lambda: [job])
    monkeypatch.setattr(jobs, "save_jobs", lambda jobs: None)
    monkeypatch.setattr(catchup, "_check_due", lambda *args: True)
    job[catchup.STATE_KEY] = {"reason": "device", "scheduled_for": catchup._now().isoformat()}
    probe = MagicMock(return_value=True)
    catchup.service_pending(probe=probe)
    assert not job[catchup.STATE_KEY].get("ready")
    device.device_now.return_value = SimpleNamespace(user="owner", capabilities={"browser"}, browser={"connected": True})
    catchup.service_pending(probe=probe)
    assert bool(job[catchup.STATE_KEY].get("ready")) is not explicit_hub
    connected.return_value = True
    catchup.service_pending(probe=probe)
    assert job[catchup.STATE_KEY]["ready"]
    probe.assert_not_called()


@pytest.mark.parametrize("deferred", [True, False])
def test_browser_behind_tool_search_must_be_in_dispatch_scope(fire, device, monkeypatch, deferred):
    from agent import tool_executor
    from tools.tool_search_catalog import BRIDGE_TOOL_NAMES

    device.device_now.return_value = SimpleNamespace(user="owner", capabilities={"browser"}, browser={"connected": True})
    fire.construct.return_value.valid_tool_names = set(BRIDGE_TOOL_NAMES)
    names = frozenset(device.SCHEMAS) if deferred else frozenset()
    monkeypatch.setattr(scheduler, "_DEVICE_WAIT_SECONDS", 0)
    monkeypatch.setattr(tool_executor, "_tool_search_scoped_names", lambda agent: names)
    assert scheduler.run_job(fire.job)[0] is deferred
    assert fire.turn.called is deferred


@pytest.mark.parametrize("late_page", [False, True])
def test_cold_hub_verdict_does_not_refuse_the_scheduled_fire(fire, device, monkeypatch, late_page):
    import model_tools
    from cron import device_startup
    from tools import registry as tools_registry, tool_search

    agent_names = {"agent_peers", "agent_send", "agent_set_name", "alert_subscribe",
                   "alert_subscriptions", "alert_unsubscribe"}
    hub_names = agent_names | {"page_publish"}
    catalog = tools_registry.ToolRegistry()
    elapsed = 0.0

    def connected():
        return elapsed >= 1.0

    def register(group, names, check=None):
        for name in names:
            catalog.register(name, group, {"name": name}, lambda *_: None, check_fn=check)

    def wait(seconds):
        nonlocal elapsed
        fire.turn.assert_not_called()
        elapsed += seconds
        if late_page and elapsed == 2.0:
            monkeypatch.setitem(sys.modules, "hermes_device_pages", SimpleNamespace(SCHEMAS={"page_publish": {}}))
            register("device-agents", {"page_publish"}, connected)

    register("device-browser", device.SCHEMAS)
    register("device-agents", agent_names if late_page else hub_names, connected)
    monkeypatch.setattr(tools_registry, "registry", catalog)
    monkeypatch.setattr(model_tools, "registry", catalog)
    monkeypatch.setattr(tool_search, "load_config", lambda: SimpleNamespace(enabled="off"))
    monkeypatch.setattr(device_startup, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=wait))
    monkeypatch.setattr(tools_registry, "check_fn_cache_scope", lambda: "cold-hub-test")
    monkeypatch.setitem(sys.modules, "hermes_device_agents", SimpleNamespace(
        enabled=lambda: True, BUS=SimpleNamespace(connected=connected), SCHEMAS=dict.fromkeys(agent_names)))
    if late_page:
        monkeypatch.delitem(sys.modules, "hermes_device_pages", raising=False)
    else:
        monkeypatch.setitem(sys.modules, "hermes_device_pages", SimpleNamespace(SCHEMAS={"page_publish": {}}))
    device.device_now.return_value = SimpleNamespace(user="owner", capabilities={"browser"}, browser={"connected": True})
    agent = fire.construct.return_value
    agent.enabled_toolsets = ["device-browser", "device-agents"]
    agent.disabled_toolsets = []

    def snapshot():
        return model_tools.get_tool_definitions(enabled_toolsets=agent.enabled_toolsets, quiet_mode=True)

    assert {tool["function"]["name"] for tool in snapshot()} == set(device.SCHEMAS)

    def construct(*args, **kwargs):
        agent.tools = snapshot()
        agent.valid_tool_names = {tool["function"]["name"] for tool in agent.tools}
        return agent

    def run_turn(*args, **kwargs):
        assert agent.valid_tool_names == set(device.SCHEMAS) | hub_names
        return {"final_response": "done"}

    fire.construct.side_effect = construct
    fire.turn.side_effect = run_turn
    monkeypatch.setattr(scheduler, "_DEVICE_WAIT_SECONDS", 3.0)
    ok, _, result, error = scheduler.run_job(fire.job)
    assert ok, error
    assert result == "done" and elapsed == (2.0 if late_page else 1.0)
    fire.construct.assert_called_once()
    fire.turn.assert_called_once()


@pytest.mark.parametrize("explicit_hub", [True, False])
def test_hub_outage_respects_job_toolset_selection(fire, device, monkeypatch, caplog, explicit_hub):
    from tools.registry import registry

    device.device_now.return_value = SimpleNamespace(user="owner", capabilities={"browser"}, browser={"connected": True})
    agents = SimpleNamespace(enabled=lambda: True, BUS=SimpleNamespace(connected=lambda: False))
    monkeypatch.setitem(sys.modules, "hermes_device_agents", agents)
    monkeypatch.setattr(registry, "get_tool_names_for_toolset", lambda key: (
        ["agent_send", "page_publish"] if key == "device-agents" else list(device.SCHEMAS)))
    fire.construct.return_value.enabled_toolsets = ["device-browser", "device-agents"]
    fire.construct.return_value.disabled_toolsets = []
    if explicit_hub:
        fire.job["enabled_toolsets"] = ["device-browser", "device-agents"]
    monkeypatch.setattr(scheduler, "_DEVICE_WAIT_SECONDS", 0)
    ok, _, _, error = scheduler.run_job(fire.job)
    if explicit_hub:
        assert not ok and "startup deadline expired (Talaria hub not connected)" in error
        assert "No agent turn started" in error
        fire.turn.assert_not_called()
    else:
        assert ok, error
        assert "starting without optional Talaria hub tools" in caplog.text
        fire.turn.assert_called_once()


def test_explicit_hub_toolset_denied_by_policy_never_starts(fire, device):
    fire.job["enabled_toolsets"] = ["device-browser", "device-agents"]
    device.device_now.return_value = SimpleNamespace(user="owner", capabilities={"browser"}, browser={"connected": True})
    agent = fire.construct.return_value
    agent.enabled_toolsets = fire.job["enabled_toolsets"]
    agent.disabled_toolsets = ["device-agents"]
    ok, _, _, error = scheduler.run_job(fire.job)
    assert not ok and "required device-agents toolset is disabled" in error
    assert "_transient_failure" not in fire.job
    fire.turn.assert_not_called()


def test_cold_plugin_registration_can_complete_before_the_wait_expires(fire, device, monkeypatch):
    from hermes_cli import plugins

    monkeypatch.delitem(sys.modules, "hermes_device_browser")
    device.device_now.return_value = SimpleNamespace(user="owner", capabilities={"browser"}, browser={"connected": True})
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

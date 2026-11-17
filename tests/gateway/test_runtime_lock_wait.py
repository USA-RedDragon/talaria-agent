"""gateway.runtime_lock_wait_seconds: a standby gateway waits for the profile owner to exit."""
import asyncio
import json
import time

import pytest

from gateway import run_bootstrap, status
from gateway.config import GatewayConfig, load_gateway_config
from gateway.runtime_ownership import ProfileOwnership, process_ownership


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("gateway.run.get_hermes_home", lambda: home)
    monkeypatch.setattr(run_bootstrap, "_prewarm_before_runtime_lock", lambda config=None: None)
    monkeypatch.setattr(run_bootstrap, "RUNTIME_LOCK_POLL_S", 0.02)
    yield home
    process_ownership.close()


def test_default_keeps_exiting_on_a_held_lock():
    assert GatewayConfig().runtime_lock_wait_seconds == 0
    assert GatewayConfig.from_dict({}).runtime_lock_wait_seconds == 0


@pytest.mark.parametrize("raw, expected", [(30, 30.0), ("45", 45.0), (-1, 0.0), ("bad", 0.0), (float("inf"), 0.0)])
def test_from_dict_reads_the_nested_key(raw, expected):
    config = GatewayConfig.from_dict({"gateway": {"runtime_lock_wait_seconds": raw}})
    assert config.runtime_lock_wait_seconds == expected


def test_config_yaml_key_reaches_the_runner_config(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("gateway:\n  runtime_lock_wait_seconds: 700\n", encoding="utf-8")
    assert load_gateway_config().runtime_lock_wait_seconds == 700


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_standby_takes_the_lock_right_after_the_owner_lets_go(home, monkeypatch):
    monkeypatch.setattr(run_bootstrap, "_host_lock_held_by_predecessor", lambda _home: False)
    owner = ProfileOwnership()
    owner.reserve([home])
    waiter = asyncio.create_task(run_bootstrap._start_gateway_wait_for_runtime_lock([], 30))
    await asyncio.sleep(0.3)
    assert not waiter.done()
    assert not process_ownership.owns(home)
    assert json.loads((home / "gateway.standby").read_text())["pid"] > 0
    released = time.monotonic()
    owner.close()
    await asyncio.wait_for(waiter, 5)
    assert time.monotonic() - released < 1.0
    assert process_ownership.owns(home)
    assert not (home / "gateway.standby").exists()
    assert json.loads((home / "gateway.lock").read_text())["pid"] > 0


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_wait_runs_out_without_taking_anything(home, monkeypatch):
    monkeypatch.setattr(run_bootstrap, "_host_lock_held_by_predecessor", lambda _home: False)
    owner = ProfileOwnership()
    owner.reserve([home])
    try:
        started = time.monotonic()
        await run_bootstrap._start_gateway_wait_for_runtime_lock([], 0.3)
        assert 0.3 <= time.monotonic() - started < 2
        assert not process_ownership.owns(home)
        assert not (home / "gateway.standby").exists()
        assert not run_bootstrap._start_gateway_reserve_profiles([])
    finally:
        owner.close()


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_free_profile_is_taken_without_waiting(home, monkeypatch):
    monkeypatch.setattr(run_bootstrap, "_host_lock_held_by_predecessor", lambda _home: False)
    started = time.monotonic()
    await run_bootstrap._start_gateway_wait_for_runtime_lock([], 30)
    assert time.monotonic() - started < 0.5
    assert process_ownership.owns(home)
    assert not (home / "gateway.standby").exists()
    assert run_bootstrap._start_gateway_reserve_profiles([])


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_standby_also_waits_out_the_predecessor_host_lock(home, monkeypatch):
    held = {"until": time.monotonic() + 0.3}
    monkeypatch.setattr(run_bootstrap, "_host_lock_held_by_predecessor",
                        lambda _home: time.monotonic() < held["until"])
    started = time.monotonic()
    await run_bootstrap._start_gateway_wait_for_runtime_lock([], 30)
    assert time.monotonic() - started >= 0.3
    assert process_ownership.owns(home)


def test_prewarm_runs_before_the_wait(home, monkeypatch):
    calls = []
    monkeypatch.setattr(run_bootstrap, "_prewarm_before_runtime_lock", lambda config=None: calls.append("prewarm"))
    monkeypatch.setattr(run_bootstrap, "_host_lock_held_by_predecessor", lambda _home: False)
    asyncio.run(run_bootstrap._start_gateway_wait_for_runtime_lock([], 1))
    assert calls == ["prewarm"]


def test_pid_record_carries_the_pid_namespace(monkeypatch):
    monkeypatch.setattr("process_identity.pid_namespace_id", lambda: "4026531836")
    assert status._build_pid_record()["pidns"] == "4026531836"


class TestOtherPidNamespaceHolder:
    def _write(self, home, pidns):
        record = {
            "pid": 4242, "kind": "hermes-gateway", "start_time": 123,
            "argv": ["python", "-m", "hermes_cli.main", "gateway", "run"],
            "hermes_home": str(home.resolve()),
        }
        if pidns:
            record["pidns"] = pidns
        (home / "gateway.pid").write_text(json.dumps(record), encoding="utf-8")
        (home / "gateway.lock").write_text(json.dumps(record), encoding="utf-8")

    def _patch(self, monkeypatch):
        monkeypatch.setattr(status, "is_gateway_runtime_lock_active", lambda _path=None: True)
        monkeypatch.setattr(status, "_pid_exists", lambda _pid: False)
        monkeypatch.setattr(status, "get_runtime_status_running_pid", lambda: None)
        monkeypatch.setattr("process_identity._LOCAL_PID_NS", None)
        monkeypatch.setattr("process_identity._resolve_local_pid_namespace",
                            lambda: __import__("process_identity").LocalPidNamespace("111", True))

    def test_pid_file_of_a_holder_in_another_namespace_is_kept(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        self._write(tmp_path, "222")
        self._patch(monkeypatch)
        assert status.get_running_pid() is None
        assert (tmp_path / "gateway.pid").exists()
        assert (tmp_path / "gateway.lock").exists()

    def test_unstamped_dead_holder_pid_file_is_still_cleaned(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        self._write(tmp_path, None)
        self._patch(monkeypatch)
        assert status.get_running_pid() is None
        assert not (tmp_path / "gateway.pid").exists()
        assert (tmp_path / "gateway.lock").exists()

    def test_same_namespace_dead_holder_pid_file_is_still_cleaned(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        self._write(tmp_path, "111")
        self._patch(monkeypatch)
        assert status.get_running_pid() is None
        assert not (tmp_path / "gateway.pid").exists()


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_takeover_removes_a_dead_predecessor_pid_file(home, monkeypatch):
    monkeypatch.setattr(run_bootstrap, "_host_lock_held_by_predecessor", lambda _home: False)
    owner = ProfileOwnership()
    owner.reserve([home])
    (home / "gateway.pid").write_text(json.dumps({"pid": 7, "kind": "hermes-gateway", "pidns": "1"}))
    waiter = asyncio.create_task(run_bootstrap._start_gateway_wait_for_runtime_lock([], 30))
    await asyncio.sleep(0.1)
    owner.close()
    await asyncio.wait_for(waiter, 5)
    assert not (home / "gateway.pid").exists()


@pytest.mark.asyncio
async def test_wait_keeps_the_startup_watchdog_from_firing(home, monkeypatch):
    kicks = []
    monkeypatch.setattr("hermes_startup_watchdog.kick_startup_watchdog", lambda extra_s=0.0: kicks.append(1))
    monkeypatch.setattr(run_bootstrap, "_host_lock_held_by_predecessor", lambda _home: False)
    owner = ProfileOwnership()
    owner.reserve([home])
    try:
        await run_bootstrap._start_gateway_wait_for_runtime_lock([], 0.2)
    finally:
        owner.close()
    assert len(kicks) >= 3


def _prewarmed_modules(monkeypatch):
    import importlib
    imported = []
    monkeypatch.setattr("gateway.standby_warm.warm_standby", lambda home, config=None: {})  # test_standby_warm.py
    monkeypatch.setattr("hermes_cli.plugins.discover_plugins", lambda: None)
    monkeypatch.setattr(importlib, "import_module", lambda name, package=None: imported.append(name))
    return imported


def test_prewarm_imports_the_dashboard_the_webapp_listener_mounts(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("gateway.run.get_hermes_home", lambda: tmp_path)
    (tmp_path / "config.yaml").write_text("webapp:\n  enabled: true\n", encoding="utf-8")
    imported = _prewarmed_modules(monkeypatch)
    run_bootstrap._prewarm_before_runtime_lock()
    assert "hermes_cli.web_server" in imported


def test_prewarm_leaves_the_dashboard_lazy_on_a_private_listener(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("gateway.run.get_hermes_home", lambda: tmp_path)
    imported = _prewarmed_modules(monkeypatch)
    run_bootstrap._prewarm_before_runtime_lock()
    assert "hermes_cli.web_server" not in imported
    assert "gateway.run_api" in imported


def test_prewarm_survives_a_dashboard_that_exits_at_import(tmp_path, monkeypatch):
    import importlib
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("gateway.run.get_hermes_home", lambda: tmp_path)
    (tmp_path / "config.yaml").write_text("webapp:\n  enabled: true\n", encoding="utf-8")
    monkeypatch.setattr("hermes_cli.plugins.discover_plugins", lambda: None)
    monkeypatch.setattr("gateway.standby_warm.warm_standby", lambda home, config=None: {})  # test_standby_warm.py

    def import_module(name, package=None):
        if name == "hermes_cli.web_server":
            raise SystemExit("fastapi is not installed")

    monkeypatch.setattr(importlib, "import_module", import_module)
    run_bootstrap._prewarm_before_runtime_lock()


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_wait_reports_how_long_it_waited_for_the_caller_to_log(home, monkeypatch):
    monkeypatch.setattr(run_bootstrap, "_host_lock_held_by_predecessor", lambda _home: False)
    assert await run_bootstrap._start_gateway_wait_for_runtime_lock([], 30) is None
    process_ownership.close()
    owner = ProfileOwnership()
    owner.reserve([home])
    waiter = asyncio.create_task(run_bootstrap._start_gateway_wait_for_runtime_lock([], 30))
    await asyncio.sleep(0.2)
    owner.close()
    waited = await asyncio.wait_for(waiter, 5)
    assert waited is not None and waited >= 0.2


def test_prewarm_covers_what_the_boot_after_the_lock_repeats(tmp_path, monkeypatch):
    """The enabled built-in adapter's module, the listener's server stack and the bundled policy
    manifests are ready before the lock; nothing in the profile is opened, written or cached (the
    display language and the models.dev catalog are the profile's and may change until takeover)."""
    import sys
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("gateway.run.get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr("hermes_cli.plugins.discover_plugins", lambda: None)
    monkeypatch.setattr("gateway.standby_warm.warm_standby", lambda home, config=None: {})  # test_standby_warm.py
    calls = []
    monkeypatch.setattr("agent.i18n.t", lambda key, **kw: calls.append("i18n") or key)
    monkeypatch.setattr("gateway.run._own_policy_open_startup_violation", lambda config: calls.append("policy"))
    monkeypatch.setattr("agent.models_dev.fetch_models_dev",
                        lambda force_refresh=False, *, allow_network=True: calls.append(("models_dev", allow_network)))
    loaded = []
    import uvicorn
    real_load = uvicorn.Config.load
    monkeypatch.setattr(uvicorn.Config, "load", lambda self: loaded.append((self.host, self.port)) or real_load(self))
    config = GatewayConfig(platforms={Platform.API_SERVER: PlatformConfig(enabled=True)})
    before = set(tmp_path.rglob("*"))
    run_bootstrap._prewarm_before_runtime_lock(config)
    assert "gateway.platforms.api_server" in sys.modules
    assert loaded == [("127.0.0.1", 0)]
    assert calls == ["policy"]
    assert not (tmp_path / "state.db").exists()
    assert {p for p in set(tmp_path.rglob("*")) - before if p.suffix in {".db", ".lock"}} == set()


def test_prewarm_skips_the_adapter_of_a_disabled_platform(monkeypatch):
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    imported = []
    import importlib
    real = importlib.import_module
    monkeypatch.setattr(importlib, "import_module", lambda name, package=None: imported.append(name) or real(name))
    run_bootstrap._prewarm_platform_adapters(GatewayConfig(platforms={Platform.WEBHOOK: PlatformConfig(enabled=False)}))
    run_bootstrap._prewarm_platform_adapters(None)
    assert imported == []

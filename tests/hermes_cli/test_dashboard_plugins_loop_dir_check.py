import asyncio
import os
import threading
import time

import pytest

from hermes_cli import web_server, web_server_dashboard, web_server_plugin_profiles as profiles

PLUGINS = 40
REQUESTS = 600


@pytest.fixture
def plugins(tmp_path, monkeypatch):
    dirs = [tmp_path / f"p{i}" / "dashboard" for i in range(PLUGINS)]
    for d in dirs:
        d.mkdir(parents=True)
    listed = [{"name": f"p{i}", "_dir": str(d), "source": "bundled"} for i, d in enumerate(dirs)]
    monkeypatch.setattr(web_server, "_dashboard_plugins_cache", list(listed))
    monkeypatch.setattr(profiles, "_dir_checks", {}, raising=False)
    rescans = []

    def discover():
        rescans.append(threading.get_ident())
        return [p for p in listed if os.path.isdir(p["_dir"])]

    monkeypatch.setattr(web_server, "_discover_dashboard_plugins", discover)
    monkeypatch.setattr(web_server_dashboard, "_plugin_consent_withheld", lambda plugin: False)
    return dirs, listed, rescans


@pytest.fixture
def isdir_threads(monkeypatch):
    seen = []
    real = os.path.isdir
    monkeypatch.setattr(os.path, "isdir", lambda p: seen.append(threading.get_ident()) or real(p))
    return seen


async def _requests(names):
    for name in names:
        await web_server_dashboard._plugin_api_request_refused(name)


async def _settle(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        await asyncio.sleep(0.01)
    return predicate()


def test_plugin_requests_never_stat_plugin_dirs_on_the_event_loop(plugins, isdir_threads):
    async def run():
        loop_thread = threading.get_ident()
        await _requests([f"p{i % PLUGINS}" for i in range(REQUESTS)])
        await _settle(lambda: False, timeout=0.05)
        return loop_thread

    loop_thread = asyncio.run(run())
    on_loop = sum(1 for t in isdir_threads if t == loop_thread)
    assert on_loop == 0, f"{on_loop} plugin dir stats on the event loop for {REQUESTS} requests"
    assert len(isdir_threads) <= PLUGINS


def test_a_removed_plugin_dir_rescans_off_the_loop(plugins, monkeypatch):
    dirs, listed, rescans = plugins
    monkeypatch.setattr(profiles, "_DIR_CHECK_INTERVAL_S", 0.0)

    async def run():
        loop_thread = threading.get_ident()
        assert web_server._get_dashboard_plugins() == listed
        dirs[7].rmdir()
        assert await _settle(lambda: web_server._get_dashboard_plugins() != listed)
        return loop_thread

    loop_thread = asyncio.run(run())
    assert rescans and loop_thread not in rescans
    assert web_server._get_dashboard_plugins() == [p for i, p in enumerate(listed) if i != 7]


def test_checks_are_throttled_per_interval(plugins, isdir_threads, monkeypatch):
    monkeypatch.setattr(profiles, "_DIR_CHECK_INTERVAL_S", 3600.0)

    async def run():
        for _ in range(5):
            await _requests([f"p{i}" for i in range(PLUGINS)])
            await _settle(lambda: False, timeout=0.02)

    asyncio.run(run())
    assert len(isdir_threads) == PLUGINS


def test_off_loop_callers_keep_checking_inline(plugins):
    dirs, listed, rescans = plugins
    assert web_server._get_dashboard_plugins() == listed
    dirs[2].rmdir()
    assert web_server._get_dashboard_plugins() == [p for i, p in enumerate(listed) if i != 2]
    assert rescans == [threading.get_ident()]


def test_force_rescan_on_the_loop_still_rescans(plugins):
    _, listed, rescans = plugins

    async def run():
        return web_server._get_dashboard_plugins(force_rescan=True)

    assert asyncio.run(run()) == listed
    assert len(rescans) == 1


def test_a_secondary_profile_list_is_not_statted_on_the_loop(tmp_path, monkeypatch, isdir_threads):
    from hermes_constants import hermes_home_key
    home = tmp_path / "profiles" / "bob"
    home.mkdir(parents=True)
    dirs = [home / "plugins" / f"q{i}" / "dashboard" for i in range(PLUGINS)]
    for d in dirs:
        d.mkdir(parents=True)
    listed = [{"name": f"q{i}", "_dir": str(d), "source": "user"} for i, d in enumerate(dirs)]
    monkeypatch.setattr(profiles, "_dir_checks", {}, raising=False)
    monkeypatch.setattr(profiles, "_profile_plugins", {hermes_home_key(home): (home, list(listed))})
    monkeypatch.setattr(profiles, "_scan_profile_plugins", lambda h: [p for p in listed if os.path.isdir(p["_dir"])])
    stats = []
    real_is_dir = profiles.Path.is_dir
    monkeypatch.setattr(profiles.Path, "is_dir", lambda self: stats.append(threading.get_ident()) or real_is_dir(self))

    async def run():
        for _ in range(20):
            assert profiles.profile_dashboard_plugins(home) == listed
        await _settle(lambda: False, timeout=0.05)
        return threading.get_ident()

    loop_thread = asyncio.run(run())
    assert loop_thread not in stats
    monkeypatch.setattr(profiles, "_DIR_CHECK_INTERVAL_S", 0.0)
    dirs[0].rmdir()

    async def again():
        profiles.profile_dashboard_plugins(home)
        return await _settle(lambda: profiles.profile_dashboard_plugins(home) == listed[1:])

    assert asyncio.run(again())

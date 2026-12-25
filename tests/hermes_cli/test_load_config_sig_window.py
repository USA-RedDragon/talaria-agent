"""load_config_readonly() re-stats a config at most once per LOAD_CONFIG_SIG_TTL_S per profile,
sees an outside edit once the window passes, sees its own writes at once, and never lets one
profile's cached config answer for another's."""
import builtins
import os
from types import SimpleNamespace

import pytest

import utils.files
from hermes_cli import config as config_mod


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(config_mod, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(utils.files, "RACY_MTIME_WINDOW_NS", 0)
    monkeypatch.delenv("HERMES_MANAGED_DIR", raising=False)
    config_mod._LOAD_CONFIG_CACHE.clear()
    config_mod._LOAD_CONFIG_SIG_MEMO.clear()
    yield now
    config_mod._LOAD_CONFIG_CACHE.clear()
    config_mod._LOAD_CONFIG_SIG_MEMO.clear()


def _home(tmp_path, name, route):
    home = tmp_path / name
    home.mkdir()
    (home / "config.yaml").write_text(f"model:\n  default: {route}\n", encoding="utf-8")
    return home


def _count_fs_calls(monkeypatch):
    counts = {"stat": 0, "open": 0}
    real_stat, real_open = os.stat, builtins.open

    def counting_stat(*args, **kwargs):
        counts["stat"] += 1
        return real_stat(*args, **kwargs)

    def counting_open(*args, **kwargs):
        counts["open"] += 1
        return real_open(*args, **kwargs)

    monkeypatch.setattr(os, "stat", counting_stat)
    monkeypatch.setattr(builtins, "open", counting_open)
    return counts


def test_a_thousand_readonly_loads_in_one_window_touch_the_disk_once_at_most(tmp_path, monkeypatch, clock):
    monkeypatch.setenv("HERMES_HOME", str(_home(tmp_path, "a", "route-a")))
    first = config_mod.load_config_readonly()
    config_mod.load_config_readonly()
    counts = _count_fs_calls(monkeypatch)
    for _ in range(1000):
        assert config_mod.load_config_readonly() is first
    monkeypatch.undo()
    assert counts["stat"] <= 2 and counts["open"] == 0, counts


def test_an_outside_edit_shows_once_the_window_passes(tmp_path, monkeypatch, clock):
    home = _home(tmp_path, "a", "route-a")
    monkeypatch.setenv("HERMES_HOME", str(home))
    assert config_mod.load_config_readonly()["model"]["default"] == "route-a"
    assert config_mod.load_config_readonly()["model"]["default"] == "route-a"
    (home / "config.yaml").write_text("model:\n  default: route-edited\n", encoding="utf-8")
    clock[0] += config_mod.LOAD_CONFIG_SIG_TTL_S + 0.01
    assert config_mod.load_config_readonly()["model"]["default"] == "route-edited"


def test_a_write_by_this_process_shows_at_once(tmp_path, monkeypatch, clock):
    home = _home(tmp_path, "a", "route-a")
    monkeypatch.setenv("HERMES_HOME", str(home))
    assert config_mod.load_config_readonly()["model"]["default"] == "route-a"
    assert config_mod.load_config_readonly()["model"]["default"] == "route-a"
    from hermes_cli.config_backend import write_config_key
    write_config_key(home / "config.yaml", "model.default", "route-written")
    assert config_mod.load_config_readonly()["model"]["default"] == "route-written"


def test_two_profiles_never_share_a_cached_config(tmp_path, monkeypatch, clock):
    homes = {"route-a": _home(tmp_path, "a", "route-a"), "route-b": _home(tmp_path, "b", "route-bb")}
    seen = {}
    for _ in range(50):
        for route, home in homes.items():
            monkeypatch.setenv("HERMES_HOME", str(home))
            cfg = config_mod.load_config_readonly()
            seen.setdefault(route, set()).add(cfg["model"]["default"])
    assert seen == {"route-a": {"route-a"}, "route-b": {"route-bb"}}
    assert len({key[0] for key in config_mod._LOAD_CONFIG_SIG_MEMO}) == 2

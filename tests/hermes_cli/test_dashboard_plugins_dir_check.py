import pathlib

from hermes_cli import web_server


def test_a_cached_plugin_list_is_checked_without_building_paths(tmp_path, monkeypatch):
    dirs = [tmp_path / f"p{i}" / "dashboard" for i in range(8)]
    for d in dirs:
        d.mkdir(parents=True)
    cache = [{"name": f"p{i}", "_dir": str(d)} for i, d in enumerate(dirs)]
    monkeypatch.setattr(web_server, "_dashboard_plugins_cache", cache)
    rescans = []
    monkeypatch.setattr(web_server, "_discover_dashboard_plugins", lambda: rescans.append(1) or [])
    calls = []
    real = pathlib.PurePath.__init__
    monkeypatch.setattr(pathlib.PurePath, "__init__", lambda self, *a: calls.extend(x for x in a if "dashboard" in str(x)) or real(self, *a))
    for _ in range(10):
        assert web_server._get_dashboard_plugins() is cache
    monkeypatch.setattr(pathlib.PurePath, "__init__", real)
    assert not calls and not rescans
    dirs[3].rmdir()
    assert web_server._get_dashboard_plugins() == []
    assert rescans == [1]

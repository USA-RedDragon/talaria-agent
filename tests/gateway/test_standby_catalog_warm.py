"""gateway.runtime_lock_wait_seconds: the gateway start's catalog platform recovery read every in-tree plugin
catalog entry (about 2,700 YAML files, 2-4 s) after the standby took the profile lock, and the start waits for it,
so a rolling update's takeover took 4-5 s to serve instead of under one. The in-tree catalog is parsed once per
process, and a standby parses it before the lock."""
import pytest

from gateway import run_bootstrap
from hermes_cli import plugin_catalog


def _entry(name: str, category: str = "platform") -> str:
    return (f"name: {name}\nrepo: https://github.com/example/{name}\nsha: {'a' * 40}\ntier: community\n"
            f"category: {category}\ndescription: {name}\n")


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    root = tmp_path / "plugin-catalog"
    root.mkdir()
    for index in range(5):
        (root / f"p{index}.yaml").write_text(_entry(f"p{index}"), encoding="utf-8")
    monkeypatch.setattr(plugin_catalog, "get_catalog_dir", lambda: root)
    return root


@pytest.fixture
def yaml_reads(monkeypatch):
    reads = []
    real = plugin_catalog._read_yaml

    def counting(path):
        reads.append(path)
        return real(path)
    monkeypatch.setattr(plugin_catalog, "_read_yaml", counting)
    return reads


def test_the_in_tree_catalog_is_parsed_once(catalog, yaml_reads):
    first = plugin_catalog.load_catalog()
    reads = len(yaml_reads)
    assert reads == 5
    assert [e.name for e in plugin_catalog.load_catalog()] == [e.name for e in first]
    assert len(yaml_reads) == reads


def test_a_changed_catalog_is_parsed_again(catalog, yaml_reads):
    plugin_catalog.load_catalog()
    (catalog / "p1.yaml").write_text(_entry("renamed", "tools") + "# a longer file\n", encoding="utf-8")
    (catalog / "p9.yaml").write_text(_entry("p9"), encoding="utf-8")
    (catalog / "p0.yaml").unlink()
    names = {e.name: e.category for e in plugin_catalog.load_catalog()}
    assert names == {"renamed": "tools", "p2": "platform", "p3": "platform", "p4": "platform", "p9": "platform"}


def test_a_caller_changing_the_list_does_not_change_the_catalog(catalog):
    plugin_catalog.load_catalog().clear()
    assert len(plugin_catalog.load_catalog()) == 5


def test_standby_parses_the_in_tree_catalog_before_the_lock(catalog, yaml_reads, tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("gateway.run.get_hermes_home", lambda: home)
    monkeypatch.setattr("hermes_cli.plugins.discover_plugins", lambda: None)
    run_bootstrap._prewarm_before_runtime_lock()
    assert len(yaml_reads) >= 5
    yaml_reads.clear()
    plugin_catalog.load_catalog()  # what the start's catalog platform recovery reads after the lock
    assert yaml_reads == []

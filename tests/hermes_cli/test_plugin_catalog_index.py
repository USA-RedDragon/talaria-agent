"""The in-tree plugin catalog is parsed at image build, not at every gateway start.

Parsing its ~2700 YAML entries cost ~4 CPU seconds in every gateway (a standby warming before a takeover parsed
it again), for files that never change in an image. ``write_catalog_index`` stores each entry's parsed mapping
by the file's content hash; ``load_catalog`` uses a stored mapping only for a file whose bytes still hash to it."""

from __future__ import annotations

from hermes_cli import plugin_catalog as C

SHA = "a" * 40


def _entry(name, description="x"):
    return (f"name: {name}\nrepo: https://github.com/example/{name}\nsha: {SHA}\n"
            f"description: {description}\ntier: community\ncategory: desktop\n")


def _catalog(tmp_path):
    root = tmp_path / "plugin-catalog"
    root.mkdir()
    for name in ("alpha", "beta", "gamma"):
        (root / f"{name}.yaml").write_text(_entry(name), encoding="utf-8")
    (root / "removed.yaml").write_text("removed: []\n", encoding="utf-8")
    return root


def _count_yaml(monkeypatch):
    parsed = []
    real = C._read_yaml
    monkeypatch.setattr(C, "_read_yaml", lambda path: parsed.append(path.name) or real(path))
    return parsed


def test_indexed_catalog_parses_no_yaml_and_matches(tmp_path, monkeypatch):
    root = _catalog(tmp_path)
    expected = [e.to_dict() for e in C.load_catalog(root)]
    C._catalog_parse_cache.clear()
    assert C.write_catalog_index(root) == 3
    parsed = _count_yaml(monkeypatch)
    assert [e.to_dict() for e in C.load_catalog(root)] == expected
    assert parsed == []


def test_an_edited_entry_is_parsed_again(tmp_path, monkeypatch):
    root = _catalog(tmp_path)
    C.write_catalog_index(root)
    (root / "beta.yaml").write_text(_entry("beta", "edited after the index"), encoding="utf-8")
    (root / "delta.yaml").write_text(_entry("delta"), encoding="utf-8")
    C._catalog_parse_cache.clear()
    parsed = _count_yaml(monkeypatch)
    entries = {e.name: e for e in C.load_catalog(root)}
    assert sorted(parsed) == ["beta.yaml", "delta.yaml"]
    assert entries["beta"].description == "edited after the index"
    assert set(entries) == {"alpha", "beta", "gamma", "delta"}


def test_an_unreadable_index_falls_back_to_yaml(tmp_path, monkeypatch):
    root = _catalog(tmp_path)
    C.write_catalog_index(root)
    (root / C.CATALOG_INDEX).write_text("{not json", encoding="utf-8")
    C._catalog_parse_cache.clear()
    parsed = _count_yaml(monkeypatch)
    assert {e.name for e in C.load_catalog(root)} == {"alpha", "beta", "gamma"}
    assert len(parsed) == 3


def test_the_image_build_writes_the_catalog_index(monkeypatch, tmp_path):
    from docker import build_agent
    calls = []
    monkeypatch.setattr(build_agent, "assemble_image", lambda root: None)
    monkeypatch.setattr(build_agent, "bake_image_bytecode", lambda root, python: {})
    monkeypatch.setattr(C, "write_catalog_index", lambda root: calls.append(root) or 0)
    build_agent.main(tmp_path)
    assert calls == [tmp_path / "plugin-catalog"]

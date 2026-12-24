import os
from pathlib import Path

from agent import coding_context as cc

OLD = (1_000_000, 1_000_000)


def _tree(tmp_path):
    leaf = tmp_path / "a" / "b" / "c"
    leaf.mkdir(parents=True)
    for d in (leaf, leaf.parent, leaf.parent.parent, tmp_path):
        os.utime(d, OLD)
    return leaf


def _count_exists(monkeypatch):
    calls = []
    real = Path.exists

    def exists(self, *a, **kw):
        calls.append(self)
        return real(self, *a, **kw)

    monkeypatch.setattr(Path, "exists", exists)
    return calls


def test_an_unchanged_workspace_is_not_probed_for_every_marker_again(tmp_path, monkeypatch):
    leaf = _tree(tmp_path)
    (tmp_path / "a" / "Makefile").write_text("")
    os.utime(tmp_path / "a", OLD)
    assert cc._marker_root(leaf) == (tmp_path / "a").resolve()
    calls = _count_exists(monkeypatch)
    for _ in range(10):
        assert cc._marker_root(leaf) == (tmp_path / "a").resolve()
    assert not calls


def test_a_marker_appearing_or_going_is_seen(tmp_path, monkeypatch):
    leaf = _tree(tmp_path)
    root = tmp_path.resolve()
    expected = cc._marker_root(leaf)
    assert expected is None or not str(expected).startswith(str(root))
    (leaf.parent / "go.mod").write_text("")
    assert cc._marker_root(leaf) == leaf.parent.resolve()
    os.utime(leaf.parent, OLD)
    assert cc._marker_root(leaf) == leaf.parent.resolve()
    (leaf.parent / "go.mod").unlink()
    assert cc._marker_root(leaf) == expected
    (leaf / "Cargo.toml").write_text("")
    assert cc._marker_root(leaf) == leaf.resolve()


def test_a_dangling_marker_link_is_rechecked(tmp_path):
    leaf = _tree(tmp_path)
    target = tmp_path / "elsewhere"
    (leaf / "package.json").symlink_to(target)
    os.utime(leaf, OLD, follow_symlinks=True)
    before = cc._marker_root(leaf)
    assert before != leaf.resolve()
    target.write_text("{}")
    assert cc._marker_root(leaf) == leaf.resolve()
    assert cc._marker_root(leaf) == leaf.resolve()
    target.unlink()
    assert cc._marker_root(leaf) == before


def test_a_moved_workspace_link_is_followed(tmp_path):
    one, two = _tree(tmp_path / "one"), _tree(tmp_path / "two")
    (two / "pom.xml").write_text("")
    os.utime(two, OLD)
    link = tmp_path / "link"
    link.symlink_to(one)
    first = cc._marker_root(link)
    assert first != two.resolve()
    link.unlink()
    link.symlink_to(two)
    assert cc._marker_root(link) == two.resolve()

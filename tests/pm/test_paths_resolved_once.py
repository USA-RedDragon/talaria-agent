"""``repo_root()`` and ``lockfile_path()`` name the tree this process imported pm from, which does not
move under it. Every terminal command's env build (the managed runtime PATH entries) asks for them
over a hundred times through store lookups, so resolving ``__file__`` on the filesystem each time was
a realpath walk per call."""
from __future__ import annotations

from pathlib import Path

from pm import paths


def test_same_answer_as_resolving_the_module_file():
    here = Path(paths.__file__).resolve().parent
    assert paths.repo_root() == here.parent
    assert paths.lockfile_path() == here / "lock.json"


def test_repeated_lookups_do_not_touch_the_filesystem(monkeypatch):
    paths.repo_root()
    calls = {"n": 0}
    real_resolve = Path.resolve

    def counting_resolve(self, *args, **kwargs):
        calls["n"] += 1
        return real_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", counting_resolve)
    for _ in range(20):
        paths.repo_root()
        paths.lockfile_path()
    assert calls["n"] == 0


def test_a_patched_repo_root_still_steers_the_stamp_location(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "repo_root", lambda: tmp_path.resolve())
    monkeypatch.setenv("HERMES_INSTALL_ROOT", str(tmp_path / "sealed"))
    assert paths.install_stamp_path(tmp_path) == tmp_path / "sealed" / "install-stamp.json"
    other = tmp_path / "other"
    assert paths.install_stamp_path(other) == other / "install-stamp.json"

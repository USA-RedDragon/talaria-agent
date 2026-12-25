"""``profile_scope`` resolves a target folder once per process, not once per call."""

import pathlib
import sys

import persistence_assembly
from persistence_assembly import profile_scope


def _count_resolves(monkeypatch, target):
    real = pathlib.Path.resolve
    calls = []

    def _resolve(self, *args, **kwargs):
        if str(self) == str(target) and sys._getframe(1).f_globals.get("__name__") == "persistence_assembly":
            calls.append(1)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "resolve", _resolve)
    return calls


def test_an_existing_home_is_resolved_once(monkeypatch, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    first = profile_scope(home=home)
    calls = _count_resolves(monkeypatch, home)
    for _ in range(5):
        assert profile_scope(home=home) == first
    assert calls == []


def test_a_symlinked_home_keeps_its_canonical_folder(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    assert profile_scope(home=link).profile_dir == real.resolve()
    assert profile_scope(home=link).profile_dir == real.resolve()


def test_a_missing_home_is_resolved_again_once_it_exists(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "later"
    assert profile_scope(home=link).profile_dir == link
    link.symlink_to(real)
    assert profile_scope(home=link).profile_dir == real.resolve()


def test_the_memo_can_be_reset(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    profile_scope(home=home)
    persistence_assembly.reset_profile_scope_cache()
    assert profile_scope(home=home).profile_dir == home.resolve()

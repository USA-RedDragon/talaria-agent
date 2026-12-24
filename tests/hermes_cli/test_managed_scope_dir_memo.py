import pathlib

from hermes_cli import managed_scope


def _parses(monkeypatch):
    calls = []
    real = pathlib.PurePath.__init__

    def init(self, *args):
        calls.append(args)
        real(self, *args)

    monkeypatch.setattr(pathlib.PurePath, "__init__", init)
    return calls


def test_a_scope_build_parses_no_path(tmp_path, monkeypatch):
    present = tmp_path / "managed"
    present.mkdir()
    for target in (tmp_path / "missing", present):
        monkeypatch.setenv("HERMES_MANAGED_DIR", str(target))
        managed_scope.get_managed_dir()
        calls = _parses(monkeypatch)
        for _ in range(20):
            managed_scope.get_managed_dir()
        monkeypatch.undo()
        assert not calls


def test_the_dir_is_found_and_lost_as_it_comes_and_goes(tmp_path, monkeypatch):
    target = tmp_path / "managed"
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(target))
    assert managed_scope.get_managed_dir() is None
    target.mkdir()
    (target / ".env").write_text("K=1\n")
    assert managed_scope.get_managed_dir() == target
    assert isinstance(managed_scope.get_managed_dir(), pathlib.Path)
    assert managed_scope.load_managed_env() == {"K": "1"}
    (target / ".env").unlink()
    target.rmdir()
    assert managed_scope.get_managed_dir() is None
    assert managed_scope.load_managed_env() == {}
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(tmp_path / "file"))
    assert managed_scope.get_managed_dir() is None
    monkeypatch.setenv("HERMES_MANAGED_DIR", " ")
    assert managed_scope.get_managed_dir() is None

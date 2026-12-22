from pathlib import Path
import sys

import pytest


@pytest.fixture
def homes(tmp_path, monkeypatch):
    home = tmp_path / "home"
    profile = home / "profiles" / "work"
    profile.mkdir(parents=True)
    scratch = tmp_path / "pod"
    monkeypatch.setenv("HERMES_HOME", str(profile))
    monkeypatch.setenv("HERMES_SCRATCH_ROOT", str(scratch))
    return home, profile, scratch


def test_shipped_uv_seed_is_copied_only_to_scratch(homes, tmp_path, monkeypatch):
    from pm import paths
    from pm.packages import uv_cache_dir

    home, _, scratch = homes
    image = tmp_path / "image"
    wheel = Path("archive-v0/ready/wheel.py")
    seed = image / "uv-cache" / wheel
    seed.parent.mkdir(parents=True)
    seed.write_text("wheel", encoding="utf-8")
    monkeypatch.setattr(paths, "store_root", lambda: image / "tools")

    cache = uv_cache_dir()
    assert cache == scratch / "cache" / "uv"
    assert (cache / wheel).read_text(encoding="utf-8") == "wheel"
    assert (cache / ".seeded").is_file()
    assert not (home / "cache").exists()


def test_pnpm_subprocess_uses_scratch_for_store_cache_and_state(homes):
    from pm.packages import pnpm_env

    _, _, scratch = homes
    env = pnpm_env({"PNPM_CONFIG_CACHE_DIR": "old-cache"})
    for kind in ("store", "cache", "state"):
        assert env[f"pnpm_config_{kind}_dir"] == str(scratch / "cache" / "pnpm" / kind)
    assert "PNPM_CONFIG_CACHE_DIR" not in env


def test_download_creates_partials_directory_only_in_scratch(homes):
    from pm.downloader import Download

    home, _, scratch = homes
    assert Download([]).run() == []
    assert (scratch / "cache" / "partials").is_dir()
    assert not (home / "cache").exists()


@pytest.fixture
def stub_wheel_build(monkeypatch):
    import pm
    from pm import _uv, operations
    from pm.environments import venv_python

    monkeypatch.setattr(pm, "ensure_project_environment", operations.ensure_project_environment)
    monkeypatch.setattr(_uv, "_toolchain", lambda *, realize: (Path("unused-uv"), Path(sys.executable)))

    def build(*, out, **kwargs):
        python = venv_python(out)
        python.parent.mkdir(parents=True)
        python.touch()
        (out / "pyvenv.cfg").touch()
        return python

    monkeypatch.setattr(operations, "build_environment", build)


def test_test_environment_writes_and_reads_its_selection_in_scratch(homes, tmp_path, stub_wheel_build):
    from pm.environments import install_key, install_state_dir
    from pm.testenv import ensure_testenv, testenv_python

    home, _, scratch = homes
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text('[project]\nname = "demo"\nversion = "0"\n', encoding="utf-8")
    (project / "uv.lock").touch()

    python = ensure_testenv(project, extras=[])
    state = scratch / "installs" / install_key(project) / "test-environment"
    assert python.is_relative_to(state)
    assert (state / "active.json").is_file()
    assert testenv_python(project) == python
    assert install_state_dir(project) == home / "installs" / install_key(project)
    assert not (home / "installs").exists()


def test_default_side_environment_is_profile_scratch_not_profile_state(homes, stub_wheel_build):
    from pm.operations import ensure_environment, environment_python

    _, profile, scratch = homes
    python = ensure_environment("docs", ["packaging==25.0"], explicit=True)
    state = scratch / "profiles" / "work" / "environments" / "docs"
    assert python.is_relative_to(state)
    assert (state / "active.json").is_file()
    assert environment_python("docs") == python
    assert not (profile / "environments").exists()


def test_side_environment_keeps_explicit_root(homes, tmp_path, stub_wheel_build):
    from pm.operations import ensure_environment, environment_python

    _, _, scratch = homes
    root = tmp_path / "explicit"
    python = ensure_environment("docs", ["packaging==25.0"], root=root, explicit=True)
    assert python.is_relative_to(root)
    assert environment_python("docs", root=root) == python
    assert not scratch.exists()

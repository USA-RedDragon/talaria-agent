import json
import os
import subprocess
import sys


def _check(home, scratch, **overrides):
    env = {**os.environ, "HOME": str(home.parent), "HERMES_HOME": str(home), "HERMES_LOG_TARGET": "stdout-json"}
    env.pop("HERMES_SCRATCH_ROOT", None)
    env.pop("HERMES_SCRATCH_DIR", None)
    for key in ("TMPDIR", "TMP", "TEMP"):
        env.pop(key, None)
    if scratch is not None:
        env["HERMES_SCRATCH_ROOT"] = str(scratch)
    env.update(overrides)
    return subprocess.run([sys.executable, "-B", "-m", "hermes_cli.stateless_check"],
                          env=env, capture_output=True, text=True, check=False)


def test_stateless_check_reports_remaining_startup_paths_without_writing(tmp_path):
    home, scratch = tmp_path / "home", tmp_path / "scratch"
    before = set(tmp_path.iterdir())
    result = _check(home, scratch, TMPDIR=str(tmp_path / "external"))
    assert result.returncode == 1, result.stderr
    report = json.loads(result.stdout)
    assert report["scratch_root"] == str(scratch)
    paths = {item["path"] for item in report["outside_scratch"]}
    assert str(home / "state.db") in paths
    assert str(home / "gateway.lock") in paths
    assert str(home / "config.yaml") in paths
    assert str(tmp_path / "external") in paths
    assert str(home / "logs" / "gateway.log") not in paths
    assert set(tmp_path.iterdir()) == before


def test_stateless_check_requires_an_explicit_scratch_root(tmp_path):
    result = _check(tmp_path / "home", None)
    assert result.returncode == 1, result.stderr
    report = json.loads(result.stdout)
    assert any("HERMES_SCRATCH_ROOT" in error for error in report["errors"])


def test_stateless_check_detects_a_symlinked_log_directory(tmp_path):
    home, scratch, external = (tmp_path / n for n in ("home", "scratch", "external"))
    for path in (home, scratch, external):
        path.mkdir()
    (scratch / "logs").symlink_to(external, target_is_directory=True)
    result = _check(home, scratch, HERMES_LOG_TARGET="file")
    assert result.returncode == 1, result.stderr
    report = json.loads(result.stdout)
    paths = {item["path"] for item in report["outside_scratch"]}
    assert str(external / "gateway.log") in paths
    assert str(home / "logs" / "gateway.log") not in paths
    assert str(external / "stalls") in paths
    assert not list(home.iterdir()) and not list(external.iterdir())


def test_stateless_check_reports_external_dependency_cache(tmp_path):
    outside = tmp_path / "outside-cache"
    result = _check(tmp_path / "home", tmp_path / "scratch", UV_CACHE_DIR=str(outside))
    report = json.loads(result.stdout)
    assert result.returncode == 1
    assert any(item["path"] == str(outside) for item in report["outside_scratch"])


def test_stateless_check_reports_existing_mutable_install_state(tmp_path, monkeypatch):
    from pathlib import Path

    from pm.environments import install_state_dir

    home, scratch = tmp_path / "home", tmp_path / "scratch"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_INSTALL_STATE_DIR", raising=False)
    install = install_state_dir(Path(__file__).resolve().parents[1])
    install.mkdir(parents=True)
    (install / "environments").mkdir()
    result = _check(home, scratch)
    report = json.loads(result.stdout)
    assert result.returncode == 1
    assert any(item["path"] == str(install / "locks" / "install.lock") for item in report["outside_scratch"])
    assert not (install / "locks").exists()

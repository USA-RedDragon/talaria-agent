"""A gateway started without the s6 stage2 hook still refreshes a stale volume selection."""
import json

import pytest

from hermes_cli import venv_sync


def _tree(tmp_path, distribution):
    from pm.paths import install_stamp_path
    root = tmp_path / "tree"
    root.mkdir()
    stamp = install_stamp_path(root)
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.write_text(json.dumps({"distribution": distribution, "updateMechanism": "external"}))
    return root


@pytest.fixture
def refreshed(monkeypatch):
    calls = []
    monkeypatch.setattr("pm.recovery.refresh_dependencies", lambda root: calls.append(root) or "image")
    return calls


def test_docker_with_stale_venv_refreshes(tmp_path, monkeypatch, refreshed):
    monkeypatch.setattr("pm.drift", lambda **k: {"venv": "out of sync with uv.lock"})
    root = _tree(tmp_path, "docker")
    assert venv_sync.refresh_docker_selection(root) == "image"
    assert refreshed == [root]


def test_docker_without_venv_drift_does_nothing(tmp_path, monkeypatch, refreshed):
    monkeypatch.setattr("pm.drift", lambda **k: {"node": "not installed or outdated"})
    assert venv_sync.refresh_docker_selection(_tree(tmp_path, "docker")) is None
    assert refreshed == []


def test_other_stewards_are_left_alone(tmp_path, monkeypatch, refreshed):
    monkeypatch.setattr("pm.drift", lambda **k: {"venv": "out of sync with uv.lock"})
    assert venv_sync.refresh_docker_selection(_tree(tmp_path, "nix")) is None
    assert refreshed == []

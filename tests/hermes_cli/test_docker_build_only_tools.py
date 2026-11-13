"""A sealed Docker image does not report its build-only tools as drift.

``pnpm`` is in the lockfile and installs the JS workspaces in the image's build stage; the runtime
stage never carries it, so every ``hermes`` command in the image printed
``install out of sync (pnpm: not installed or outdated)``.
"""
import json

import pytest

from hermes_cli import venv_sync

PNPM = "pnpm: not installed or outdated"


def _tree(tmp_path, distribution, name="tree"):
    from pm.paths import install_stamp_path
    root = tmp_path / name
    root.mkdir()
    if distribution:
        stamp = install_stamp_path(root)
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.write_text(json.dumps({"distribution": distribution, "updateMechanism": "external"}))
    return root


@pytest.fixture
def drift(monkeypatch):
    problems = []
    monkeypatch.setattr("pm.activate", lambda *a, **k: list(problems))
    return problems


def test_docker_image_ignores_pnpm(tmp_path, drift):
    drift.append(PNPM)
    assert venv_sync.check_runtime(_tree(tmp_path, "docker")) is None


def test_docker_image_still_reports_real_drift(tmp_path, drift):
    drift.extend([PNPM, "node: not installed or outdated"])
    message = venv_sync.check_runtime(_tree(tmp_path, "docker"))
    assert "node: not installed or outdated" in message and "pnpm" not in message
    assert "docker-managed" in message


def test_other_installs_still_report_pnpm(tmp_path, drift):
    drift.append(PNPM)
    assert PNPM in venv_sync.check_runtime(_tree(tmp_path, "nix"))
    assert PNPM in venv_sync.check_runtime(_tree(tmp_path, None, "bare"))

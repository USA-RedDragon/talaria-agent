import json
import os
import time

import pytest

from hermes_cli import venv_sync
from pm.environments import runtime_facts_path, selected_venv, site_packages, venv_python
from pm.lock import Facts
from pm.packages import Venv
from tests.pm._fixtures import python_upgrade as python_upgrade  # noqa: PLC0414

pytestmark = pytest.mark.platforms("posix")


def test_early_recovery_leaves_borrowed_site_packages_selected(tmp_path, monkeypatch):
    from hermes_cli._early_recovery import recover_if_needed
    from pm.environments import install_state_dir

    root = tmp_path / "checkout"
    root.mkdir()
    (root / "pyproject.toml").write_text('[project]\nname="probe"\nversion="1"\n', encoding="utf-8")
    (installed := tmp_path / "prepared-site-packages").mkdir()
    (installed / "aiohttp").mkdir()
    overlay = install_state_dir(root) / "environments" / "borrowed" / "venv"
    site = site_packages(overlay)
    site.parent.mkdir(parents=True)
    site.symlink_to(installed, target_is_directory=True)
    (overlay / "pyvenv.cfg").write_text("hermes-pm-built = true\n", encoding="utf-8")
    facts = runtime_facts_path(root)
    record = json.dumps({"schema": 1, "packages": {"venv": {"environment": str(overlay)}}})
    facts.write_text(record, encoding="utf-8")
    monkeypatch.setattr("pm.client.sync_venv", lambda **_: pytest.fail("borrowed dependencies were rebuilt"))

    assert not recover_if_needed(root, argv=["gateway", "run"])
    assert selected_venv(root) == overlay
    assert (site_packages(selected_venv(root)) / "aiohttp").is_dir()
    assert facts.read_text(encoding="utf-8") == record


def test_interpreter_loss_does_not_replace_a_generation_with_unknown_extras(python_upgrade):
    from pm.package import InstallError
    from pm.recovery import ensure_venv_interpreter

    root, previous, deploy = python_upgrade
    facts = runtime_facts_path(root)
    state = json.loads(facts.read_text(encoding="utf-8"))
    del state["packages"]["venv"]["extras"]
    record = json.dumps(state)
    facts.write_text(record, encoding="utf-8")
    deploy("python-B")
    assert not venv_python(previous).is_file()

    with pytest.raises(InstallError, match="recorded dependency selection is incomplete"):
        ensure_venv_interpreter(root)
    assert selected_venv(root) == previous
    assert facts.read_text(encoding="utf-8") == record


def test_rebuild_after_interpreter_loss_retains_recorded_extras(python_upgrade):
    from pm.recovery import ensure_venv_interpreter

    root, previous, deploy = python_upgrade
    facts = Facts(runtime_facts_path(root))
    before = facts.get("venv")["extras"]
    assert before == ["probe"]
    current_python = deploy("python-B")
    assert not venv_python(previous).is_file()

    ensure_venv_interpreter(root)
    selected = selected_venv(root)
    assert selected != previous
    assert venv_python(selected).readlink() == current_python
    assert Facts(runtime_facts_path(root)).get("venv")["extras"] == before
    assert (site_packages(selected) / "upgrade_probe.py").is_file()


def test_environment_key_tracks_locked_python_build(python_upgrade):
    root, _, deploy = python_upgrade
    facts = Facts(runtime_facts_path(root)).get("venv")
    package = Venv(root)
    assert package.expected_stamp(["probe"], plugin_dirs=[]) == facts["stamp"]

    deploy("python-B")
    assert package.expected_stamp(["probe"], plugin_dirs=[]) != facts["stamp"]


def test_early_recovery_rebuilds_before_activating_dangling_generation(python_upgrade):
    from hermes_cli._early_recovery import recover_if_needed

    root, previous, deploy = python_upgrade
    current_python = deploy("python-B")
    assert not venv_python(previous).exists()

    assert recover_if_needed(root, argv=["gateway", "run"])
    assert selected_venv(root) != previous
    assert venv_python(selected_venv(root)).readlink() == current_python


def test_boot_refresh_rebuilds_matching_stamp_with_dangling_python(python_upgrade):
    root, previous, deploy = python_upgrade
    current_python = deploy("python-B", change_pin=False)
    assert not venv_python(previous).exists()

    assert venv_sync.refresh_docker_selection(root) == "rebuilt"
    assert selected_venv(root) != previous
    assert venv_python(selected_venv(root)).readlink() == current_python
    assert venv_sync.refresh_docker_selection(root) is None


def test_docker_boot_collects_aged_unselected_generations_when_current(python_upgrade):
    from pm import sync_venv

    root, previous, deploy = python_upgrade
    deploy("python-B")
    sync_venv(explicit=True)
    marker = previous.parent / ".lease-managed"
    aged = time.time() - 90_000
    os.utime(marker, (aged, aged))

    assert venv_sync.refresh_docker_selection(root) is None
    assert not previous.parent.exists()
    assert venv_python(selected_venv(root)).is_file()

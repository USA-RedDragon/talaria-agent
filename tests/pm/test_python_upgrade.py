import os
import time

import pytest

from hermes_cli import venv_sync
from pm.environments import runtime_facts_path, selected_venv, venv_python
from pm.lock import Facts
from pm.packages import Venv
from tests.pm._fixtures import python_upgrade as python_upgrade  # noqa: PLC0414

pytestmark = pytest.mark.platforms("posix")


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

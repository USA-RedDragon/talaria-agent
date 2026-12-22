import pytest

from hermes_cli import install_identity, profiles


def test_install_pin_takes_precedence_without_a_volume(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "not-provisioned"))
    monkeypatch.setenv("HERMES_INSTALL_ID", "f" * 32)
    assert install_identity.get_install_id(cache={"value": "a" * 32}) == "f" * 32
    assert not (tmp_path / "not-provisioned").exists()


def test_install_pin_cannot_silently_fall_back(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "not-provisioned"))
    monkeypatch.setenv("HERMES_INSTALL_ID", "wrong")
    with pytest.raises(ValueError, match="HERMES_INSTALL_ID"):
        install_identity.get_install_id(cache={})
    assert not (tmp_path / "not-provisioned").exists()


def test_launch_profile_pin_does_not_rename_routed_profile(monkeypatch, tmp_path):
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    root = tmp_path / "launch"
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setenv("HERMES_PROFILE_NAME", "launch")
    assert profiles.get_active_profile_name() == "launch"
    token = set_hermes_home_override(root / "profiles" / "routed")
    try:
        assert profiles.get_active_profile_name() == "routed"
    finally:
        reset_hermes_home_override(token)


def test_pod_uid_is_stable_across_container_restarts_but_epoch_is_not(monkeypatch):
    from hermes_cli import deployment_identity

    monkeypatch.setenv("HERMES_POD_UID", "fixture-pod")
    first = deployment_identity.pod_identity()
    assert first.pod_id == "fixture-pod"
    assert deployment_identity.pod_identity() == first
    monkeypatch.setattr(deployment_identity.os, "getpid", lambda: -1)
    second = deployment_identity.pod_identity()
    assert second.pod_id == first.pod_id
    assert second.epoch != first.epoch

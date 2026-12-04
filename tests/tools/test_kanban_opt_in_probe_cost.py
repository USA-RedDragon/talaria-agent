"""The kanban check_fns run on every tool-definition build and every ``session.info`` (the banner's
availability section). Their profile opt-in answer only changes with the config (or the registry /
plugin toolsets it resolves against), so re-deriving it per platform on every probe, which reloads
toolset composites and reads the auth stores for xAI credentials, must happen once per change."""
from __future__ import annotations

import pytest


@pytest.fixture
def counted(monkeypatch):
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    import hermes_cli.auth_xai as auth_xai
    import hermes_cli.tools_config as tools_config

    calls = {"platform_tools": 0, "xai_reads": 0}
    real_platform_tools = tools_config._get_platform_tools
    real_xai = auth_xai._read_xai_oauth_tokens

    def platform_tools(*args, **kwargs):
        calls["platform_tools"] += 1
        return real_platform_tools(*args, **kwargs)

    def xai(*args, **kwargs):
        calls["xai_reads"] += 1
        return real_xai(*args, **kwargs)

    monkeypatch.setattr(tools_config, "_get_platform_tools", platform_tools)
    monkeypatch.setattr(auth_xai, "_read_xai_oauth_tokens", xai)
    import hermes_cli.auth as auth
    monkeypatch.setattr(auth, "_read_xai_oauth_tokens", xai, raising=False)
    return calls


def _save(platforms):
    from hermes_cli.config import save_config
    save_config({"platform_toolsets": platforms})


def test_unchanged_config_derives_the_opt_in_once(counted):
    from tools.kanban_tools import _profile_has_kanban_toolset

    _save({"cli": ["hermes-cli"], "telegram": ["hermes-telegram"], "discord": ["hermes-discord"]})
    assert _profile_has_kanban_toolset() is False
    first = dict(counted)
    assert first["platform_tools"] >= 3  # a cold process derives again after loading plugin toolsets
    for _ in range(3):
        assert _profile_has_kanban_toolset() is False
    assert counted == first, "an unchanged config re-derived every platform's toolsets"


def test_two_availability_builds_derive_the_opt_in_once(counted):
    """``session.info`` -> compute_toolset_availability probes both kanban check_fns per call."""
    from hermes_cli.banner import compute_toolset_availability

    _save({"cli": ["hermes-cli"], "telegram": ["hermes-telegram"]})
    compute_toolset_availability(["hermes-cli"])
    first = dict(counted)
    assert first["platform_tools"] >= 2
    compute_toolset_availability(["hermes-cli"])
    assert counted == first


def test_config_edit_is_seen_on_the_next_call(counted):
    from tools.kanban_tools import _profile_has_kanban_toolset

    _save({"cli": ["hermes-cli"], "telegram": ["file"]})
    assert _profile_has_kanban_toolset() is False
    _save({"cli": ["hermes-cli"], "telegram": ["file", "kanban"]})
    assert _profile_has_kanban_toolset() is True
    _save({"cli": ["hermes-cli"], "telegram": ["file"]})
    assert _profile_has_kanban_toolset() is False


def test_legacy_profile_opt_in_and_requested_scope_still_decide(counted):
    from hermes_cli.config import save_config
    from tools.kanban_tools import _profile_has_kanban_toolset
    from tools.kanban_toolset_context import scoped_kanban_toolset_selection

    _save({"telegram": ["file", "kanban"]})
    assert _profile_has_kanban_toolset() is True
    with scoped_kanban_toolset_selection(["file"]):
        assert _profile_has_kanban_toolset() is False  # never borrows another platform's opt-in
    with scoped_kanban_toolset_selection(["kanban"]):
        assert _profile_has_kanban_toolset() is True
    save_config({"toolsets": ["kanban"], "platform_toolsets": {"cli": ["file"]}})
    with scoped_kanban_toolset_selection(["file"]):
        assert _profile_has_kanban_toolset() is True


def test_each_profile_keeps_its_own_answer(counted, tmp_path):
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from tools.kanban_tools import _profile_has_kanban_toolset

    _save({"telegram": ["file", "kanban"]})
    assert _profile_has_kanban_toolset() is True
    token = set_hermes_home_override(tmp_path / "profiles" / "other")
    try:
        _save({"telegram": ["file"]})
        assert _profile_has_kanban_toolset() is False
    finally:
        reset_hermes_home_override(token)
    assert _profile_has_kanban_toolset() is True


def test_registry_change_rederives(counted):
    from tools.kanban_tools import _profile_has_kanban_toolset
    from tools.registry import registry

    _save({"telegram": ["file"]})
    _profile_has_kanban_toolset()
    before = counted["platform_tools"]
    registry._generation += 1
    try:
        _profile_has_kanban_toolset()
    finally:
        registry._generation -= 1
    assert counted["platform_tools"] > before

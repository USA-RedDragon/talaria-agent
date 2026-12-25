"""Per-request custom-provider route lookups read the config without a defensive deepcopy."""

import hermes_cli.config as config_mod
from hermes_cli.config_providers import (
    get_custom_provider_session_affinity_header,
    get_custom_provider_slot_pool,
)


def _count_loads(monkeypatch):
    real = config_mod._load_config_impl
    copies = []

    def counting(*args, **kwargs):
        copies.append(kwargs.get("want_deepcopy", args[0] if args else None))
        return real(*args, **kwargs)

    monkeypatch.setattr(config_mod, "_load_config_impl", counting)
    return copies


def test_route_lookups_without_a_config_do_not_deepcopy_it(monkeypatch):
    config_mod.save_config({"providers": {"pool": {"api": "http://127.0.0.1:8080/v1", "session_affinity_header": "X-Chat",
                                                   "slot_pool": [0, 2]}}})
    copies = _count_loads(monkeypatch)
    assert get_custom_provider_session_affinity_header("http://127.0.0.1:8080/v1") == "X-Chat"
    assert get_custom_provider_slot_pool("http://127.0.0.1:8080/v1") == [0, 2]
    assert get_custom_provider_session_affinity_header("process://other") == ""
    assert copies and True not in copies


def test_returned_slot_pool_is_the_callers_own(monkeypatch):
    config_mod.save_config({"providers": {"pool": {"api": "http://127.0.0.1:8080/v1", "slot_pool": [0, 2]}}})
    get_custom_provider_slot_pool("http://127.0.0.1:8080/v1").append(9)
    assert get_custom_provider_slot_pool("http://127.0.0.1:8080/v1") == [0, 2]


def test_tool_outcome_flag_reads_config_without_a_deepcopy(monkeypatch):
    from agent.tool_executor import _tool_outcome_metadata_enabled

    config_mod.save_config({"sessions": {"tool_outcome_metadata": True}})
    copies = _count_loads(monkeypatch)
    assert _tool_outcome_metadata_enabled() is True
    assert copies and True not in copies

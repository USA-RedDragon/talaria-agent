"""Per-provider ``slot_pool``: a chat on a multi-slot llama-server is pinned to one slot of the pool.

llama-server fills each prompt batch in slot-id order, so a long chat prefill on a low slot starves the short
safety-judge reviews pinned below it. A pool of the high slots keeps chats behind the judge's slots. Off unless
configured; a caller-pinned ``id_slot`` wins.
"""

from __future__ import annotations

from unittest.mock import patch

from agent.chat_completion_helpers import build_api_kwargs
from run_agent import AIAgent

_MSGS = [{"role": "user", "content": "hello"}]
_BASE = "http://judge.lan:11434/v1"


def _agent(session_id):
    return AIAgent(api_key="k", base_url=_BASE, model="qwen", provider="local-judge", api_mode="chat_completions",
                   quiet_mode=True, skip_context_files=True, skip_memory=True, session_id=session_id)


def _providers(pool):
    entry = {"name": "local-judge", "provider_key": "local-judge", "base_url": _BASE}
    if pool is not None:
        entry["slot_pool"] = pool
    return patch("hermes_cli.config.get_compatible_custom_providers", return_value=[entry])


def _slot(agent):
    return (build_api_kwargs(agent, _MSGS).get("extra_body") or {}).get("id_slot")


def test_a_chat_is_pinned_to_one_slot_of_the_pool_and_keeps_it():
    with _providers([4, 5, 6, 7]):
        slots = {_slot(_agent(f"sess-{i}")) for i in range(40)}
        assert slots == {4, 5, 6, 7}
        assert _slot(_agent("sess-A")) == _slot(_agent("sess-A"))


def test_no_pool_pins_nothing_and_a_caller_pin_wins():
    with _providers(None):
        assert _slot(_agent("sess-A")) is None
    with _providers([4, 5]):
        pinned = _agent("sess-A")
        pinned.request_overrides = {"extra_body": {"id_slot": 0}}
        assert _slot(pinned) == 0


def test_a_malformed_pool_pins_nothing():
    for bad in ([], ["a"], "4,5", [-1], [True]):
        with _providers(bad):
            assert _slot(_agent("sess-A")) is None, bad


def test_a_providers_map_entry_carries_its_slot_pool():
    from hermes_cli.config import get_custom_provider_slot_pool
    cfg = {"providers": {"local-judge": {"name": "Local judge", "base_url": _BASE, "api_mode": "chat_completions",
                                         "models": ["qwen"], "slot_pool": [4, 5, 6, 7]}}}
    assert get_custom_provider_slot_pool(_BASE, config=cfg) == [4, 5, 6, 7]

"""A resumed subagent whose stored provider is the Claude account pool follows its chat onto an Anthropic API-key
provider when the chat has moved to one since the subagent was spawned. The account is the user's pick, so a subagent
that comes back after the pick must not go on billing the pool. Real route resolution; the runtime provider answers for
the providers named here."""

import json
from types import SimpleNamespace
from unittest.mock import patch

from tests.tools.test_delegation_claude_family import API, CFG, POOL_URL, _Backend, _parent, _runtime

POOL_ROUTE = {"backend": "route-family", "label": "sonnet", "route": {"provider": "claude-pool", "model": "claude-sonnet-5-5"}}


class _Db:
    """The state of one chat row: the runtime its last turn recorded, as the gateway syncs it (the storage
    interface's ``sessions.get`` and ``lineage.tip``)."""

    def __init__(self, runtime=None, tip=None):
        row = SimpleNamespace(model_config={"gateway_runtime": runtime} if runtime else {})
        self.sessions = SimpleNamespace(get=lambda session_id: row)
        self.lineage = SimpleNamespace(tip=lambda session_id: tip or session_id)


def _on(provider):
    base_url = POOL_URL if provider == "claude-pool" else API
    return {"provider": provider, "base_url": base_url,
            "api_mode": "chat_completions" if provider == "claude-pool" else "anthropic_messages"}


def _resume(snapshot_parent, db, saved=POOL_ROUTE):
    from tools.delegate_tool_handoff import _ResumedUnit, _ResumeParent, _parent_snapshot

    snap = json.loads(json.dumps(_parent_snapshot(snapshot_parent), default=str))
    snap["session_id"] = "chat"
    parent = _ResumeParent(snap, db)
    with (patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=_runtime),
          patch("tools.delegate_tool_routes._active_provider", return_value=_Backend())):
        return _ResumedUnit._route(SimpleNamespace(), 0, {"route": saved}, parent, CFG), parent


def test_a_carried_pool_subagent_resumes_on_the_provider_its_chat_moved_to():
    spawned_on_pool = _parent("claude-pool", base_url=POOL_URL)
    route, parent = _resume(spawned_on_pool, _Db(_on("claude-api-caam")))
    assert route.creds["provider"] == "claude-api-caam" and route.creds["model"] == "claude-sonnet-5-5"
    assert route.creds["api_key"] == "key-claude-api-caam" and parent._delegate_claude_account == "claude-api-caam"


def test_a_carried_pool_subagent_stays_on_the_pool_while_its_chat_is_on_it():
    route, _ = _resume(_parent("claude-pool", base_url=POOL_URL), _Db(_on("claude-pool")))
    assert route.creds["provider"] == "claude-pool"


def test_a_chat_that_moved_back_to_the_pool_is_not_followed_to_its_old_account():
    spawned_on_account = _parent("claude-api-jaam")
    route, _ = _resume(spawned_on_account, _Db(_on("claude-pool")))
    assert route.creds["provider"] == "claude-pool"


def test_the_chats_row_is_read_at_its_compression_tip():
    db = _Db(_on("claude-api-jaam"), tip="tip")
    at_tip, empty = db.sessions.get("tip"), SimpleNamespace(model_config={})
    db.sessions = SimpleNamespace(get=lambda session_id: at_tip if session_id == "tip" else empty)
    route, _ = _resume(_parent("claude-pool", base_url=POOL_URL), db)
    assert route.creds["provider"] == "claude-api-jaam"


def test_a_row_that_cannot_be_read_leaves_the_recorded_answer_in_force():
    route, _ = _resume(_parent("claude-pool", base_url=POOL_URL), _Db(None))
    assert route.creds["provider"] == "claude-pool"


def test_a_stored_api_route_keeps_its_account_when_the_chat_is_on_another():
    saved = {**POOL_ROUTE, "route": {"provider": "claude-api-jaam", "model": "claude-sonnet-5-5"}}
    route, _ = _resume(_parent("claude-pool", base_url=POOL_URL), _Db(_on("claude-api-caam")), saved)
    assert route.creds["provider"] == "claude-api-jaam"

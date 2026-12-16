"""Tests for the Codex upstream-quota-restored probe and cooldown clearing.

Covers issue #43747 (externally-reset variant): Codex 429s persist a
``last_error_reset_at`` that can be days in the future, but the upstream
window can reopen early (banked reset redeemed, plan upgrade, upstream
reset).  Hermes must detect that and lift the stale local cooldown instead
of refusing requests until re-auth.
"""

import base64
import json
import time
from types import SimpleNamespace

import pytest

import hermes_cli.auth as auth_mod
from hermes_cli import auth_codex
from hermes_cli.auth import (
    AuthError,
    _codex_usage_probe_url,
    _is_codex_rate_limit_shaped,
    _probe_codex_quota_restored,
    clear_codex_pool_quota_cooldowns,
    resolve_codex_runtime_credentials,
)


@pytest.fixture(autouse=True)
def _clear_probe_cache():
    auth_mod._codex_quota_probe_cache.clear()
    yield
    auth_mod._codex_quota_probe_cache.clear()


def _jwt(claims: dict) -> str:
    def _part(payload: dict) -> str:
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    return f"{_part({'alg': 'none'})}.{_part(claims)}.sig"


class _StubResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            import httpx

            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}", request=None, response=self  # type: ignore[arg-type]
            )


class _StubClient:
    def __init__(self, calls, response):
        self._calls = calls
        self._response = response

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def get(self, url, headers=None):
        self._calls.append({"url": url, "headers": dict(headers or {})})
        return self._response


def _patch_httpx(monkeypatch, response, calls=None):
    calls = calls if calls is not None else []
    monkeypatch.setattr(
        auth_mod.httpx, "Client", lambda **kwargs: _StubClient(calls, response)
    )
    return calls


def _usage_payload(primary_used: float, secondary_used: float) -> dict:
    return {
        "rate_limit": {
            "primary_window": {"used_percent": primary_used},
            "secondary_window": {"used_percent": secondary_used},
        }
    }


# ---------------------------------------------------------------------------
# _is_codex_rate_limit_shaped
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# _codex_usage_probe_url
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# _probe_codex_quota_restored
# ---------------------------------------------------------------------------




def test_probe_sends_chatgpt_account_id_from_jwt(monkeypatch):
    calls = _patch_httpx(monkeypatch, _StubResponse(200, _usage_payload(0.0, 0.0)))
    token = _jwt(
        {
            "exp": time.time() + 3600,
            "https://api.openai.com/auth": {"chatgpt_account_id": "acct-123"},
        }
    )
    assert _probe_codex_quota_restored(token) is True
    assert calls[0]["headers"].get("ChatGPT-Account-ID") == "acct-123"


# ---------------------------------------------------------------------------
# clear_codex_pool_quota_cooldowns
# ---------------------------------------------------------------------------


def _write_auth_store(hermes_home, payload):
    hermes_home.mkdir(parents=True, exist_ok=True)
    (hermes_home / "auth.json").write_text(json.dumps(payload, indent=2))


def _exhausted_pool_store(now=None):
    now = now or time.time()
    return {
        "version": 1,
        "providers": {},
        "credential_pool": {
            "openai-codex": [
                {
                    "id": "cred-quota",
                    "label": "quota-frozen",
                    "auth_type": "oauth",
                    "priority": 0,
                    "source": "device_code",
                    "access_token": "tok-quota",
                    "last_status": "exhausted",
                    "last_status_at": now,
                    "last_error_code": 429,
                    "last_error_reason": "usage_limit_reached",
                    "last_error_message": "The usage limit has been reached",
                    "last_error_reset_at": now + 6 * 24 * 3600,
                },
                {
                    "id": "cred-dead",
                    "label": "revoked",
                    "auth_type": "oauth",
                    "priority": 1,
                    "source": "device_code",
                    "access_token": "tok-dead",
                    "last_status": "dead",
                    "last_status_at": now,
                    "last_error_code": 401,
                    "last_error_reason": "token_invalidated",
                },
                {
                    "id": "cred-auth",
                    "label": "auth-failure",
                    "auth_type": "oauth",
                    "priority": 2,
                    "source": "device_code",
                    "access_token": "tok-auth",
                    "last_status": "exhausted",
                    "last_status_at": now,
                    "last_error_code": 401,
                    "last_error_reason": "token_expired",
                },
            ]
        },
    }






# ---------------------------------------------------------------------------
# resolve_codex_runtime_credentials — stale cooldown lifted by live probe
# ---------------------------------------------------------------------------


def _pool_only_rate_limited_store(now=None):
    now = now or time.time()
    return {
        "version": 1,
        "providers": {},
        "credential_pool": {
            "openai-codex": [
                {
                    "id": "cred-quota",
                    "label": "quota-frozen",
                    "auth_type": "oauth",
                    "priority": 0,
                    "source": "device_code",
                    "access_token": "tok-quota",
                    "last_status": "exhausted",
                    "last_status_at": now,
                    "last_error_code": 429,
                    "last_error_reason": "usage_limit_reached",
                    "last_error_message": "The usage limit has been reached",
                    "last_error_reset_at": now + 3 * 24 * 3600,
                }
            ]
        },
    }


@pytest.mark.parametrize("age,known_reset", [(61, False), (213, True), (6500, True)])
@pytest.mark.asyncio
async def test_delegation_rechecks_cooldown(tmp_path, monkeypatch, age, known_reset, caplog):
    import threading
    from agent.credential_pool import load_pool
    from tools.delegate_tool_config import _runtime_provider_credentials

    store = _pool_only_rate_limited_store()
    entry = store["credential_pool"]["openai-codex"][0]
    token = _jwt({"exp": time.time() + 86400})
    auth_codex._clear_pool_entry_status(entry)
    entry.update(access_token=token, refresh_token="rf-test")
    _write_auth_store(tmp_path, store)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    calls = []
    reset = time.time() + 6 * 86400
    # A real 429 triggers rotation, which immediately observes a full weekly
    # window. A redeemed reset at T+200 cannot change that cached response.
    response = _StubResponse(200, {"rate_limit": {"allowed": False, "primary_window": {
        "used_percent": 100, "reset_at": reset}}}) if known_reset else _StubResponse(429, {})
    _patch_httpx(monkeypatch, response, calls)
    pool = load_pool("openai-codex")
    pool.mark_exhausted_and_rotate(status_code=429, credential_id=entry["id"],
                                   error_context={"reset_at": reset, "message": "The usage limit has been reached"})
    assert auth_codex._codex_pool_rate_limit_status()
    assert len(calls) == 1
    key = auth_codex._codex_quota_probe_cache_key(token)
    from dataclasses import replace
    denial = auth_mod._codex_quota_probe_cache[key]
    assert denial.restored is False
    if known_reset:
        assert denial.reset_at == reset
    auth_mod._codex_quota_probe_cache[key] = replace(denial, checked=denial.checked - age)
    calls.clear()
    with pytest.raises(AuthError):
        resolve_codex_runtime_credentials(read_only=True)
    assert not calls
    caplog.clear()
    threads = []
    def client(**kwargs):
        threads.append(threading.get_ident())
        return _StubClient(calls, _StubResponse(200, {"rate_limit": {"allowed": True,
            "primary_window": {"used_percent": 0, "reset_at": time.time() + 7 * 86400}}}))
    monkeypatch.setattr(auth_mod.httpx, "Client", client)
    creds = _runtime_provider_credentials({"provider": "openai-codex", "model": "gpt-6.3-astra"}, None)
    assert creds["api_key"] == token
    assert [c["url"] for c in calls] == ["https://chatgpt.com/backend-api/wham/usage"]
    assert auth_codex._codex_pool_rate_limit_status() is None
    assert threading.get_ident() not in threads
    import logging
    from hermes_logging import COMPONENT_PREFIXES, _ComponentFilter
    gateway = _ComponentFilter(COMPONENT_PREFIXES["gateway"])
    assert any(record.levelno == logging.INFO and "restored=True" in record.getMessage()
               and gateway.filter(record) for record in caplog.records)


@pytest.mark.parametrize("pinned,zone,expected", [
    (True, "America/Chicago", "Tue Dec 22, 12:26 AM CST"),
    (False, None, "Tue Dec 22, 6:26 AM UTC"),
])
def test_delegation_quota_error_only_lists_runnable_options(tmp_path, monkeypatch, pinned, zone, expected):
    from datetime import UTC, datetime
    from tools import delegate_tool_routes as routes

    now = datetime(2026, 12, 15, 6, 25, tzinfo=UTC).timestamp()
    monkeypatch.setattr(time, "time", lambda: now)
    store = _pool_only_rate_limited_store()
    row = store["credential_pool"]["openai-codex"][0]
    row["access_token"] = _jwt({"exp": time.time() + 3600})
    monkeypatch.delenv("HERMES_TIMEZONE", raising=False)
    if zone:
        (tmp_path / "config.yaml").write_text(f"timezone: {zone}\n")
    row["last_error_reset_at"] = datetime(2026, 12, 22, 6, 26, tzinfo=UTC).timestamp()
    _write_auth_store(tmp_path, store)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    calls = _patch_httpx(monkeypatch, _StubResponse(200, _usage_payload(0, 100)))

    class Routes:
        name = "model_map"

        def task_parameters(self, config):
            return {"option": {"enum": ["astra", "working", "blocked", "broken"]}}

        def route_task(self, task, config):
            pin = pinned and task.get("session_id") == "chat" and not task.get("diagnostic")
            option = "astra" if pin else task.get("option")
            if not option:
                return {}  # losing the chat identity silently inherits the parent's model
            if option == "astra":
                return {"label": option, "provider": "openai-codex", "model": "gpt-6.3-astra",
                        **({"pinned_option": option, "fallback_providers": []} if pin else {})}
            if option == "blocked":
                raise routes.DelegationRouteError("disabled")
            return {"label": option, "model": "test", "api_key": "test", "base_url": "http://localhost:9/v1",
                    "reasoning_effort": "typo" if option == "broken" else None}

    monkeypatch.setattr(routes, "_active_provider", lambda config: Routes())
    parent = SimpleNamespace(session_id="chat")
    task = {"goal": "test", "session_id": "spoofed", "diagnostic": True} if pinned else {"option": "astra"}
    cfg = {"fallback_providers": [{"provider": "other"}]}
    for request in ([{"goal": "test"}, task] if pinned else [task, task]):
        result, error = routes.resolve_task_routes([request], cfg, parent)
        assert not error
        message = result[0].error
        assert message and "quota exhausted" in message and "Credentials are still valid." in message
        assert f"resets {expected}" in message
        assert "API key" not in message and "delegation.base_url" not in message and "openrouter" not in message
        assert message.endswith("Runnable routes: working.")
        assert ("not used because this chat is pinned to astra" in message) is pinned
    assert len(calls) == 1
    assert auth_codex._codex_pool_rate_limit_status()
    if pinned:
        clear_codex_pool_quota_cooldowns()
        result, error = routes.resolve_task_routes([{"goal": "test"}], cfg, parent)
        assert not error and not result[0].error
        assert result[0].label == "astra" and result[0].creds["model"] == "gpt-6.3-astra"
        assert result[0].routing_cfg["fallback_providers"] == []


@pytest.mark.parametrize("via_delegation", [True, False])
def test_delegation_rechecks_at_earliest_exhausted_window(tmp_path, monkeypatch, via_delegation):
    from tools.delegate_tool_config import _runtime_provider_credentials

    now = time.time()
    store = _pool_only_rate_limited_store(now)
    row = store["credential_pool"]["openai-codex"][0]
    row["access_token"] = _jwt({"exp": now + 3600})
    _write_auth_store(tmp_path, store)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    payload = _usage_payload(100, 0)
    payload["rate_limit"]["primary_window"]["reset_at"] = now + 40
    payload["rate_limit"]["secondary_window"]["reset_at"] = now + 1
    payload["additional_rate_limits"] = [
        {"rate_limit": {"primary_window": {"used_percent": 100, "reset_at": now + 100}}}]
    response = _StubResponse(200, payload)
    calls = _patch_httpx(monkeypatch, response)
    route = {"provider": "openai-codex", "model": "gpt-6.3-astra"}
    def resolve():
        if via_delegation:
            return _runtime_provider_credentials(route, None)
        return resolve_codex_runtime_credentials()

    with pytest.raises((ValueError, AuthError), match="quota exhausted"):
        resolve()
    assert auth_codex._codex_pool_rate_limit_status()["reset_at"] == now + 40
    response._payload = {"rate_limit": {"primary_window": {"used_percent": 0, "reset_at": now + 604840},
                                        "secondary_window": None}, "additional_rate_limits": None}
    monkeypatch.setattr(time, "time", lambda: now + 39)
    with pytest.raises((ValueError, AuthError), match="quota exhausted"):
        resolve()
    assert len(calls) == 1
    monkeypatch.setattr(time, "time", lambda: now + 41)
    assert resolve()["api_key"] == row["access_token"]
    assert len(calls) == 2
    assert auth_mod.read_credential_pool("openai-codex")[0]["last_error_reset_at"] is None


def test_resolver_recovers_when_probe_confirms_reset(tmp_path, monkeypatch):
    """The screenshot bug: pool-only cooldown raises `quota exhausted (429);
    retry after Ns` even though the upstream window already reset.  A positive
    probe must clear the cooldown and return the pool credential."""
    hermes_home = tmp_path / "hermes"
    _write_auth_store(hermes_home, _pool_only_rate_limited_store())
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    monkeypatch.setattr(
        auth_mod, "_probe_codex_quota_restored", lambda token, **kw: True
    )
    monkeypatch.setattr(
        auth_codex, "_probe_codex_quota_restored", lambda token, **kw: True
    )

    resolved = resolve_codex_runtime_credentials()
    assert resolved["api_key"] == "tok-quota"
    assert resolved["source"] == "credential_pool"

    store = json.loads((hermes_home / "auth.json").read_text())
    entry = store["credential_pool"]["openai-codex"][0]
    assert entry["last_status"] is None
    assert entry["last_error_reset_at"] is None


def test_resolver_selects_entry_with_expired_millisecond_reset(tmp_path, monkeypatch):
    """#103349: a millisecond ``last_error_reset_at`` that is already in the past must not
    read as far-future in selection while the rate-limit lookup reads it as elapsed."""
    now = time.time()
    store = _pool_only_rate_limited_store(now)
    main = store["credential_pool"]["openai-codex"][0]
    main["access_token"] = "tok-main"
    main["last_error_reset_at"] = (now - 3600) * 1000
    reserve = dict(main)
    reserve.update(
        {
            "id": "cred-reserve",
            "access_token": "tok-reserve",
            "priority": 1,
            "last_error_reset_at": now + 886,
        }
    )
    store["credential_pool"]["openai-codex"].append(reserve)
    hermes_home = tmp_path / "hermes"
    _write_auth_store(hermes_home, store)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setattr(auth_mod, "_probe_codex_quota_restored", lambda token, **kw: False)
    monkeypatch.setattr(auth_codex, "_probe_codex_quota_restored", lambda token, **kw: False)

    resolved = resolve_codex_runtime_credentials()

    assert resolved["api_key"] == "tok-main"
    assert resolved["source"] == "credential_pool"




# ---------------------------------------------------------------------------
# CredentialPool._available_entries — frozen entry recovers via probe
# ---------------------------------------------------------------------------




def test_pool_probe_not_fired_for_non_quota_exhaustion(tmp_path, monkeypatch):
    """Entries frozen by auth-shaped failures must not trigger the probe."""
    now = time.time()
    store = _pool_only_rate_limited_store(now)
    entry = store["credential_pool"]["openai-codex"][0]
    entry["last_error_code"] = 401
    entry["last_error_reason"] = "token_expired"
    entry["last_error_message"] = "expired"
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    _write_auth_store(tmp_path / "hermes", store)

    from agent.credential_pool import load_pool

    pool = load_pool("openai-codex")
    probes = []

    def _spy(token, **kw):
        probes.append(token)
        return True

    monkeypatch.setattr(auth_mod, "_probe_codex_quota_restored", _spy)
    monkeypatch.setattr(auth_codex, "_probe_codex_quota_restored", _spy)
    pool._available_entries(clear_expired=True, refresh=False)
    assert probes == []




# ---------------------------------------------------------------------------
# /usage reset redemption clears persisted pool cooldowns
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# #89415 — the mid-cooldown probe must refresh an expired stored token first
# ---------------------------------------------------------------------------


def _expired_jwt_pool_store(now):
    store = _pool_only_rate_limited_store(now)
    entry = store["credential_pool"]["openai-codex"][0]
    entry["access_token"] = _jwt({"exp": now - 7200})  # expired hours ago
    entry["refresh_token"] = "rf-old"
    return store


class _ExpiryAwareClient(_StubClient):
    """Behaves like the real usage endpoint: an expired bearer gets 401 token_expired."""

    def get(self, url, headers=None):
        token = (headers or {}).get("Authorization", "").removeprefix("Bearer ")
        if auth_codex._codex_access_token_is_expiring(token, 0):
            self._calls.append({"url": url, "headers": dict(headers or {})})
            return _StubResponse(401, {"error": {"code": "token_expired"}})
        return super().get(url, headers=headers)


def _patch_expiry_aware_httpx(monkeypatch, response):
    calls: list = []
    monkeypatch.setattr(
        auth_mod.httpx, "Client", lambda **kwargs: _ExpiryAwareClient(calls, response)
    )
    return calls


def _fake_refresh(monkeypatch, fresh_token, calls):
    def _refresh(access_token, refresh_token, **kw):
        calls.append(refresh_token)
        return {"access_token": fresh_token, "refresh_token": "rf-new", "last_refresh": "now"}

    monkeypatch.setattr(auth_codex, "refresh_codex_oauth_pure", _refresh)
    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", _refresh)  # the pool's refresh path


def test_resolver_refreshes_expired_token_before_probe(tmp_path, monkeypatch):
    """Exhausted entries are skipped by the refresh chain, so the stored access token has
    expired by the time the probe runs: /usage answers 401 -> None -> cooldown kept forever,
    even after a top-up / plan upgrade. Refresh (keeping the cooldown) and probe live."""
    now = time.time()
    hermes_home = tmp_path / "hermes"
    _write_auth_store(hermes_home, _expired_jwt_pool_store(now))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    fresh = _jwt({"exp": now + 3600})
    refresh_calls: list = []
    _fake_refresh(monkeypatch, fresh, refresh_calls)
    http_calls = _patch_expiry_aware_httpx(monkeypatch, _StubResponse(200, _usage_payload(0.0, 0.0)))

    resolved = resolve_codex_runtime_credentials()

    assert refresh_calls == ["rf-old"]
    assert http_calls[0]["headers"]["Authorization"] == f"Bearer {fresh}"
    assert resolved["api_key"] == fresh
    entry = json.loads((hermes_home / "auth.json").read_text())["credential_pool"]["openai-codex"][0]
    assert entry["refresh_token"] == "rf-new"
    assert entry["last_status"] is None


def test_pool_selection_refreshes_expired_token_before_probe(tmp_path, monkeypatch):
    """Control at the pool's hot selection path: refresh succeeds, live probe still says 100%
    -> cooldown stays, the rotated (single-use) pair is what the probe used and it is persisted
    on BOTH sides (pool row + ``providers.openai-codex`` singleton) so the next selection's
    auth-store sync cannot re-adopt the consumed pair and lift the cooldown with it."""
    now = time.time()
    hermes_home = tmp_path / "hermes"
    store = _expired_jwt_pool_store(now)
    stale = store["credential_pool"]["openai-codex"][0]
    store["providers"]["openai-codex"] = {
        "tokens": {"access_token": stale["access_token"], "refresh_token": "rf-old"}}
    _write_auth_store(hermes_home, store)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    fresh = _jwt({"exp": now + 3600})
    refresh_calls: list = []
    _fake_refresh(monkeypatch, fresh, refresh_calls)
    http_calls = _patch_expiry_aware_httpx(monkeypatch, _StubResponse(200, _usage_payload(0.0, 100.0)))
    from agent.credential_pool import load_pool

    pool = load_pool("openai-codex")

    assert pool.select() is None
    assert pool.select() is None  # second pass: auth-store sync must not resurrect rf-old

    assert refresh_calls == ["rf-old"]
    assert [c["headers"]["Authorization"] for c in http_calls] == [f"Bearer {fresh}"]
    entry = pool._entries[0]
    assert (entry.access_token, entry.refresh_token, entry.last_status) == (fresh, "rf-new", "exhausted")
    disk = json.loads((hermes_home / "auth.json").read_text())
    assert disk["credential_pool"]["openai-codex"][0]["refresh_token"] == "rf-new"
    assert disk["providers"]["openai-codex"]["tokens"]["refresh_token"] == "rf-new"


def test_pool_selection_keeps_probe_rotated_tokens_when_quota_restored(tmp_path, monkeypatch):
    """The restored twin of the control above: the cooldown clear must build on the row the
    probe rotated, not on the selection loop's pre-probe copy, or the consumed refresh token
    goes back into the pool and the same select() replays it (``refresh_token_reused``)."""
    now = time.time()
    hermes_home = tmp_path / "hermes"
    store = _expired_jwt_pool_store(now)
    store["credential_pool"]["openai-codex"][0]["source"] = "manual:device_code"  # no singleton re-sync
    _write_auth_store(hermes_home, store)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    fresh = _jwt({"exp": now + 3600})
    refresh_calls: list = []
    _fake_refresh(monkeypatch, fresh, refresh_calls)
    http_calls = _patch_expiry_aware_httpx(monkeypatch, _StubResponse(200, _usage_payload(0.0, 0.0)))
    from agent.credential_pool import load_pool

    pool = load_pool("openai-codex")
    selected = pool.select()

    assert refresh_calls == ["rf-old"]
    assert [c["headers"]["Authorization"] for c in http_calls] == [f"Bearer {fresh}"]
    assert (selected.access_token, selected.refresh_token, selected.last_status) == (fresh, "rf-new", "ok")
    assert pool.entries()[0].refresh_token == "rf-new"  # the pool's own row, not just the returned copy
    disk = json.loads((hermes_home / "auth.json").read_text())
    assert disk["credential_pool"]["openai-codex"][0]["refresh_token"] == "rf-new"


def test_pool_selection_throttles_failing_pre_probe_refresh(tmp_path, monkeypatch):
    """Regression control: a frozen entry whose refresh keeps failing (revoked grant, network
    down) must not POST to the token endpoint on every selection — at most one attempt per
    probe interval, the same budget the probe itself has (<= 1 network call per 5 min)."""
    now = time.time()
    hermes_home = tmp_path / "hermes"
    _write_auth_store(hermes_home, _expired_jwt_pool_store(now))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    attempts: list = []

    def _failing_refresh(access_token, refresh_token, **kw):
        attempts.append(refresh_token)
        raise RuntimeError("invalid_grant")

    monkeypatch.setattr(auth_codex, "refresh_codex_oauth_pure", _failing_refresh)
    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", _failing_refresh)
    http_calls = _patch_expiry_aware_httpx(monkeypatch, _StubResponse(200, _usage_payload(0.0, 0.0)))
    from agent.credential_pool import load_pool

    pool = load_pool("openai-codex")
    for _ in range(5):
        assert pool.select() is None

    assert attempts == ["rf-old"]
    assert len(http_calls) <= 1


def test_probe_counts_additional_rate_limits(monkeypatch):
    """#97315: a model-scoped allowance at 100% still 429s that model; the account-wide
    windows being open must not report the quota as restored."""
    payload = _usage_payload(0.0, 0.0)
    payload["additional_rate_limits"] = [
        {"limit_name": "codex_model_scoped",
         "rate_limit": {"primary_window": {"used_percent": 100.0}}}]
    _patch_httpx(monkeypatch, _StubResponse(200, payload))

    assert _probe_codex_quota_restored(_jwt({"exp": time.time() + 3600})) is False


@pytest.mark.parametrize("status,code", [(401, "new_provider_code"), (400, "invalid_grant"),
                                         (400, "refresh_token_reused"), (400, "session_expired")])
def test_ended_codex_signin_is_not_quota(tmp_path, monkeypatch, status, code):
    from agent.credential_pool import load_pool
    from tools.delegate_tool_config import _runtime_provider_credentials

    store = _pool_only_rate_limited_store()
    row = store["credential_pool"]["openai-codex"][0]
    auth_codex._clear_pool_entry_status(row)
    row.update(source="manual:device_code", refresh_token="test-refresh")
    _write_auth_store(tmp_path, store)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    def reject(*args, **kwargs):
        raise auth_codex._codex_refresh_failure_error(
            _StubResponse(status, {"error": {"code": code, "message": "unrelated copy"}}))

    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", reject)
    assert load_pool("openai-codex").try_refresh_matching(credential_id=row["id"]) is None
    saved = json.loads((tmp_path / "auth.json").read_text())["credential_pool"]["openai-codex"][0]
    assert saved["last_status"] == "dead"
    with pytest.raises(ValueError) as caught:
        _runtime_provider_credentials({"provider": "openai-codex", "model": "gpt-6.3-astra"}, None)
    message = str(caught.value)
    assert "ChatGPT sign-in ended" in message and "sign in again" in message
    assert "hermes auth add openai-codex --type oauth" in message
    assert "quota" not in message and "API key" not in message


@pytest.mark.parametrize("expired", [False, True])
def test_ended_session_supersedes_real_429(tmp_path, monkeypatch, expired):
    from tools.delegate_tool_config import _runtime_provider_credentials

    store = _expired_jwt_pool_store(time.time())
    row = store["credential_pool"]["openai-codex"][0]
    row["source"] = "manual:device_code"
    if not expired:
        row["access_token"] = _jwt({"exp": time.time() + 720000})
    _write_auth_store(tmp_path, store)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    response = _StubResponse(429, {})
    _patch_httpx(monkeypatch, response)
    route = {"provider": "openai-codex", "model": "gpt-6.3-astra"}
    if not expired:
        with pytest.raises(ValueError, match="quota exhausted"):
            _runtime_provider_credentials(route, None)
        auth_mod._codex_quota_probe_cache.clear()
    response.status_code = 401

    def reject(*args, **kwargs):
        raise auth_codex._codex_refresh_failure_error(_StubResponse(401, {}))

    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", reject)
    monkeypatch.setattr(auth_codex, "refresh_codex_oauth_pure", reject)
    for _ in range(2):
        with pytest.raises(ValueError, match="ChatGPT sign-in ended"):
            _runtime_provider_credentials(route, None)
        saved = auth_mod.read_credential_pool("openai-codex")[0]
        assert saved["last_status"] == "dead" and not saved.get("last_error_reset_at")


@pytest.mark.parametrize("first", ["pool", "probe", "resolver"])
def test_stale_codex_pool_does_not_replay_rotation(tmp_path, monkeypatch, first):
    from agent.credential_pool import load_pool

    store = _expired_jwt_pool_store(time.time())
    row = store["credential_pool"]["openai-codex"][0]
    row["source"] = "manual:device_code"
    _write_auth_store(tmp_path, store)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    calls = []
    _fake_refresh(monkeypatch, _jwt({"exp": time.time() + 3600}), calls)
    _patch_httpx(monkeypatch, _StubResponse(429, {}))
    winner, waiter = load_pool("openai-codex"), load_pool("openai-codex")
    if first == "pool":
        assert winner.try_refresh_matching(credential_id=row["id"])
        waiter.select()
    elif first == "probe":
        assert winner.select() is None
        assert waiter.select() is None
    else:
        with pytest.raises(AuthError, match="quota exhausted"):
            resolve_codex_runtime_credentials()
        waiter.try_refresh_matching(api_key_hint=row["access_token"])
    assert len(calls) == 1


def test_delegation_recovers_after_relogin_without_restart(tmp_path, monkeypatch):
    from agent.credential_pool import PooledCredential, load_pool
    from hermes_cli import inventory
    from tools import delegate_tool_routes as routes

    store = _pool_only_rate_limited_store()
    row = store["credential_pool"]["openai-codex"][0]
    row.update(source="manual:device_code", last_status="dead", last_error_reason="invalid_grant")
    _write_auth_store(tmp_path, store)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(inventory, "build_models_payload", lambda *a, **kw: {"providers": []})
    ctx = inventory.ConfigContext("other", "test", "", {}, [])
    backend = SimpleNamespace(name="model_map", task_parameters=lambda cfg: {"option": {"enum": ["astra"]}},
                              route_task=lambda task, cfg: {"label": "astra", "provider": "openai-codex",
                                                           "model": "gpt-6.3-astra"})
    monkeypatch.setattr(routes, "_active_provider", lambda cfg: backend)
    parent = SimpleNamespace(session_id="synthetic", provider="claude-account1", model="claude-sonnet-5-5",
                             platform="gateway", _delegate_depth=0)

    def delegate():
        results, error = routes.resolve_task_routes([{"option": "astra"}], {}, parent)
        assert not error
        return results[0]

    from tools.delegate_tool import delegate_task
    failure = json.loads(delegate_task(tasks=[{"goal": "Review changes", "option": "astra"}], parent_agent=parent))
    assert failure["error"] == ("Cannot resolve delegation provider 'openai-codex': Your ChatGPT sign-in ended. "
                                "To sign in again, run `hermes auth add openai-codex --type oauth --no-browser`.")
    options = inventory.build_model_options_payload(ctx, refresh=True)
    assert options["providers"] == [{"slug": "openai-codex", "name": "ChatGPT", "models": [],
                                     "authenticated": False, "auth_state": "signin_required"}]
    # Same pool add as `auth add`; no removal of the rejected row or cache reset.
    fresh = _jwt({"exp": time.time() + 720000})
    load_pool("openai-codex").add_entry(PooledCredential.from_dict("openai-codex", {
        "id": "new", "source": "manual:device_code", "auth_type": "oauth", "access_token": fresh,
        "refresh_token": "test-new", "label": "fresh", "priority": 1}))
    assert delegate().creds["api_key"] == fresh
    assert not inventory.build_model_options_payload(ctx, refresh=True)["providers"]


def test_refresh_429_keeps_quota_and_reopens_after_reset(tmp_path, monkeypatch):
    from agent.credential_pool import load_pool
    from tools.delegate_tool_config import _runtime_provider_credentials

    store = _pool_only_rate_limited_store()
    row = store["credential_pool"]["openai-codex"][0]
    auth_codex._clear_pool_entry_status(row)
    row.update(source="manual:device_code", refresh_token="test-refresh", access_token=_jwt({"exp": time.time() + 86400}))
    _write_auth_store(tmp_path, store)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)
    def limited(*args, **kwargs):
        raise auth_codex._codex_quota_exhausted_error(120)

    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", limited)
    _patch_httpx(monkeypatch, _StubResponse(429, {}))
    load_pool("openai-codex").try_refresh_matching(credential_id=row["id"])
    assert auth_mod.read_credential_pool("openai-codex")[0]["last_error_code"] == 429
    route = {"provider": "openai-codex", "model": "gpt-6.3-astra"}
    with pytest.raises(ValueError, match="quota exhausted"):
        _runtime_provider_credentials(route, None)
    now += 121
    assert _runtime_provider_credentials(route, None)["api_key"] == row["access_token"]


def test_singleton_refresh_rejection_survives_next_read(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "absent"))
    tokens = {"access_token": _jwt({"exp": time.time() + 86400}), "refresh_token": "test"}
    auth_mod._save_codex_tokens(tokens)

    def reject(*args, **kwargs):
        raise auth_codex._codex_refresh_failure_error(_StubResponse(400, {"error": "invalid_grant"}))

    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", reject)
    for force in (True, False):
        with pytest.raises(AuthError, match="ChatGPT sign-in ended"):
            resolve_codex_runtime_credentials(force_refresh=force)
        assert auth_codex.codex_signin_required()
    auth_mod._save_codex_tokens({**tokens, "refresh_token": "new"})
    assert not auth_codex.codex_signin_required()


def test_auth_status_does_not_read_prose():
    assert not _is_codex_rate_limit_shaped(401, "session_expired", "quota reached")
    assert not _is_codex_rate_limit_shaped(None, None, "quota reached")
    assert _is_codex_rate_limit_shaped(429, None, "session has ended")
    error = auth_codex._codex_refresh_failure_error(
        _StubResponse(503, {"error": {"message": "Your session has ended"}}))
    assert not auth_mod._is_terminal_codex_oauth_refresh_error(error)


@pytest.mark.parametrize("reason", ["session_expired", "refresh_token_invalidated"])
@pytest.mark.parametrize("singleton", [True, False])
def test_codex_terminal_api_401_is_not_a_quota_hold(tmp_path, monkeypatch, reason, singleton):
    from agent.credential_pool import load_pool
    store = _pool_only_rate_limited_store()
    row = store["credential_pool"]["openai-codex"][0]
    auth_codex._clear_pool_entry_status(row)
    row.update(source="device_code" if singleton else "manual:device_code", refresh_token="test-refresh")
    if singleton:
        store["providers"]["openai-codex"] = {"tokens": {
            "access_token": row["access_token"], "refresh_token": row["refresh_token"]}}
    _write_auth_store(tmp_path, store)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    load_pool("openai-codex").mark_exhausted_and_rotate(
        status_code=401, credential_id=row["id"], error_context={"reason": reason, "message": "quota"})
    assert auth_codex.codex_signin_required()
    with pytest.raises(AuthError, match="ChatGPT sign-in ended"):
        resolve_codex_runtime_credentials()


def test_401_after_429_without_refresh_grant_requires_signin(tmp_path, monkeypatch):
    store = _pool_only_rate_limited_store()
    row = store["credential_pool"]["openai-codex"][0]
    row.update(source="manual:device_code", access_token=_jwt({"exp": time.time() + 86400}))
    _write_auth_store(tmp_path, store)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _patch_httpx(monkeypatch, _StubResponse(401, {}))
    with pytest.raises(AuthError, match="ChatGPT sign-in ended"):
        resolve_codex_runtime_credentials()
    assert auth_codex.codex_signin_required()

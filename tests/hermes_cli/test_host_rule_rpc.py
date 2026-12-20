from fastapi.testclient import TestClient


RULE_PATH = "/api/model/host-rules"
MODEL = "owner/release-2026-12-14"


def _connect(monkeypatch, tmp_path):
    from hermes_cli import web_server
    from hermes_cli import runtime_provider

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(web_server, "_SESSION_TOKEN", "host-rule-fixture-token")
    monkeypatch.setattr(runtime_provider, "resolve_runtime_provider", lambda **kw: {
        "provider": kw["requested"], "api_mode": "chat_completions",
        "base_url": {"openrouter": "https://openrouter.ai/api/v1", "deepinfra": "https://api.deepinfra.com/v1/openai"}[kw["requested"]],
        "api_key": "must-not-leave-agent",
    })
    return TestClient(web_server.app), {"Authorization": "Bearer host-rule-fixture-token"}


def test_host_rules_dashboard_requires_auth_and_writes_with_expected_revision(monkeypatch, tmp_path):
    client, headers = _connect(monkeypatch, tmp_path)
    assert client.get(RULE_PATH).status_code == 401
    assert client.get(RULE_PATH, headers=headers).json() == {
        "version": 1, "revision": 0, "rules": {}, "capabilities": [],
    }
    rule = {
        "targets": [{"connection_id": "deepinfra", "model": MODEL, "selector": None}],
        "formats": [], "try_next": False,
    }
    payload = {"release_id": "release-1", "expected_revision": 0, "rule": rule}
    assert client.put(RULE_PATH, json=payload).status_code == 401
    saved = client.put(RULE_PATH, headers=headers, json=payload)
    assert saved.status_code == 200, saved.text
    assert saved.json() == {"version": 1, "revision": 1, "rules": {"release-1": rule}}
    assert client.get(RULE_PATH, headers=headers).json()["rules"] == {"release-1": rule}
    conflict = client.put(RULE_PATH, headers=headers, json={**payload, "rule": None})
    assert conflict.status_code == 409
    assert conflict.json() == {"error": "revision_conflict", "message": "Expected revision 0; found 1", "revision": 1}
    deleted = client.put(RULE_PATH, headers=headers, json={**payload, "rule": None, "expected_revision": 1})
    assert deleted.json() == {"version": 1, "revision": 2, "rules": {}}


def test_host_rule_write_lock_timeout_returns_typed_unavailable(monkeypatch, tmp_path):
    client, headers = _connect(monkeypatch, tmp_path)
    monkeypatch.setattr("pm.filesystem.lock_fd", lambda *args, **kwargs: False)
    response = client.put(RULE_PATH, headers=headers, json={
        "release_id": "release-1", "expected_revision": 0, "rule": None,
    })
    assert response.status_code == 503
    assert response.json() == {"error": "host_rules_unavailable", "message": "Model host rules are unavailable"}
    assert client.get(RULE_PATH, headers=headers).json()["revision"] == 0


def test_host_rules_dashboard_lists_only_sanitized_public_catalog_and_refuses_no_host(monkeypatch, tmp_path):
    from contextlib import contextmanager
    import httpx

    client, headers = _connect(monkeypatch, tmp_path)
    calls = []

    @contextmanager
    def catalog(_client, method, url, **kwargs):
        calls.append((method, str(url), kwargs))
        yield httpx.Response(200, request=httpx.Request(method, url), json={"data": {
            "id": MODEL,
            "endpoints": [
                {"tag": "deepinfra/fp8", "quantization": "fp8", "endpoint_id": "internal-deployment",
                 "api_key": "private-upstream-key", "pricing": {"prompt": "0.0000004", "completion": "0.000001"}},
                {"tag": "fireworks", "quantization": "unknown", "pricing": {"prompt": "NaN"}},
                {"tag": "private-host", "is_private": True, "quantization": "bf16"},
                {"tag": "https://internal.invalid", "quantization": "bf16"},
            ],
        }})

    monkeypatch.setattr(httpx.Client, "stream", catalog)
    read = client.get(RULE_PATH, headers=headers, params={"connection_id": "openrouter", "model": MODEL, "refresh": True})
    assert read.status_code == 200, read.text
    assert calls == [("GET", f"https://openrouter.ai/api/v1/models/{MODEL}/endpoints", {})]
    assert not any(secret in read.text for secret in ("internal-deployment", "private-upstream-key", "must-not-leave-agent",
                                                      "private-host", "internal.invalid"))
    cap, = read.json()["capabilities"]
    assert cap["selector_scope"] == "provider_slug_scope"
    assert cap["catalog_status"] == "fresh"
    assert cap["weight_formats"] and cap["ordered_group"]
    assert cap["catalog_source"] == "openrouter_public"
    assert type(cap["observed_at"]) is int
    assert cap["hosts"] == [
        {"selector": "deepinfra/fp8", "reported_format": "fp8", "input_per_token": "0.0000004", "output_per_token": "0.000001"},
        {"selector": "fireworks", "reported_format": None, "input_per_token": None, "output_per_token": None},
    ]
    bad_rule = {
        "targets": [{"connection_id": "openrouter", "model": MODEL, "selector": "fireworks"}],
        "formats": ["bf16"], "try_next": False,
    }
    bad = client.put(RULE_PATH, headers=headers, json={"release_id": "release-1", "expected_revision": 0, "rule": bad_rule})
    assert bad.status_code == 422, bad.text
    assert bad.json()["error"] == "no_eligible_host"
    assert client.get(RULE_PATH, headers=headers).json()["revision"] == 0

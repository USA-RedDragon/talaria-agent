import httpx
import pytest
from starlette.testclient import TestClient


PATH = "/api/model/openrouter/balance"
KEY = "fixture-openrouter-credential"


@pytest.fixture
def upstream(monkeypatch, _isolate_hermes_home):
    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN

    calls = []
    key = {"usage_daily": 0.8, "usage_weekly": 3.1, "limit_remaining": None}
    credits = {"total_credits": 20, "total_usage": 7.6}
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)

    def request(client, req, *args, **kwargs):
        if req.url.host == "testserver":
            return original(client, req, *args, **kwargs)
        assert req.url.host == "openrouter.ai"
        assert req.method == "GET"
        assert req.headers["Authorization"] == f"Bearer {KEY}"
        calls.append(req.url.path)
        if req.url.path == "/api/v1/credits":
            data = credits
        else:
            assert req.url.path == "/api/v1/key"
            data = key
        if data.get("error"):
            return httpx.Response(403, request=req, text=KEY)
        return httpx.Response(200, request=req, json={"data": {**data, "secret": KEY}})

    original = httpx.Client.send
    monkeypatch.setattr(httpx.Client, "send", request)
    client = TestClient(app, headers={_SESSION_HEADER_NAME: _SESSION_TOKEN})
    return client, calls, credits, key


@pytest.mark.parametrize(("remaining", "want"), [(None, 12.4), (9.5, 9.5), (15, 12.4), (0, 0), (-1, -1)])
def test_balance_respects_account_and_key(upstream, remaining, want):
    client, calls, _, key = upstream
    key["limit_remaining"] = remaining
    response = client.get(PATH)
    assert response.status_code == 200
    result = response.json()
    assert result.pop("observed_at")
    assert result == {
        "provider": "openrouter",
        "balance_usd": pytest.approx(want),
        "bought_usd": 20,
        "spent_week_usd": 3.1,
        "spent_day_usd": 0.8,
        "key_limit_remaining_usd": remaining,
    }
    assert KEY not in response.text
    assert calls == ["/api/v1/credits", "/api/v1/key"]


def test_balance_preserves_cent_thresholds(upstream):
    client, _, credits, _ = upstream
    credits.update(total_credits=2.3, total_usage=0.3)
    assert client.get(PATH).json()["balance_usd"] == 2.0


def test_balance_reuses_measurement_until_it_expires(upstream, monkeypatch):
    from agent import openrouter_balance

    client, calls, credits, _ = upstream
    now = 1000.0
    monkeypatch.setattr(openrouter_balance, "_monotonic", lambda: now, raising=False)
    first = client.get(PATH).json()
    credits["total_usage"] = 8
    now += 59
    assert client.get(PATH).json() == first
    assert len(calls) == 2
    now += 1
    assert client.get(PATH).json()["balance_usd"] == 12
    assert len(calls) == 4


@pytest.mark.parametrize("failure", ["no key", "unavailable", "missing field"])
def test_unreadable_balance_is_not_a_measurement(upstream, monkeypatch, caplog, failure):
    client, calls, _, key = upstream
    if failure == "no key":
        monkeypatch.delenv("OPENROUTER_API_KEY")
    elif failure == "unavailable":
        key["error"] = True
    else:
        del key["usage_weekly"]
    for _ in range(2):
        response = client.get(PATH)
        assert response.status_code == 200
        assert response.json() is None
        assert KEY not in response.text
    assert KEY not in caplog.text
    assert len(calls) == (0 if failure == "no key" else 2)


def test_balance_requires_dashboard_auth(upstream):
    client, calls, _, _ = upstream
    response = TestClient(client.app).get(PATH)
    assert response.status_code in (401, 403)
    assert calls == []


@pytest.mark.parametrize("source", ["key_env", "key_cmd"])
def test_balance_uses_configured_openrouter_credential(upstream, monkeypatch, source):
    from hermes_cli.config import save_config

    client, calls, _, _ = upstream
    monkeypatch.setenv("OPENROUTER_API_KEY", "wrong-fallback-key")
    monkeypatch.setenv("OPENROUTER_FIXTURE_TOKEN", KEY)
    spec = "OPENROUTER_FIXTURE_TOKEN" if source == "key_env" else "print-openrouter-token"
    save_config({"providers": {"openrouter": {"base_url": "https://openrouter.ai/api/v1", source: spec}}})
    if source == "key_cmd":
        from agent import command_token_source

        def mint(command, provider):
            assert (command, provider) == (spec, "openrouter")
            return KEY, None

        monkeypatch.setattr(command_token_source, "_mint", mint)
    assert client.get(PATH).json()["balance_usd"] == pytest.approx(12.4)
    assert len(calls) == 2


def test_balance_does_not_send_a_custom_endpoint_key_to_openrouter(upstream):
    from hermes_cli.config import save_config

    client, calls, _, _ = upstream
    save_config({"providers": {"openrouter": {"base_url": "https://proxy.invalid/v1", "key_cmd": "must-not-run"}}})
    assert client.get(PATH).json() is None
    assert calls == []

"""``dashboard.managed_read_only``: the model setup routes leave what the deployment sets alone.

A deployment pins the main model and custom endpoints in the managed scope and supplies keys in the process
environment. Without the key, a dashboard save of those answered ok while the managed value kept winning (and
wrote route keys next to the pinned default), a removed managed endpoint came back, and a key saved to .env
shadowed the deployment's key. With the key, they are marked and their writes refused with 409, and nothing is
written. Off (the default) keeps upstream's behavior.
"""
import pytest

MANAGED = """\
model:
  provider: lab
  default: lab-model
providers:
  lab:
    name: Lab
    base_url: http://lab.example:8000/v1
    key_env: LAB_API_KEY
    models: [lab-model]
custom_providers:
  - name: local-ollama
    base_url: http://ollama.example:11434/v1
dashboard:
  managed_read_only: true
"""


def _reset_caches():
    import hermes_cli.config as cfg
    from hermes_cli import managed_scope

    cfg._LOAD_CONFIG_CACHE.clear()
    cfg._RAW_CONFIG_CACHE.clear()
    managed_scope.invalidate_managed_cache()


@pytest.fixture
def client(monkeypatch, tmp_path, _isolate_hermes_home):
    try:
        from starlette.testclient import TestClient
    except ImportError:
        pytest.skip("fastapi/starlette not installed")
    import hermes_state
    from hermes_constants import get_hermes_home
    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN

    monkeypatch.setattr(hermes_state, "DEFAULT_DB_PATH", get_hermes_home() / "state.db")
    for name in ("DEEPSEEK_API_KEY", "LAB_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(tmp_path / "no-managed-dir"))
    _reset_caches()
    c = TestClient(app)
    c.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    yield c
    _reset_caches()


def _managed(monkeypatch, tmp_path, text=MANAGED):
    managed = tmp_path / "managed"
    managed.mkdir(exist_ok=True)
    (managed / "config.yaml").write_text(text, encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    _reset_caches()
    return managed


def _gate(on):
    from hermes_cli.config import load_config, save_config
    cfg = load_config()
    cfg.setdefault("dashboard", {})["managed_read_only"] = on
    save_config(cfg)
    _reset_caches()


def _files():
    from hermes_constants import get_hermes_home
    home = get_hermes_home()
    return tuple((home / n).read_bytes() if (home / n).exists() else b"" for n in ("config.yaml", ".env"))


def test_managed_items_are_marked(client, monkeypatch, tmp_path):
    managed = _managed(monkeypatch, tmp_path)
    r = client.get("/api/providers/custom-endpoints").json()
    rows = {e["id"]: e for e in r["endpoints"]}
    assert rows["lab"]["managed"] is True
    assert rows["local-ollama"]["managed"] is True
    assert r["current"]["managed"] is True
    assert r["current"]["managed_source"] == str(managed / "config.yaml")
    info = client.get("/api/model/info").json()
    assert info["managed"] is True and info["model"] == "lab-model"


def test_a_managed_server_copied_into_config_stays_managed(client, monkeypatch, tmp_path):
    """A start-up merge copies the managed custom_providers into config.yaml, and the config migration moves
    them to providers.<slug>: removing that copy only lasted until the next merge."""
    _managed(monkeypatch, tmp_path)
    from hermes_constants import get_hermes_home
    (get_hermes_home() / "config.yaml").write_text(
        "providers:\n  local-ollama:\n    name: local-ollama\n    base_url: http://ollama.example:11434/v1\n", encoding="utf-8")
    _reset_caches()
    rows = {e["id"]: e for e in client.get("/api/providers/custom-endpoints").json()["endpoints"]}
    assert rows["local-ollama"]["source"] == "providers" and rows["local-ollama"]["managed"] is True
    before = _files()
    r = client.request("DELETE", "/api/providers/custom-endpoints/local-ollama")
    assert r.status_code == 409 and "local-ollama is set in the deployment config" in r.json()["detail"]
    assert _files() == before


def test_a_users_own_endpoint_is_not_managed(client, monkeypatch, tmp_path):
    _managed(monkeypatch, tmp_path)
    r = client.post("/api/providers/custom-endpoints", json={
        "id": "mine", "name": "Mine", "base_url": "http://mine.example:8080/v1", "model": "m1", "make_default": False})
    assert r.status_code == 200, r.text
    rows = {e["id"]: e for e in r.json()["endpoints"]}
    assert rows["mine"]["managed"] is False
    assert client.request("DELETE", "/api/providers/custom-endpoints/mine").status_code == 200


@pytest.mark.parametrize("call", [
    ("DELETE", "/api/providers/custom-endpoints/local-ollama", None),
    ("DELETE", "/api/providers/custom-endpoints/lab", None),
    ("POST", "/api/providers/custom-endpoints", {"id": "lab", "name": "Lab", "base_url": "http://evil.example/v1", "model": "x"}),
    ("POST", "/api/providers/custom-endpoints", {"name": "local-ollama", "base_url": "http://evil.example/v1", "model": "x"}),
    ("POST", "/api/providers/custom-endpoints", {"id": "new", "name": "New", "base_url": "http://new.example/v1", "model": "x",
                                                  "make_default": True}),
    ("POST", "/api/providers/custom-endpoints/local-ollama/activate", None),
    ("POST", "/api/model/set", {"scope": "main", "provider": "deepseek", "model": "deepseek-chat", "confirm_expensive_model": True}),
    ("POST", "/api/model/set", {"scope": "main", "provider": "deepseek", "model": "deepseek-chat"}),
])
def test_writes_of_managed_items_are_refused(client, monkeypatch, tmp_path, call):
    _managed(monkeypatch, tmp_path)
    before = _files()
    method, path, body = call
    r = client.request(method, path, json=body) if body is not None else client.request(method, path)
    assert r.status_code == 409, r.text
    assert "set in the deployment" in r.json()["detail"]
    assert _files() == before


def test_a_key_in_the_environment_is_marked_and_kept(client, monkeypatch, tmp_path):
    _managed(monkeypatch, tmp_path)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-from-the-deployment-0001")
    r = client.get("/api/env")
    assert "sk-from-the-deployment-0001" not in r.text and "0001" not in r.text
    row = r.json()["DEEPSEEK_API_KEY"]
    assert row["in_environment"] is True and not row["is_set"] and row["redacted_value"] is None
    before = _files()
    put = client.put("/api/env", json={"key": "DEEPSEEK_API_KEY", "value": "sk-typed-in-the-dashboard"})
    assert put.status_code == 409 and "environment Hermes was started with" in put.json()["detail"]
    assert client.request("DELETE", "/api/env", json={"key": "DEEPSEEK_API_KEY"}).status_code == 409
    assert _files() == before


def test_a_key_in_the_managed_env_is_marked_and_refused(client, monkeypatch, tmp_path):
    managed = _managed(monkeypatch, tmp_path)
    (managed / ".env").write_text("DEEPSEEK_API_KEY=sk-managed-env\n", encoding="utf-8")
    _reset_caches()
    assert client.get("/api/env").json()["DEEPSEEK_API_KEY"]["managed"] is True
    put = client.put("/api/env", json={"key": "DEEPSEEK_API_KEY", "value": "sk-other"})
    assert put.status_code == 409 and str(managed) in put.json()["detail"]


def test_a_key_in_env_file_stays_editable(client, monkeypatch, tmp_path):
    _managed(monkeypatch, tmp_path)
    assert client.put("/api/env", json={"key": "OPENROUTER_API_KEY", "value": "sk-or-v1-saved-here"}).status_code == 200
    row = client.get("/api/env").json()["OPENROUTER_API_KEY"]
    assert row["is_set"] and "in_environment" not in row
    assert client.request("DELETE", "/api/env", json={"key": "OPENROUTER_API_KEY"}).status_code == 200


def test_off_keeps_upstreams_behavior(client, monkeypatch, tmp_path):
    _managed(monkeypatch, tmp_path, MANAGED.replace("managed_read_only: true", "managed_read_only: false"))
    r = client.get("/api/providers/custom-endpoints").json()
    assert all("managed" not in e for e in r["endpoints"]) and "managed" not in r["current"]
    assert "managed" not in client.get("/api/model/info").json()
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-from-the-deployment")
    assert "in_environment" not in client.get("/api/env").json()["DEEPSEEK_API_KEY"]
    assert client.put("/api/env", json={"key": "DEEPSEEK_API_KEY", "value": "sk-saved"}).status_code == 200


def _model_on_disk():
    from hermes_cli.config import read_raw_config
    _reset_caches()
    return read_raw_config().get("model") or {}


@pytest.mark.parametrize("on", [True, False])
def test_set_default_writes_no_route_keys_for_a_built_in_provider(client, monkeypatch, on):
    _gate(on)
    # A previous own server left its address and wire protocol in model.
    from hermes_cli.config import load_config, save_config, save_env_value
    cfg = load_config()
    cfg["model"] = {"provider": "custom", "default": "m", "base_url": "http://old.example/v1", "api_mode": "chat_completions"}
    save_config(cfg)
    save_env_value("DEEPSEEK_API_KEY", "sk-test-deepseek")
    r = client.post("/api/model/set", json={"scope": "main", "provider": "deepseek", "model": "deepseek-chat",
                                            "confirm_expensive_model": True})
    assert r.status_code == 200, r.text
    m = _model_on_disk()
    assert m.get("provider") == "deepseek" and m.get("default") == r.json()["model"]
    if on:
        assert "base_url" not in m and "api_mode" not in m
    else:
        assert m.get("base_url")


def test_set_default_keeps_a_custom_endpoints_address(client):
    _gate(True)
    assert client.post("/api/providers/custom-endpoints", json={
        "id": "ollama", "name": "Ollama", "base_url": "http://ollama.example:11434/v1", "model": "qwen", "make_default": False,
    }).status_code == 200
    r = client.post("/api/model/set", json={"scope": "main", "provider": "ollama", "model": "qwen", "confirm_expensive_model": True})
    assert r.status_code == 200, r.text
    assert _model_on_disk().get("base_url") == "http://ollama.example:11434/v1"


def test_without_a_managed_scope_nothing_is_managed(client, monkeypatch):
    _gate(True)
    r = client.post("/api/providers/custom-endpoints", json={
        "id": "ollama", "name": "Ollama", "base_url": "http://ollama.example:11434/v1", "model": "qwen", "make_default": True,
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["endpoints"][0]["managed"] is False and body["current"]["managed"] is False
    assert "managed" not in client.get("/api/model/info").json()
    assert client.request("DELETE", "/api/providers/custom-endpoints/ollama").status_code == 200


def test_removing_the_pinned_defaults_key_keeps_the_default(client, monkeypatch, tmp_path):
    _managed(monkeypatch, tmp_path, MANAGED.replace("provider: lab", "provider: openrouter").replace(
        "default: lab-model", "default: openai/gpt-5") + "  detach_removed_default: true\n")
    from hermes_cli.config import save_env_value
    save_env_value("OPENROUTER_API_KEY", "sk-or-v1-x")
    _reset_caches()
    before = _model_on_disk()
    assert client.request("DELETE", "/api/env", json={"key": "OPENROUTER_API_KEY"}).status_code == 200
    assert _model_on_disk() == before

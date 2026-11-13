"""openai-native only declares a server-side tool; client-side search must never autodetect it."""

import json

import pytest

from agent import web_search_registry as registry
from agent.transports import codex as codex_mod
from plugins.web.openai_native import provider as native_mod
from plugins.web.openai_native.provider import OpenAINativeWebSearchProvider
from tools import web_tools, web_tools_rescue


@pytest.fixture(autouse=True)
def _codex_credentials_no_search_keys(monkeypatch):
    for var in (
        "EXA_API_KEY", "PARALLEL_API_KEY", "KEENABLE_API_KEY", "TAVILY_API_KEY", "PERPLEXITY_API_KEY",
        "FIRECRAWL_API_KEY", "FIRECRAWL_API_URL", "BRAVE_SEARCH_API_KEY", "SEARXNG_URL",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("agent.web_search_provider.get_provider_env", lambda name: "", raising=True)
    monkeypatch.setattr(web_tools, "_env_value", lambda name: "", raising=True)
    monkeypatch.setattr(web_tools, "_load_web_config", dict, raising=True)
    monkeypatch.setattr(web_tools, "_is_tool_gateway_ready", lambda: False, raising=True)
    monkeypatch.setattr(web_tools, "_ddgs_package_importable", lambda: False, raising=True)
    monkeypatch.setattr(native_mod, "has_codex_credentials", lambda: True)


@pytest.fixture()
def native_registry():
    with registry._lock:
        saved = dict(registry._providers)
        registry._providers.clear()
    registry.register_provider(OpenAINativeWebSearchProvider())
    yield registry
    with registry._lock:
        registry._providers.clear()
        registry._providers.update(saved)


def test_provider_declares_server_side_only():
    provider = OpenAINativeWebSearchProvider()
    assert provider.is_available() is True
    assert provider.runs_client_side() is False


def test_autodetect_skips_openai_native(native_registry, monkeypatch):
    monkeypatch.setattr(web_tools, "_ensure_web_plugins_loaded", lambda: None)
    assert web_tools._autodetect_backend() is None


def test_get_backend_never_returns_openai_native(native_registry, monkeypatch):
    monkeypatch.setattr(web_tools, "_ensure_web_plugins_loaded", lambda: None)
    monkeypatch.setattr(web_tools, "_keyless_backend", lambda: None)
    assert web_tools._get_search_backend() != "openai-native"


def test_registry_walk_skips_openai_native(native_registry):
    assert registry.get_active_search_provider() is None


def test_explicit_pin_still_resolves(native_registry, monkeypatch):
    monkeypatch.setattr(registry, "_configured_backend", lambda cap: "openai-native")
    provider = registry.get_active_search_provider()
    assert provider is not None and provider.name == "openai-native"


def test_pin_drives_codex_swap(native_registry, monkeypatch):
    monkeypatch.setattr(registry, "_configured_backend", lambda cap: "openai-native")
    assert codex_mod._openai_prefers_native_web_search() is True


def test_pin_on_other_transport_is_one_clear_error_not_a_rescue(native_registry, monkeypatch):
    """The client tool reaches the provider only off the Codex transport; the error stands."""
    monkeypatch.setattr(web_tools, "_ensure_web_plugins_loaded", lambda: None)
    monkeypatch.setattr(web_tools, "_get_search_backend", lambda: "openai-native")
    monkeypatch.setattr(web_tools_rescue, "_keyless_rescue_enabled", lambda: True)

    def _no_rescue(*args, **kwargs):
        raise AssertionError("keyless rescue must not run for a server-side-only provider")

    monkeypatch.setattr(web_tools_rescue, "_rescue_search", _no_rescue)
    monkeypatch.setattr(web_tools, "_rescue_search", _no_rescue)
    result = json.loads(web_tools.web_search_tool("hello"))
    assert result["success"] is False
    assert "Codex Responses transport" in result["error"]
    assert "\n" not in result["error"]

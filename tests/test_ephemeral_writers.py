import json
import threading
from types import SimpleNamespace

import pytest


@pytest.fixture
def storage(tmp_path, monkeypatch):
    home, scratch = tmp_path / "home", tmp_path / "scratch"
    home.mkdir()
    scratch.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_SCRATCH_ROOT", str(scratch))
    yield scratch
    assert not [p for p in home.iterdir() if p.name not in {"skills", "sessions", "logs", "memories", "hooks",
                                                            "audio_cache", "image_cache", "pairing", "cron",
                                                            "SOUL.md", "config.yaml", "config.yaml.lock"}]


def test_models_dev_snapshot_and_etag(storage):
    from agent import models_dev

    assert not models_dev._load_disk_cache()
    payload = {"example": {"models": {"model": {}}}}
    models_dev._save_disk_cache(payload, "etag-example")
    assert json.loads((storage / "models_dev_cache.json").read_text()) == payload
    assert (storage / "models_dev_cache.etag").read_text() == "etag-example"


def test_context_length_cache(storage):
    from agent import model_metadata

    model_metadata._maybe_cache_local_context_length("example", "http://localhost:1234", 65536)
    assert (storage / "context_length_cache.yaml").is_file()


def test_model_metadata_cache(storage):
    from agent import model_metadata

    payload = {"example": {"context_length": 65536}}
    model_metadata._save_model_metadata_disk_cache(payload)
    assert json.loads((storage / "cache" / "openrouter_model_metadata.json").read_text()) == payload


def test_provider_models_cache_and_lock(storage):
    from hermes_cli import models

    models._store_cache_entry("example", {"models": ["abc"]})
    assert json.loads((storage / "provider_models_cache.json").read_text()) == {"example": {"models": ["abc"]}}
    assert (storage / "provider_models_cache.json.lock").is_file()


def test_prompt_cache_routes(storage):
    from agent import prompt_cache_routes

    assert not prompt_cache_routes._load(prompt_cache_routes._path(), 1)
    prompt_cache_routes._save(prompt_cache_routes._path(), {"example": {"at": 1}})
    assert json.loads((storage / "cache" / "prompt_cache_routes.json").read_text()) == {"example": {"at": 1}}


def test_skill_prompt_snapshot(storage, tmp_path, monkeypatch):
    from agent import prompt_builder

    skills = tmp_path / "skills"
    skill_dir = skills / "example"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("---\nname: example\ndescription: Example skill.\n---\n")
    monkeypatch.setattr(prompt_builder, "get_skills_dir", lambda: skills)
    monkeypatch.setattr(prompt_builder, "get_skill_search_roots", lambda _: [])
    prompt_builder.clear_skills_system_prompt_cache()
    assert "example" in prompt_builder.build_skills_system_prompt()
    assert (storage / ".skills_prompt_snapshot.json").is_file()


def test_backend_probe_cache(storage):
    from agent import prompt_builder

    path = prompt_builder._backend_probe_store_path()
    prompt_builder._store_backend_probe(path, "local", "/", "example")
    assert (storage / "cache" / path.name).is_file()
    assert prompt_builder._stored_backend_probe(path, "local", "/") == "example"


def test_disk_footprint_sample(storage):
    from tools import disk_footprint

    assert disk_footprint._load_state("unit") == {}
    disk_footprint._save_state("unit", {"sample": 42})
    assert json.loads((storage / "disk_footprint" / "unit.json").read_text()) == {"sample": 42}


def test_codex_notice_marker(storage):
    from agent import agent_init_compression_notice as notice

    marker = {"model": "example", "from": 0.3, "to": 0.5}
    assert not notice._codex_gpt55_autoraise_notice_seen(marker)
    notice._record_codex_gpt55_autoraise_notice(marker)
    assert (storage / ".codex_gpt55_autoraise_notice").is_file()
    assert notice._codex_gpt55_autoraise_notice_seen(marker)


def test_plugin_update_cadence_cache(storage):
    from hermes_cli import plugins_cadence

    plugins_cadence.record_check_results([], {})
    assert any((storage / "plugin-update-checks").iterdir())


def test_listing_verdict_snapshot(storage):
    from gateway import session_listing

    memo = SimpleNamespace(_lock=threading.Lock(), _held={("profile", "example"): True})
    assert session_listing.export_listing_memo([SimpleNamespace(_stored_listing_verdicts=memo)]) == 1
    assert (storage / "cache" / "listing-verdicts.json").is_file()


def test_standby_warm_snapshot(storage, tmp_path):
    from gateway import standby_warm

    home = tmp_path / "home"
    assert standby_warm.recorded_warm_modules(home) == []
    assert standby_warm.record_warm_modules(home) > 0
    assert "json" in standby_warm.recorded_warm_modules(home)
    assert (storage / "cache" / "gateway_warm_modules.json").is_file()


def test_judge_qualification_cache(storage):
    from tools import approval_judge_qualify as qualify

    ident = qualify.JudgeIdentity("http://localhost:1234", "example", "test-digest")
    assert qualify.lookup(ident) is None
    qualify.record(ident, {"tested_at": 1, "passed": True})
    assert (storage / "approval_judge_qualification.json").is_file()
    assert qualify.lookup(ident)["tested_at"] == 1


def test_provider_plugin_snapshot_root(storage):
    from providers import plugin_reload

    root = plugin_reload._new_root()
    assert root.parent == storage / "runtime" / "provider-plugins"
    assert root.is_dir()


def test_mcp_discovery_lock(storage, monkeypatch):
    from tools import mcp_tool, mcp_tool_loop

    monkeypatch.setattr(mcp_tool, "_MCP_DISCOVERY_LOCK_PATH", None)
    cookie = mcp_tool_loop._try_acquire_mcp_discovery_lock()
    try:
        assert (storage / ".mcp-discovery.lock").is_file()
        assert mcp_tool_loop._try_acquire_mcp_discovery_lock() is None
    finally:
        cookie.release()


def test_browser_throwaway_profile_and_records(storage, tmp_path):
    from tools import browser_launcher

    for resolve, leaf in ((browser_launcher._ephemeral_root, "chromium"),
                          (browser_launcher._records_dir, "chromium-records")):
        path = resolve(str(tmp_path / "home"))
        assert browser_launcher._private_dir(path) == storage / "cache" / "browser" / leaf


def test_web_result_cache_index(storage):
    from tools import web_result_cache

    payload = {"example": {"at": 1}}
    web_result_cache._save_index(payload)
    assert web_result_cache._load_index() == payload
    assert (storage / "cache" / "web").is_dir()


def test_sandbox_directory(storage, monkeypatch):
    from tools.environments.base import get_sandbox_dir

    monkeypatch.delenv("HERMES_SANDBOX_DIR", raising=False)
    assert get_sandbox_dir() == storage / "sandboxes"
    assert (storage / "sandboxes").is_dir()


def test_lsp_bin_staging(storage):
    from agent.lsp.install import hermes_lsp_bin_dir

    assert hermes_lsp_bin_dir() == storage / "lsp" / "bin"
    assert (storage / "lsp" / "bin").is_dir()


def test_model_catalog_snapshot(storage):
    from hermes_cli import model_catalog

    model_catalog._write_disk_cache({"example": {}})
    assert (storage / "cache" / "model_catalog.json").is_file()


def test_ollama_cloud_model_snapshot(storage):
    from hermes_cli import models_local

    models_local._save_ollama_cloud_cache(["example"])
    assert (storage / "ollama_cloud_models_cache.json").is_file()


def test_mcp_schema_snapshot(storage):
    from tools import mcp_schema_cache

    mcp_schema_cache.write_cache_entry("example", "fingerprint", tools=[{"name": "fixture_tool"}])
    assert (storage / "cache" / mcp_schema_cache._CACHE_FILENAME).is_file()
    assert mcp_schema_cache.get_cached_entry("example", "fingerprint")["tools"] == [{"name": "fixture_tool"}]


def test_tool_discovery_snapshot(storage):
    from tools import registry

    registry._save_discovery_cache({"example": []})
    assert (storage / "cache" / "tool_discovery_cache.json").is_file()


def test_lightpanda_download_cache_directory(storage):
    from tools import browser_lightpanda

    assert browser_lightpanda._http_cache_dir() == storage / "cache" / "browser-use" / "lightpanda" / "http-cache"


def test_browser_use_workspace(storage, monkeypatch):
    from tools import browser_use_cli

    monkeypatch.delenv("BH_AGENT_WORKSPACE", raising=False)
    expected = storage / "cache" / "browser-use" / "workspace" / "test-task"
    assert browser_use_cli._workspace_dir("test-task") == str(expected)
    assert expected.is_dir()


def test_plugin_toolset_discovery_snapshot(storage, monkeypatch):
    from hermes_cli import plugins

    monkeypatch.setattr(plugins, "get_plugin_toolsets", lambda: [("example", "Example", None)])
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: SimpleNamespace(get_portable_mcp_servers=list))
    plugins._persist_plugin_toolset_keys()
    assert json.loads((storage / "cache" / "plugin_toolset_keys.json").read_text())["toolset_keys"] == ["example"]


def test_openrouter_catalog_disk_cache(storage):
    from hermes_cli import models

    models._write_openrouter_catalog_disk([("example", "Example")])
    assert (storage / "cache" / "openrouter_curated_catalog.json").is_file()


def test_nous_recommended_models_disk_cache(storage):
    from hermes_cli import models

    models._write_nous_recommended_disk("https://example.invalid", {"test": "example-model"})
    assert (storage / "cache" / "nous_recommended_cache.json").is_file()


def test_model_reasoning_capabilities_disk_cache(storage):
    from hermes_cli import models_reasoning_caps as caps

    caps._save_reasoning_caps_disk("https://example.invalid", {"example-model": True})
    assert (storage / "cache" / "reasoning_caps.json").is_file()


def test_platform_ca_bundle_is_rebuilt_in_scratch(storage, monkeypatch):
    from agent import ssl_verify

    fake_store = SimpleNamespace(load_default_certs=lambda: None, get_ca_certs=lambda **_: [b"fixture"])
    monkeypatch.setattr(ssl_verify, "_stdlib_ssl_context_class", lambda: lambda _: fake_store)
    monkeypatch.setattr(ssl_verify, "_PLATFORM_STORE_BUNDLE", None)
    assert ssl_verify._platform_store_bundle() == str(storage / "cache" / "platform-ca-bundle.pem")
    assert (storage / "cache" / "platform-ca-bundle.pem").read_text().startswith("-----BEGIN CERTIFICATE-----")


def test_plugin_catalog_cache_and_invalidation(storage, tmp_path, monkeypatch):
    from hermes_cli import plugin_catalog

    monkeypatch.setattr(plugin_catalog, "_download_live_catalog", lambda _: '{"entries": []}')
    assert plugin_catalog.fetch_live_catalog(force=True) == {"entries": []}
    cached = storage / "cache" / "plugin-catalog.json"
    assert cached.is_file()
    plugin_catalog.invalidate_live_cache_for_home(tmp_path / "home")
    assert not cached.exists()


def test_offline_vulnerability_verdict_cache(storage):
    from tools import osv_check

    osv_check._save_disk_cache()
    assert (storage / "cache" / "osv_check.json").is_file()


def test_local_terminal_default_temp_directory(storage):
    from tools.environments.local import _default_terminal_temp_dir

    assert _default_terminal_temp_dir() == storage / "cache" / "terminal"


def test_model_provider_extraction_cache(storage, tmp_path, monkeypatch):
    from hermes_cli import plugin_host_profiles

    plugin = tmp_path / "plugin"
    plugin.mkdir()
    monkeypatch.setattr(plugin_host_profiles, "_extract", lambda *_: {"profiles": []})
    assert plugin_host_profiles._cached_extraction(plugin, "test") == {"profiles": []}
    cached = list((storage / "cache" / "plugin_host" / "model-providers").glob("plugin-*.json"))
    assert len(cached) == 1
    assert json.loads(cached[0].read_text())["payload"] == {"profiles": []}

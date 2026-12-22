import asyncio
import threading

import pytest

from gateway import config as gateway_config
from hermes_cli import config_backend


def test_runtime_override_store_refuses_stale_replacement(tmp_path):
    from hermes_cli.runtime_overrides import open_override_store, OverrideConflict

    first = open_override_store(root=tmp_path)
    second = open_override_store("filesystem", root=tmp_path)
    initial = first.read("alpha")
    assert initial.version == 0
    assert second.compare_and_set("alpha", initial.version, {"display": {"compact": True}}).version == 1
    with pytest.raises(OverrideConflict):
        first.compare_and_set("alpha", initial.version, {})
    assert first.read("alpha").document == {"display": {"compact": True}}
    assert first.read("other").document == {}
    with pytest.raises(ValueError, match="unknown"):
        open_override_store("unknown", root=tmp_path)


def test_runtime_backend_layers_managed_config_without_touching_home(tmp_path, monkeypatch):
    from gateway.config_loader import read_yaml_layers
    from hermes_cli.config import config_write_lock

    home = tmp_path / "pod-home"
    managed = tmp_path / "mounted"
    managed.mkdir()
    managed_file = managed / "config.yaml"
    managed_file.write_text("gateway:\n  multiplex_profiles: false\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_PROFILE_NAME", "default")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.setenv("HERMES_CONFIG_BACKEND", "overrides")
    monkeypatch.setenv("HERMES_RUNTIME_OVERRIDES_DIR", str(tmp_path / "overrides"))
    path = home / "config.yaml"
    with config_write_lock(path):
        config_backend.write_config_key(path, "gateway.quick_commands", True)
    assert read_yaml_layers(home)["gateway"] == {"multiplex_profiles": False, "quick_commands": True}
    assert not home.exists()
    assert managed_file.read_text(encoding="utf-8") == "gateway:\n  multiplex_profiles: false\n"


@pytest.mark.asyncio
async def test_gateway_config_read_does_not_wait_on_event_loop(tmp_path, monkeypatch):
    from pathlib import Path

    managed = tmp_path / "mounted"
    managed.mkdir()
    managed_file = managed / "config.yaml"
    managed_file.write_text("gateway:\n  multiplex_profiles: false\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "no-user-config"))
    started = threading.Event()
    release = threading.Event()
    original = Path.read_text
    loop_thread = threading.get_ident()

    def read(path, *args, **kwargs):
        if path == managed_file:
            assert threading.get_ident() != loop_thread
            started.set()
            assert release.wait(timeout=5)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    task = asyncio.create_task(gateway_config.load_gateway_config_async(strict=True))
    try:
        assert await asyncio.to_thread(started.wait, 3)
        assert not task.done()
    finally:
        release.set()
    assert (await task).multiplex_profiles is False

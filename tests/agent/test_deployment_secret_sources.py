import asyncio
import threading
from pathlib import Path

import pytest

from agent.secret_sources import registry
from agent.secret_sources.base import reset_source_environment, set_source_environment
from hermes_cli import env_loader


def test_mounted_driver_reads_managed_projection_for_only_the_profile(tmp_path, monkeypatch):
    from agent.secret_sources.deployment import open_secret_source

    root = tmp_path / "secrets"
    profile = root / "default"
    profile.mkdir(parents=True)
    (profile / "..revision").mkdir()
    (profile / "..revision" / "key").write_text("fixture-only\n", encoding="utf-8")
    (profile / "..data").symlink_to("..revision")
    (profile / "key").symlink_to("..data/key")
    (root / "not-default").write_text("fixture-private", encoding="utf-8")
    (profile / "escape").symlink_to("../not-default")

    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text(
        "secrets:\n  mounted:\n    enabled: true\n    env_map:\n      EXAMPLE_TOKEN: key\n", encoding="utf-8"
    )
    home = tmp_path / "pod-home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.setenv("HERMES_SECRET_FILES_DIR", str(root))
    config = env_loader._load_secrets_config(home)
    private = {}
    registry.apply_all(config, home, environ=private)
    assert private == {"EXAMPLE_TOKEN": "fixture-only\n"}
    assert not home.exists()
    source = open_secret_source("mounted")
    result = source.fetch({"env_map": {"EXAMPLE_TOKEN": "escape"}}, home)
    assert not result.ok
    assert not result.secrets
    with pytest.raises(ValueError, match="unknown"):
        open_secret_source("unknown")


def test_environment_driver_reads_only_its_scoped_environment(tmp_path, monkeypatch):
    from agent.secret_sources.deployment import open_secret_source

    monkeypatch.setenv("SIBLING_TOKEN", "fixture-other-scope")
    token = set_source_environment({"PROJECTED_TOKEN": "fixture-scope"})
    try:
        source = open_secret_source("env")
        result = source.fetch({"env_map": {"DEST_TOKEN": "PROJECTED_TOKEN"}}, tmp_path)
        assert result.secrets == {"DEST_TOKEN": "fixture-scope"}
        assert "fixture-scope" not in repr(result)
        result = source.fetch({"env_map": {"DEST_TOKEN": "SIBLING_TOKEN"}}, tmp_path)
        assert not result.ok
    finally:
        reset_source_environment(token)


@pytest.mark.asyncio
async def test_mounted_secret_read_does_not_wait_on_loop(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_SECRET_FILES_DIR", str(tmp_path))
    target = tmp_path / "default" / "token"
    target.parent.mkdir()
    target.write_text("fixture-only", encoding="utf-8")
    original = Path.read_text
    started = threading.Event()
    release = threading.Event()
    loop_thread = threading.get_ident()

    def read(path, *args, **kwargs):
        if path == target:
            assert threading.get_ident() != loop_thread
            started.set()
            assert release.wait(timeout=5)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    private = {}
    cfg = {"mounted": {"enabled": True, "env_map": {"EXAMPLE_TOKEN": "token"}}}
    task = asyncio.create_task(registry.apply_all_async(cfg, home, environ=private))
    try:
        assert await asyncio.to_thread(started.wait, 3)
        assert not task.done()
    finally:
        release.set()
    assert (await task).applied_any
    assert private == {"EXAMPLE_TOKEN": "fixture-only"}

"""``security.image_render_paths``: which files ``image.render`` may read on the gateway host."""

import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_constants import get_hermes_home
from tui_gateway import server
from tui_gateway.image_render_paths import allowed_path, configured_mode
from tui_gateway.transport import StdioTransport

PIL = pytest.importorskip("PIL.Image")


def _png(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    PIL.new("RGBA", (32, 16), (0, 200, 90, 255)).save(path, format="PNG")
    return path


def _render(monkeypatch, path, mode):
    cfg = {"display": {"inline_images": "unicode"}}
    if mode is not None:
        cfg["security"] = {"image_render_paths": mode}
    monkeypatch.setattr(server, "_load_cfg", lambda: cfg)
    return server.handle_request(
        {"id": "img", "method": "image.render", "params": {"path": str(path), "cols": 8, "rows": 4}})


def _drawn(response) -> bool:
    assert "error" not in response, response
    return response["result"]["mode"] == "unicode"


def _refused(response) -> bool:
    return response.get("error", {}).get("code") == 4073


@pytest.fixture
def home():
    return get_hermes_home()


@pytest.fixture
def attached(monkeypatch, tmp_path):
    """A sidecar session with *tmp_path/ws* as its cwd, attached to the bound transport."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    transport = StdioTransport(lambda: None, threading.Lock())
    monkeypatch.setitem(server._sessions, "img-sid", {"transport": transport, "cwd": str(workspace)})
    token = server.bind_transport(transport)
    yield workspace
    server.reset_transport(token)


def test_default_reads_any_local_image(monkeypatch, tmp_path):
    outside = _png(tmp_path / "elsewhere" / "pic.png")
    assert _drawn(_render(monkeypatch, outside, None))
    assert _drawn(_render(monkeypatch, outside, "any"))


def test_media_reads_stored_attachments_and_tool_images(monkeypatch, home):
    from tui_gateway.prompt_attachments import stage_image_bytes

    upload = stage_image_bytes(home / "images", _png(home / "src.png").read_bytes(), ".png", prefix="upload")
    canonical_upload = _png(home / "cache" / "images" / "upload_a.png")
    screenshot = _png(home / "cache" / "screenshots" / "browser_1.png")
    generated = _png(home / "cache" / "generated" / "images" / "gen_1.png")
    for path in (upload, canonical_upload, screenshot, generated):
        assert _drawn(_render(monkeypatch, path, "media")), path


def test_media_refuses_everything_else(monkeypatch, tmp_path, home, attached):
    (home / ".env").write_text("OPENAI_API_KEY=sk-test\n")
    (home / "auth.json").write_text("{}")
    _png(home / "skins" / "logo.png")
    workspace_image = _png(attached / "shot.png")
    for path in ("/etc/passwd", home / ".env", home / "auth.json", home / "skins" / "logo.png", workspace_image,
                 tmp_path / "missing.png"):
        assert _refused(_render(monkeypatch, path, "media")), path


def test_workspace_reads_under_the_attached_sessions_cwd(monkeypatch, attached):
    assert _drawn(_render(monkeypatch, _png(attached / "out" / "plot.png"), "workspace"))
    assert _drawn(_render(monkeypatch, _png(attached / ".hermes" / "attachments" / "a.png"), "workspace"))


def test_workspace_refuses_traversal_symlinks_and_other_paths(monkeypatch, tmp_path, attached):
    outside = _png(tmp_path / "outside" / "secret.png")
    link = attached / "link.png"
    link.symlink_to(outside)
    (attached / "dirlink").symlink_to(outside.parent, target_is_directory=True)
    for path in (f"{attached}/../outside/secret.png", link, attached / "dirlink" / "secret.png", "/etc/passwd"):
        assert _refused(_render(monkeypatch, path, "workspace")), path


def test_workspace_never_exposes_the_hermes_home(monkeypatch, home):
    # A session whose cwd contains the home (cwd ~ with home ~/.hermes) still gets no home files.
    transport = StdioTransport(lambda: None, threading.Lock())
    monkeypatch.setitem(server._sessions, "home-sid", {"transport": transport, "cwd": str(home.parent)})
    token = server.bind_transport(transport)
    try:
        (home / ".env").write_text("OPENAI_API_KEY=sk-test\n")
        for path in (home / ".env", _png(home / "skins" / "logo.png")):
            assert _refused(_render(monkeypatch, path, "workspace")), path
        assert _drawn(_render(monkeypatch, _png(home.parent / "beside-home.png"), "workspace"))
        assert _drawn(_render(monkeypatch, _png(home / "cache" / "screenshots" / "s.png"), "workspace"))
    finally:
        server.reset_transport(token)


def test_workspace_ignores_sessions_of_other_connections(monkeypatch, tmp_path):
    other = tmp_path / "other"
    monkeypatch.setitem(server._sessions, "other-sid",
                        {"transport": StdioTransport(lambda: None, threading.Lock()), "cwd": str(other)})
    assert _refused(_render(monkeypatch, _png(other / "pic.png"), "workspace"))


def test_canonical_connection_workspace_is_the_frozen_policy_cwd(monkeypatch, tmp_path):
    # A legacy-fallback request (the shared gateway's socket): the roots are the authority sessions this
    # connection subscribes to. A device session's cwd is a placeholder: its parents stay refused.
    from gateway import session_policy
    from tui_gateway import ws_legacy_fallback

    placeholder = tmp_path / "srv" / "device-placeholder"
    placeholder.mkdir(parents=True)
    policies = {"mine": SimpleNamespace(cwd=str(placeholder), terminal_json=json.dumps({"TERMINAL_ENV": "local"})),
                "other": SimpleNamespace(cwd=str(tmp_path / "other"), terminal_json="{}")}
    authority = SimpleNamespace(profile_id=str(get_hermes_home()), runner=None,
                                sessions={sid: SimpleNamespace(source=sid) for sid in policies})
    monkeypatch.setattr(session_policy, "policy_for_source", lambda runner, source: policies[source])
    token = ws_legacy_fallback._fallback_connection.set(
        SimpleNamespace(authority=authority, subscriptions={"mine": object()}))
    try:
        assert _drawn(_render(monkeypatch, _png(placeholder / "a.png"), "workspace"))
        assert _refused(_render(monkeypatch, _png(tmp_path / "srv" / "b.png"), "workspace"))
        assert _refused(_render(monkeypatch, _png(tmp_path / "other" / "c.png"), "workspace"))
    finally:
        ws_legacy_fallback._fallback_connection.reset(token)


def test_unknown_mode_confines_like_media():
    assert configured_mode({}) == "any"
    assert configured_mode({"security": {"image_render_paths": "Workspace"}}) == "workspace"
    assert configured_mode({"security": {"image_render_paths": "nonsense"}}) == "media"


def test_a_filesystem_root_workspace_is_ignored(tmp_path):
    image = _png(tmp_path / "pic.png")
    root = Path(os.path.abspath(os.sep))
    assert allowed_path(str(image), mode="workspace", homes=[], workspaces=[str(root)]) is None
    assert allowed_path(str(image), mode="workspace", homes=[], workspaces=[str(tmp_path)]) == image.resolve()

"""``profiles.list`` re-parses a profile's ``profile.yaml`` for ui_meta only when it has changed.

The roster polls this every 5s per connection, and the listing already parsed that same file once
(``read_profile_meta``, for description/display_name) before parsing it again here for ui_meta.

The memo must be invisible: an edit — including one made through the ui_meta CAS writer, which
reads the raw document uncached and writes it back — has to show on the very next listing. And
``has_avatar`` is deliberately NOT cached, so an avatar dropped in without touching profile.yaml
still appears.
"""
from __future__ import annotations

from base64 import b64encode
from pathlib import Path

import pytest

import blob_storage
import tui_gateway.server as srv
from tui_gateway import profile_roster_cache as cache

@pytest.fixture(autouse=True)
def _clear_memo():
    cache.invalidate()
    yield
    cache.invalidate()

@pytest.fixture
def home(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("model:\n  provider: openai\n", encoding="utf-8")
    bob = tmp_path / "profiles" / "bob"
    bob.mkdir(parents=True)
    (bob / "config.yaml").write_text("model:\n  provider: openai\n", encoding="utf-8")
    (bob / "profile.yaml").write_text(
        "display_name: Bob\nui_meta:\n  hermes-bots:\n    title: Bob\n"
        "_ui_meta_revisions:\n  hermes-bots: 1\n", encoding="utf-8")
    return tmp_path

def _row(name="bob", **params):
    envelope = srv._methods["profiles.list"](1, {"include_sessions": False, **params})
    return next(p for p in envelope["result"]["profiles"] if p["name"] == name)

def test_the_cas_writer_round_trips_through_the_listing(home):
    """The real write path: profiles.configure reads the raw document, mutates and writes it back."""
    before = _row()["ui_meta_revisions"]["hermes-bots"]

    envelope = srv._methods["profiles.configure"](2, {
        "name": "bob",
        "ui_meta": {"hermes-bots": {"title": "Bobby"}},
        "ui_meta_expected_revisions": {"hermes-bots": before},
    })
    assert envelope["result"]["applied"]["ui_meta"] is True

    row = _row()
    assert row["ui_meta"]["hermes-bots"]["title"] == "Bobby"
    assert row["ui_meta_revisions"]["hermes-bots"] == before + 1

def test_an_avatar_added_without_touching_profile_yaml_is_still_seen(home):
    """``has_avatar`` stays live — that is why it is not part of the cached value."""
    assert _row()["has_avatar"] is False

    assets = home / "profiles" / "bob" / "assets"
    assets.mkdir(parents=True)
    (assets / "avatar.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    assert _row()["has_avatar"] is True


def test_legacy_roster_reads_remote_avatar_existence_live(home, monkeypatch):
    bob = home / "profiles" / "bob"
    objects = blob_storage.Filesystem(home / "objects")
    filesystem = blob_storage.storage_for_home
    monkeypatch.setattr(blob_storage, "storage_for_home",
                        lambda profile: objects if profile == bob else filesystem(profile))

    assert _row()["has_avatar"] is False
    objects.put("assets/avatar.webp", b"RIFFxxxxWEBPfixture")
    assert _row()["has_avatar"] is True
    assert _row("default")["has_avatar"] is False
    objects.delete("assets/avatar.webp")
    assert _row()["has_avatar"] is False


@pytest.mark.parametrize("off_disk", [False, True], ids=["filesystem", "separate-store"])
def test_profile_avatar_rpc_round_trip(home, monkeypatch, off_disk):
    bob = home / "profiles" / "bob"
    local_assets = bob / "assets"
    if off_disk:
        # Real storage driver with a separate root: no avatar files in the profile directory.
        objects = blob_storage.Filesystem(home / "objects")
        filesystem = blob_storage.storage_for_home
        monkeypatch.setattr(blob_storage, "storage_for_home",
                            lambda profile: objects if profile == bob else filesystem(profile))
    else:
        objects = blob_storage.storage_for_home(bob)

    def rpc(method, **params):
        reply = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": method,
                                    "params": {"name": "bob", **params}})
        assert "result" in reply, reply
        return reply["result"]

    png, jpeg = b"\x89PNG\r\n\x1a\nfixture", b"\xff\xd8\xfffixture"
    assert rpc("profiles.get_asset") == {"found": False}
    for ext, mime, content in [("png", "image/png", png), ("jpg", "image/jpeg", jpeg)]:
        encoded = b64encode(content).decode("ascii")
        assert rpc("profiles.set_asset", data=encoded) == {"ok": True, "asset": "avatar", "size": len(content)}
        with objects.get(f"assets/avatar.{ext}") as avatar:
            assert avatar.read() == content
        assert rpc("profiles.get_asset") == {"found": True, "mime": mime, "size": len(content),
                                              "data": f"data:{mime};base64,{encoded}"}
    assert not objects.exists("assets/avatar.png")
    assert rpc("profiles.get_asset", name="default") == {"found": False}
    assert rpc("profiles.set_asset", clear=True) == {"ok": True, "asset": "avatar", "size": 0, "removed": 1}
    assert rpc("profiles.set_asset", clear=True) == {"ok": True, "asset": "avatar", "size": 0, "removed": 0}
    assert rpc("profiles.get_asset") == {"found": False}
    if off_disk:
        assert not local_assets.exists()

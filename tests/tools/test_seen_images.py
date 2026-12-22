"""Every image Hermes loads for the model keeps a copy, and the tool row records its id.

A client that draws the tool card (the Talaria hub) shows that copy when the file the model looked at is gone,
outside the chat's folder, on another machine or a subagent's.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import threading
import time
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tests.agent.test_tool_call_incremental_persistence import (
    _attach_real_session_db, _durable_messages, _make_agent, _mock_tool_call,
)
from tools import seen_images

PIL = pytest.importorskip("PIL.Image")


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(seen_images, "_last_prune", time.time())
    return home


def _png(size=(32, 32), color=(200, 30, 30)) -> bytes:
    out = BytesIO()
    PIL.new("RGB", size, color).save(out, "PNG")
    return out.getvalue()


def _noise_png(size) -> bytes:
    out = BytesIO()
    PIL.frombytes("RGB", size, os.urandom(size[0] * size[1] * 3)).save(out, "PNG")
    return out.getvalue()


def _envelope(data: bytes, mime="image/png") -> dict:
    url = f"data:{mime};base64,{base64.b64encode(data).decode()}"
    return {"_multimodal": True, "content": [{"type": "text", "text": "Image loaded into your context"},
                                             {"type": "image_url", "image_url": {"url": url}}],
            "text_summary": "Image attached natively."}


def test_collect_keeps_exactly_the_bytes_the_model_got(_home):
    data = _png()
    got = seen_images.collect(_envelope(data))
    assert [g["id"] for g in got] == [hashlib.sha256(data).hexdigest()]
    assert got[0]["mime"] == "image/png" and got[0]["bytes"] == len(data) and (got[0]["w"], got[0]["h"]) == (32, 32)
    assert seen_images.read(got[0]["id"]) == ("image/png", data)
    # Content-addressed: the same bytes again are the same record and one stored copy.
    assert seen_images.collect(_envelope(data)) == got
    assert len(list((_home / "seen_images").rglob("*.img"))) == 1


class _ObjectStore:
    """Object-only backend: no local path, context-managed reads, opaque list cursors."""

    def __init__(self):
        self.objects = {}
        self.writes = []
        self.now = time.time()

    def put(self, key, data, *, content_type):
        self.objects[key] = (data, self.now, content_type)
        self.writes.append(key)

    def get(self, key):
        if key not in self.objects:
            raise FileNotFoundError(key)
        return BytesIO(self.objects[key][0])

    def stat(self, key):
        if key not in self.objects:
            raise FileNotFoundError(key)
        data, mtime, _ = self.objects[key]
        return SimpleNamespace(key=key, size=len(data), mtime=mtime, etag=None)

    def exists(self, key):
        return key in self.objects

    def delete(self, key):
        self.objects.pop(key, None)

    def list(self, prefix="", cursor=None, limit=1000):
        keys = sorted(k for k in self.objects if k.startswith(prefix))
        # Force pagination even for a single image. Pass-through cursor, not a key.
        offset = int(cursor.removeprefix("cursor:")) if cursor else 0
        page = keys[offset:offset + 1]
        following = f"cursor:{offset + 1}" if offset + 1 < len(keys) else None
        return SimpleNamespace(items=tuple(self.stat(k) for k in page), cursor=following)


@pytest.fixture
def object_store(monkeypatch):
    backend = _ObjectStore()
    monkeypatch.setattr(seen_images, "_storage", lambda: backend)
    monkeypatch.setattr(seen_images, "time", SimpleNamespace(time=lambda: backend.now))
    monkeypatch.setattr(seen_images, "_maybe_prune", lambda *args: None)
    return backend


def test_collect_persists_model_bytes_to_the_configured_store(object_store, _home):
    data = _png()
    record, = seen_images.collect(_envelope(data))
    image_id = record["id"]
    prefix = f"seen_images/{image_id[:2]}/{image_id}"
    assert object_store.objects[f"{prefix}.img"][::2] == (data, "image/png")
    assert json.loads(object_store.objects[f"{prefix}.json"][0])["id"] == image_id
    assert not (_home / "seen_images").exists()
    assert seen_images.read(image_id, "thumb") == ("image/png", data)
    assert seen_images.collect(_envelope(data)) == [record]
    assert object_store.writes == [f"{prefix}.img", f"{prefix}.json"]


def test_a_large_image_has_a_capped_thumbnail_and_the_full_image():
    data = _noise_png((1400, 900))
    rec = seen_images.collect(_envelope(data))[0]
    assert rec["thumb"] is True
    mime, thumb = seen_images.read(rec["id"], "thumb")
    assert mime == "image/jpeg" and len(thumb) <= seen_images.THUMB_BYTES
    with PIL.open(BytesIO(thumb)) as im:
        assert max(im.size) <= seen_images.THUMB_EDGE
    assert seen_images.read(rec["id"]) == ("image/png", data)


def test_anthropic_style_parts_non_images_and_bad_ids_are_handled():
    data = _png(color=(1, 2, 3))
    part = {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": base64.b64encode(data).decode()}}
    assert seen_images.collect([part])[0]["id"] == hashlib.sha256(data).hexdigest()
    assert seen_images.collect(_envelope(b"not an image at all")) == []
    assert seen_images.collect("plain text") == [] and seen_images.collect(None) == []
    assert seen_images.read("../../etc/passwd") is None
    assert seen_images.read("0" * 64) is None


def test_the_json_result_of_the_auxiliary_vision_path_names_its_copies():
    data = _png(color=(9, 9, 9))
    rec = seen_images.collect(_envelope(data))[0]
    text = json.dumps({"success": True, "analysis": "a red square", "seen_images": [rec, {"id": "../x"}]})
    assert seen_images.collect(text) == seen_images.clean([rec])
    assert [r["id"] for r in seen_images.collect(text)] == [rec["id"]]


def test_prune_drops_old_copies_and_keeps_the_total_under_the_cap(monkeypatch, _home):
    old, new = seen_images.store(_png(color=(1, 1, 1))), seen_images.store(_png(color=(2, 2, 2)))
    for p in (_home / "seen_images" / old["id"][:2]).glob(f"{old['id']}.*"):
        os.utime(p, (time.time() - 500 * 86400,) * 2)
    assert seen_images.prune() == 1
    assert seen_images.read(old["id"]) is None and seen_images.read(new["id"]) is not None
    monkeypatch.setenv("HERMES_SEEN_IMAGES_MAX_BYTES", "1")
    assert seen_images.prune() == 1
    assert seen_images.read(new["id"]) is None


def test_legacy_files_remain_readable_and_refresh_retention_without_rewriting_pixels(_home, monkeypatch):
    monkeypatch.setenv("HERMES_SEEN_IMAGES_RETENTION_DAYS", "2")
    data = _png()
    image_id = hashlib.sha256(data).hexdigest()
    directory = _home / "seen_images" / image_id[:2]
    directory.mkdir(parents=True)
    full, meta = directory / f"{image_id}.img", directory / f"{image_id}.json"
    full.write_bytes(data)
    metadata = json.dumps({"id": image_id, "mime": "image/png", "bytes": len(data), "w": 32,
                           "h": 32, "thumb": False})
    meta.write_text(metadata, encoding="utf-8")
    old = time.time() - 3 * 86400
    for path in (full, meta):
        os.utime(path, (old, old))
    prior_full_mtime = full.stat().st_mtime

    assert seen_images.read(image_id, "thumb") == ("image/png", data)
    assert seen_images.store(data) == json.loads(metadata)
    assert seen_images.prune() == 0
    assert full.stat().st_mtime == prior_full_mtime
    assert meta.stat().st_mtime > old
    assert meta.read_text(encoding="utf-8") == metadata


def test_prune_uses_paginated_object_metadata_for_retention_and_size_cap(object_store, monkeypatch):
    monkeypatch.setenv("HERMES_SEEN_IMAGES_RETENTION_DAYS", "3")
    old = seen_images.store(_png(color=(1, 1, 1)))["id"]
    object_store.now += 4 * 86400
    newer = seen_images.store(_png(color=(2, 2, 2)))["id"]
    object_store.now += 86400
    latest = seen_images.store(_png((700, 700), color=(3, 3, 3)))["id"]
    unrelated = f"seen_images/zz/{old}.img"
    object_store.put(unrelated, b"not a retained image", content_type="application/octet-stream")

    assert seen_images.prune() == 1
    assert seen_images.read(old) is None
    assert unrelated in object_store.objects
    latest_keys = {key for key in object_store.objects if latest in key}
    assert len(latest_keys) == 3
    cap = sum(object_store.stat(key).size for key in latest_keys)
    monkeypatch.setenv("HERMES_SEEN_IMAGES_MAX_BYTES", str(cap))
    assert seen_images.prune() == 1
    assert seen_images.read(newer) is None
    assert set(object_store.objects) == latest_keys | {unrelated}


@pytest.mark.parametrize("access", ["read", "dedup", "thumbnail"])
def test_object_access_refreshes_only_metadata_and_keeps_the_image(object_store, monkeypatch, access):
    monkeypatch.setenv("HERMES_SEEN_IMAGES_RETENTION_DAYS", "2")
    expired = seen_images.store(_png(color=(1, 2, 3)))["id"]
    data = _png((700, 700))
    rec = seen_images.store(data)
    image_id = rec["id"]
    meta = f"seen_images/{image_id[:2]}/{image_id}.json"
    original = object_store.objects[meta][0]
    object_store.writes.clear()
    object_store.now += 86400 + 1
    if access == "dedup":
        assert seen_images.store(data) == rec
    elif access == "thumbnail":
        assert seen_images.read(image_id, "thumb")[0] == "image/jpeg"
    else:
        assert seen_images.read(image_id) == ("image/png", data)
    assert object_store.writes == [meta]
    assert object_store.objects[meta][0] == original
    object_store.now += 86400
    assert seen_images.prune() == 1
    assert seen_images.read(expired) is None
    assert seen_images.read(image_id) == ("image/png", data)
    assert object_store.writes == [meta]  # At most once per day.


@pytest.mark.asyncio
async def test_auxiliary_vision_keeps_the_image_off_the_event_loop(object_store, monkeypatch, tmp_path):
    from tools import vision_tools

    data = _png()
    source = tmp_path / "vision.png"
    source.write_bytes(data)
    loop_thread = threading.get_ident()
    worker_threads = set()
    put = object_store.put

    def record_thread(*args, **kwargs):
        worker_threads.add(threading.get_ident())
        return put(*args, **kwargs)

    async def analyze(**kwargs):
        return "An image description."

    monkeypatch.setattr(object_store, "put", record_thread)
    monkeypatch.setattr(vision_tools, "async_call_llm", analyze)
    monkeypatch.setattr(vision_tools, "extract_content_or_reasoning", lambda response: response)

    result = json.loads(await vision_tools.vision_analyze_tool(str(source), "describe"))
    assert result["success"]
    assert result["seen_images"][0]["id"] == hashlib.sha256(data).hexdigest()
    assert worker_threads and loop_thread not in worker_threads


def test_vision_analyze_on_a_device_file_outside_the_chat_folder_records_a_copy(tmp_path, monkeypatch):
    """The card of this call must show the image after the file is deleted and for a subagent's call."""
    from tools import vision_tools

    elsewhere = tmp_path / "cache" / "relift" / "work" / "sheet.png"
    elsewhere.parent.mkdir(parents=True)
    data = _png((64, 48), (10, 120, 200))
    elsewhere.write_bytes(data)
    monkeypatch.setattr(vision_tools, "_should_use_native_vision_fast_path", lambda: True)
    result = asyncio.run(vision_tools._handle_vision_analyze({"image_url": str(elsewhere), "question": "what"}))
    assert isinstance(result, dict) and result["_multimodal"] is True
    sent = result["content"][1]["image_url"]["url"]

    agent = _make_agent()
    agent._append_guardrail_observation = lambda name, args, res, **kw: res
    db_path = Path(tmp_path) / "state.db"
    db = _attach_real_session_db(agent, db_path, "seen")
    messages = [{"role": "user", "content": "look"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call-1", "type": "function", "function": {"name": "vision_analyze", "arguments": "{}"}}]}]
    agent._flush_messages_to_session_db(messages)
    try:
        with (patch("model_tools.handle_function_call", return_value=result),
              patch("agent.tool_executor.maybe_persist_tool_result", side_effect=lambda **kw: kw["content"])):
            agent._execute_tool_calls_sequential(
                SimpleNamespace(content="", tool_calls=[_mock_tool_call(call_id="call-1")]), messages, "task-1")
    finally:
        db.close()
    elsewhere.unlink()
    live, durable = messages[-1], _durable_messages(db_path, "seen")[-1]
    for row in (live, durable):
        seen = row["display_metadata"]["seen_images"]
        assert len(seen) == 1 and seen[0]["mime"] in ("image/png", "image/jpeg")
    seen = durable["display_metadata"]["seen_images"][0]
    _mime, stored = seen_images.read(seen["id"])
    assert base64.b64encode(stored).decode() in sent  # exactly the bytes the model received
    assert hashlib.sha256(stored).hexdigest() == seen["id"]
    # The model never sees the record.
    assert "seen_images" not in json.dumps(durable["content"])


@pytest.mark.parametrize("backend", ["filesystem", "object"])
def test_the_route_serves_a_stored_copy_only_to_an_authenticated_caller_and_only_by_id(backend, request, monkeypatch):
    from starlette.testclient import TestClient

    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    data = _noise_png((900, 700))
    store = request.getfixturevalue("object_store") if backend == "object" else None
    rec = seen_images.collect(_envelope(data))[0]
    reads = []
    if store is not None:
        get = store.get

        def record_read(key):
            reads.append(key)
            return get(key)

        monkeypatch.setattr(store, "get", record_read)

    client = TestClient(app)
    url = f"/api/seen-images/{rec['id']}"
    assert client.get(url, headers={_SESSION_HEADER_NAME: "wrong"}).status_code == 401
    assert not reads
    ok = client.get(url, headers={_SESSION_HEADER_NAME: _SESSION_TOKEN})
    assert ok.status_code == 200 and ok.content == data and ok.headers["content-type"] == "image/png"
    assert "immutable" in ok.headers["cache-control"]
    thumb = client.get(url + "?size=thumb", headers={_SESSION_HEADER_NAME: _SESSION_TOKEN})
    assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/jpeg" and len(thumb.content) < len(data)
    if store is not None:
        assert [key.rsplit(".", 1)[-1] for key in reads] == ["img", "thumb"]
    for bad in ("0" * 64, "..%2f..%2fetc%2fpasswd", "short"):
        assert client.get(f"/api/seen-images/{bad}", headers={_SESSION_HEADER_NAME: _SESSION_TOKEN}).status_code == 404


def test_images_the_user_sent_natively_are_kept_on_the_user_row():
    from agent.turn_context import _stage_turn_user_message

    data = _png(color=(5, 6, 7))
    content = [{"type": "text", "text": "what is this"}, _envelope(data)["content"][1]]
    agent = SimpleNamespace(_pending_cli_user_message=None)
    row, _ = _stage_turn_user_message(agent, content, "what is this", None, None, None, {"submission_id": "s1"})
    seen = row["display_metadata"]["seen_images"]
    assert seen[0]["id"] == hashlib.sha256(data).hexdigest() and row["display_metadata"]["submission_id"] == "s1"
    plain, _ = _stage_turn_user_message(agent, "hello", "hello", None, None, None, None)
    assert "display_metadata" not in plain

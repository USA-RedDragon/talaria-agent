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
import subprocess
import sys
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


def test_collect_keeps_exactly_the_bytes_the_model_got():
    data = _png()
    got = seen_images.collect(_envelope(data))
    assert [g["id"] for g in got] == [hashlib.sha256(data).hexdigest()]
    assert got[0]["mime"] == "image/png" and got[0]["bytes"] == len(data) and (got[0]["w"], got[0]["h"]) == (32, 32)
    assert seen_images.read(got[0]["id"]) == ("image/png", data)
    # Content-addressed: the same bytes again are the same record and one stored copy.
    assert seen_images.collect(_envelope(data)) == got
    assert len(list(seen_images.root().rglob("*.img"))) == 1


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


def test_prune_drops_old_copies_and_keeps_the_total_under_the_cap(monkeypatch):
    old, new = seen_images.store(_png(color=(1, 1, 1))), seen_images.store(_png(color=(2, 2, 2)))
    for p in seen_images._paths(old["id"]):
        if p.exists():
            os.utime(p, (time.time() - 500 * 86400,) * 2)
    assert seen_images.prune() == 1
    assert seen_images.read(old["id"]) is None and seen_images.read(new["id"]) is not None
    monkeypatch.setenv("HERMES_SEEN_IMAGES_MAX_BYTES", "1")
    assert seen_images.prune() == 1
    assert seen_images.read(new["id"]) is None


def test_prune_stats_each_image_file_at_most_once(monkeypatch):
    full, thumb, meta = seen_images._paths("ab" * 32)
    full.parent.mkdir(parents=True)
    for path in (full, thumb, meta):
        path.write_bytes(b"data")
    without_thumb = seen_images._paths("ab" + "0" * 62)
    for path in (without_thumb[0], without_thumb[2]):
        path.write_bytes(b"data")

    stat = os.stat
    image_stats = []

    def count_stat(path, *args, **kwargs):
        if Path(path).parent == full.parent:
            image_stats.append(Path(path))
        return stat(path, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(os, "stat", count_stat)
        assert seen_images.prune() == 0
    assert sorted(image_stats) == sorted([full, thumb, meta, without_thumb[0], without_thumb[2]])


def _store_in_fresh_process(data, *, blocked_unlink=None):
    subprocess.run(
        [sys.executable, "-c", """
import sys
import threading
from pathlib import Path
from tools import seen_images

if sys.argv[1]:
    unlink = Path.unlink

    def guarded_unlink(self, *args, **kwargs):
        if str(self) == sys.argv[1]:
            raise PermissionError(str(self))
        return unlink(self, *args, **kwargs)

    Path.unlink = guarded_unlink

assert seen_images.store(sys.stdin.buffer.read()) is not None
for thread in threading.enumerate():
    if thread.name == 'seen-images-prune':
        thread.join(timeout=10)
        assert not thread.is_alive()
""", str(blocked_unlink) if blocked_unlink is not None else ""],
        input=data, check=True, timeout=15,
    )


def _expired_copy(image_id):
    full, _, meta = seen_images._paths(image_id)
    full.parent.mkdir(parents=True, exist_ok=True)
    for path in (full, meta):
        path.write_bytes(b"fixture")
        os.utime(path, (time.time() - 500 * 86400,) * 2)
    return full


def test_recent_successful_prune_is_reused_after_process_restart():
    data = _png()
    first = _expired_copy("a" * 64)
    _store_in_fresh_process(data)
    assert not first.exists()

    second = _expired_copy("b" * 64)
    _store_in_fresh_process(data)
    assert second.exists()


@pytest.mark.parametrize("invalid", ["expired", "future", "corrupt", "changed_policy"])
def test_prune_rechecks_store_when_the_stamp_is_not_current(invalid, monkeypatch):
    data = _png()
    _store_in_fresh_process(data)
    stamp = seen_images.root() / seen_images._PRUNE_STAMP
    if invalid == "expired":
        os.utime(stamp, (time.time() - seen_images._PRUNE_EVERY_S,) * 2)
    elif invalid == "future":
        os.utime(stamp, (time.time() + seen_images._PRUNE_EVERY_S,) * 2)
    elif invalid == "corrupt":
        stamp.write_bytes(b"wrong")
    else:
        monkeypatch.setenv("HERMES_SEEN_IMAGES_RETENTION_DAYS", "399")
    expired = _expired_copy("a" * 64)
    _store_in_fresh_process(data)
    assert not expired.exists()


def test_partial_prune_can_retry_after_process_restart():
    data = _png()
    expired = _expired_copy("a" * 64)
    _store_in_fresh_process(data, blocked_unlink=expired)
    assert expired.exists()
    assert not (seen_images.root() / seen_images._PRUNE_STAMP).exists()
    _store_in_fresh_process(data)
    assert not expired.exists()


def test_prune_leaves_the_scan_to_the_process_holding_the_lock():
    from pm.filesystem import lock_path

    expired = _expired_copy("a" * 64)
    fd = lock_path(seen_images.root() / ".prune.lock", timeout=0)
    assert fd is not None
    try:
        _store_in_fresh_process(_png())
        assert expired.exists()
        assert not (seen_images.root() / seen_images._PRUNE_STAMP).exists()
    finally:
        os.close(fd)
    _store_in_fresh_process(_png())
    assert not expired.exists()


def test_prune_targets_the_home_of_the_storing_context(tmp_path, monkeypatch):
    import threading

    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    unrouted = _expired_copy("a" * 64)
    monkeypatch.setattr(seen_images, "_last_routed_prune", {})
    for n in range(2):
        routed = tmp_path / f"routed-{n}"
        token = set_hermes_home_override(routed)
        try:
            expired = _expired_copy("a" * 64)
            assert seen_images.store(_png()) is not None
        finally:
            reset_hermes_home_override(token)
        for worker in threading.enumerate():
            if worker.name == "seen-images-prune":
                worker.join(timeout=10)
                assert not worker.is_alive()
        assert not expired.exists()
    assert unrouted.exists()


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


def test_the_route_serves_a_stored_copy_only_to_an_authenticated_caller_and_only_by_id():
    from starlette.testclient import TestClient

    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    data = _noise_png((900, 700))
    rec = seen_images.collect(_envelope(data))[0]
    client = TestClient(app)
    url = f"/api/seen-images/{rec['id']}"
    assert client.get(url, headers={_SESSION_HEADER_NAME: "wrong"}).status_code == 401
    ok = client.get(url, headers={_SESSION_HEADER_NAME: _SESSION_TOKEN})
    assert ok.status_code == 200 and ok.content == data and ok.headers["content-type"] == "image/png"
    assert "immutable" in ok.headers["cache-control"]
    thumb = client.get(url + "?size=thumb", headers={_SESSION_HEADER_NAME: _SESSION_TOKEN})
    assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/jpeg" and len(thumb.content) < len(data)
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

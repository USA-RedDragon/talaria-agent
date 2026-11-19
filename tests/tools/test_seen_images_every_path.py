"""No image a model looked at goes without a kept copy: every tool result and user message that carries one."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import time
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tools import seen_images

PIL = pytest.importorskip("PIL.Image")


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(seen_images, "_last_prune", time.time())
    return home


def _png(color=(200, 30, 30), size=(40, 30)) -> bytes:
    out = BytesIO()
    PIL.new("RGB", size, color).save(out, "PNG")
    return out.getvalue()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_computer_use_native_capture_is_kept_by_the_executor_hook():
    from tools.computer_use import tool as cu_tool
    from tools.computer_use.backend import CaptureResult

    data = _png()
    cap = CaptureResult(mode="som", width=40, height=30, png_b64=base64.b64encode(data).decode(), elements=[],
                        app="App", window_title="W", png_bytes_len=len(data))
    with patch.object(cu_tool, "_should_route_through_aux_vision", return_value=False):
        resp = cu_tool._capture_response(cap)
    assert [r["id"] for r in seen_images.collect(resp)] == [_sha(data)]


def test_computer_use_capture_routed_to_the_auxiliary_model_keeps_the_image_it_saw():
    from tools.computer_use import tool as cu_tool
    from tools.computer_use.backend import CaptureResult

    data = _png((1, 2, 3))
    cap = CaptureResult(mode="som", width=40, height=30, png_b64=base64.b64encode(data).decode(), elements=[],
                        app="App", window_title="W", png_bytes_len=len(data))

    async def aux(path, prompt, *a, **k):  # what vision_analyze_tool returns for the image it was given
        from pathlib import Path

        url = "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()
        recs = seen_images.collect([{"type": "image_url", "image_url": {"url": url}}])
        return json.dumps({"success": True, "analysis": "a button", "seen_images": recs})

    with patch.object(cu_tool, "_should_route_through_aux_vision", return_value=True), \
            patch("tools.vision_tools.vision_analyze_tool", aux), \
            patch("model_tools._run_async", lambda coro: asyncio.run(coro)):
        resp = cu_tool._capture_response(cap)
    assert isinstance(resp, str) and json.loads(resp)["vision_analysis"] == "a button"
    kept = seen_images.collect(resp)
    assert len(kept) == 1
    assert seen_images.read(kept[0]["id"]) is not None


def test_browser_use_native_screenshot_is_kept(tmp_path):
    from tools import browser_use_cli

    shot = tmp_path / "shot.png"
    shot.write_bytes(_png((9, 9, 9)))
    with patch("tools.vision_tools._should_use_native_vision_fast_path", return_value=True):
        env = browser_use_cli._native_screenshot_result({"ok": True}, str(shot))
    assert env is not None and len(seen_images.collect(env)) == 1


def test_a_mcp_style_envelope_and_a_bare_part_list_are_kept():
    data = _png((7, 8, 9))
    part = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(data).decode()}}
    env = {"_multimodal": True, "content": [{"type": "text", "text": "x"}, part], "text_summary": "x"}
    assert [r["id"] for r in seen_images.collect(env)] == [_sha(data)]
    assert [r["id"] for r in seen_images.collect([part])] == [_sha(data)]


def test_text_mode_attachments_are_kept_on_the_user_row(tmp_path):
    """The auxiliary vision model described these files for the main model: the row keeps what it looked at."""
    from agent.turn_context import _stage_turn_user_message

    data = _png((50, 60, 70))
    path = tmp_path / "photo.png"
    path.write_bytes(data)
    note = (f"[The user sent an image~ Here's what I can see:\na cat]\n[If you need a closer look, use "
            f"vision_analyze with image_url: {path} ~]\n\nwhat is it")
    agent = SimpleNamespace(_pending_cli_user_message=None)
    row, _ = _stage_turn_user_message(agent, note, "what is it", None, None, None, None)
    assert [r["id"] for r in row["display_metadata"]["seen_images"]] == [_sha(data)]
    plain, _ = _stage_turn_user_message(agent, "no image here", "no image here", None, None, None, None)
    assert "display_metadata" not in plain
    gone, _ = _stage_turn_user_message(agent, note.replace(str(path), str(tmp_path / "gone.png")), "x", None, None, None, None)
    assert "display_metadata" not in gone


def test_collect_files_skips_what_is_not_an_image(tmp_path):
    text = tmp_path / "a.txt"
    text.write_text("hello")
    assert seen_images.collect_files([str(text), str(tmp_path / "missing.png"), None]) == []


def test_the_executor_keeps_copies_on_both_commit_paths():
    """Sequential and concurrent tool batches both commit through one function that calls the hook."""
    import inspect

    from agent import tool_executor

    src = inspect.getsource(tool_executor)
    assert src.count("_commit_tool_result(") == 3  # the definition and the two batch paths
    assert "_collect_seen_images(function_result)" in inspect.getsource(tool_executor._commit_tool_result)

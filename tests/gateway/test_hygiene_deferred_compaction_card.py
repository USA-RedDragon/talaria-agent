"""A hygiene compaction that commits after its turn-hold tells the chat's viewers it compacted.

On 2026-12-01 the only real compaction of talaria-platform committed on the detached hygiene worker
106 s after the turn moved on; the worker has no status callback, so the hub drew no summary card.
"""

import asyncio
import importlib
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gateway.config import Platform
from gateway.session import SessionSource
from tests.gateway.test_session_hygiene_turnhold_adoption import (
    _build_runner,
    _CaptureAdapter,
    _drain_deferred,
    _install_fakes,
    _make_event,
    _write_turnhold_config,
)


@pytest.mark.asyncio
async def test_deferred_commit_announces_the_compaction(monkeypatch, tmp_path):
    release_worker = threading.Event()
    committed = threading.Event()
    fake_db = MagicMock()
    fake_db.get_compression_failure_cooldown.return_value = None

    class FencedAgent:
        def __init__(self, **kwargs):
            self.session_id = kwargs.get("session_id", "sess-97963")
            self._session_db = kwargs.get("session_db")
            self._last_compaction_in_place = False
            self.context_compressor = SimpleNamespace(bind_session_state=MagicMock(), _last_compress_aborted=False,
                                                      _last_aux_model_failure_model=None)
            self.shutdown_memory_provider = MagicMock()
            self.close = MagicMock()

        def _compress_context(self, messages, *_args, commit_fence=None, **_kwargs):
            commit_fence.mark_commit_watermark_fenced()
            started = time.monotonic()
            while not release_worker.is_set() and time.monotonic() - started < 20:
                commit_fence.touch_progress()
                time.sleep(0.01)
            if not commit_fence.begin_commit():
                return (messages, None)
            try:
                self._last_compaction_in_place = True
                committed.set()
                return ([{"role": "assistant", "content": "summary"}], None)
            finally:
                commit_fence.finish_commit()

    gateway_run = importlib.import_module("gateway.run")
    _write_turnhold_config(tmp_path)
    _install_fakes(monkeypatch, gateway_run, tmp_path, FencedAgent)
    runner = _build_runner(gateway_run, _CaptureAdapter(), fake_db)
    announce = MagicMock()
    runner._hmwa_hygiene_announce_deferred_compaction = announce
    event = _make_event()

    assert await asyncio.wait_for(runner._handle_message(event), timeout=15) == "ok"
    announce.assert_not_called()
    release_worker.set()
    await asyncio.wait_for(asyncio.to_thread(committed.wait, 5), timeout=6)
    await _drain_deferred(runner)
    for _ in range(100):
        if announce.called:
            break
        await asyncio.sleep(0.02)
    announce.assert_called_once()
    assert announce.call_args.args[0].chat_id == event.source.chat_id


def _runner_with_live(gateway_run, chat_id):
    published = []
    live = SimpleNamespace(event_stream=SimpleNamespace(
        publish=lambda sid, payload, event_type: published.append((sid, payload, event_type))))
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.session_authority = SimpleNamespace(sessions={chat_id: live})
    return runner, published


def test_announce_publishes_a_compacted_status_to_local_viewers():
    from agent.conversation_compression import COMPACTION_DONE_STATUS
    gateway_run = importlib.import_module("gateway.run")
    runner, published = _runner_with_live(gateway_run, "sess-1")
    runner._hmwa_hygiene_announce_deferred_compaction(
        SessionSource(platform=Platform.LOCAL, chat_id="sess-1", chat_type="dm", user_id="u"))
    assert published == [("sess-1", {"kind": "compacted", "text": COMPACTION_DONE_STATUS}, "status.update")]


def test_announce_leaves_messaging_chats_alone():
    gateway_run = importlib.import_module("gateway.run")
    runner, published = _runner_with_live(gateway_run, "12345")
    runner._hmwa_hygiene_announce_deferred_compaction(
        SessionSource(platform=Platform.TELEGRAM, chat_id="12345", chat_type="dm", user_id="u"))
    assert published == []

from types import SimpleNamespace
from unittest.mock import patch

import httpx
import openai
import pytest

from agent import context_compressor as cc
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import storage_handle


@pytest.mark.parametrize("failure, first", [(openai.APIConnectionError, 30), (openai.APITimeoutError, 60)])
def test_network_backoff_survives_turn_start_and_expires(tmp_path, monkeypatch, failure, first):
    store = storage_handle(tmp_path)
    seed_session(store, "lane", "cli")
    seed_session(store, "sibling", "cli")
    now = 1_700_000_000.0
    monkeypatch.setattr(cc, "time", SimpleNamespace(time=lambda: now, monotonic=lambda: now))
    monkeypatch.setattr(cc, "get_model_context_length", lambda *args, **kwargs: 500000)
    rows = [{"role": "user", "content": "check"}, {"role": "assistant", "content": "ok"}]
    error = failure(request=httpx.Request("POST", "https://example.invalid"))

    def resume(lane="lane"):
        compressor = cc.ContextCompressor(model="main", quiet_mode=True)
        compressor.bind_session_state(store, lane, persistence=store)
        return compressor

    def fail():
        compressor = resume()
        assert compressor.should_compress(compressor.threshold_tokens)
        with patch.object(cc, "call_llm", side_effect=error) as summary:
            assert compressor._generate_summary(rows) is None
        assert summary.call_count == 1
        assert compressor._last_summary_network_failure
        assert compressor._consecutive_timeout_failures == int(first == 60)
        return store.messages.read_compression_cooldown_snapshot("lane").until - now

    for delay in (first, 120, 300, 300):
        assert fail() == pytest.approx(delay)
        assert resume("sibling").should_compress(500000)
        now += delay - 1
        assert not resume().should_compress(450000)
        now += 1
    now += 601
    assert fail() == pytest.approx(first)
    now += first
    assert fail() == pytest.approx(120)
    compressor = resume()
    with patch.object(compressor, "_call_summary_llm", return_value="Recovered summary"):
        assert compressor._generate_summary(rows, bypass_cooldown=True)
    assert fail() == pytest.approx(first)

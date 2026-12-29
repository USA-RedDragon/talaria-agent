from copy import deepcopy
import hashlib

from tests.agent.test_proactive_prune_archive import _compressor, _round, _transcript


def test_append_only_hashes_new_outputs_and_prices_changed_candidates(monkeypatch):
    from agent import context_compressor as cc

    monkeypatch.delenv("TALARIA_NATIVE_ROUND", raising=False)
    compressor = _compressor()
    compressor.proactive_prune_min_reclaim_tokens = 1000000
    history = _transcript(24, 600)
    history[3]["content"] *= 4
    rows = history + [{"role": "user", "content": "continue"}]
    for n in range(40):
        rows.extend(_round(40 + n, f"{n}" + "z" * 2500))
    cache = {}
    hashes, summaries, prices = [], [], []
    original_hash = hashlib.md5
    original_summary = cc._summarize_tool_result
    original_price = cc._estimate_msg_budget_tokens

    def digest(value, *args, **kwargs):
        hashes.append(value)
        return original_hash(value, *args, **kwargs)

    def summarize(*args):
        summaries.append(args)
        return original_summary(*args)

    def price(row, *args, **kwargs):
        prices.append(row)
        return original_price(row, *args, **kwargs)

    def check():
        hashes.clear()
        summaries.clear()
        prices.clear()
        prior = deepcopy(rows)
        result, count = compressor.prune_tool_results_only(
            rows, current_tokens=205000, turn_start=len(history), round_cache=cache
        )
        assert not count and result is rows and result == prior

    monkeypatch.setattr(hashlib, "md5", digest)
    monkeypatch.setattr(cc, "_summarize_tool_result", summarize)
    monkeypatch.setattr(cc, "_estimate_msg_budget_tokens", price)
    check()
    assert len(hashes) >= 40
    assert len(summaries) == 1
    for n in range(5):
        rows.extend(_round(100 + n, f"{n}" + "y" * 4000))
        check()
        assert hashes == [rows[-1]["content"].encode()]
        assert not summaries
        assert len(prices) <= 6
    rows[2]["tool_calls"][0]["function"]["arguments"] = '{"path":"different"}'
    check()
    assert len(summaries) == 1 and "different" in summaries[0][1]
    assert not hashes
    rows[3]["content"] += "edited"
    check()
    assert hashes == [rows[3]["content"].encode()]
    assert len(summaries) == 1

def test_running_turn_duplicates_and_reclaim_match_full_scan(tmp_path, monkeypatch):
    from tools import tool_result_storage as storage
    import json
    import time

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    fixed = time.gmtime(1700000000)
    from types import SimpleNamespace

    monkeypatch.setattr(storage, "time", SimpleNamespace(gmtime=lambda: fixed, strftime=time.strftime, time=time.time))

    def replay(mode):
        if mode is None:
            monkeypatch.delenv("TALARIA_NATIVE_ROUND", raising=False)
        else:
            monkeypatch.setenv("TALARIA_NATIVE_ROUND", mode)
        compressor = _compressor()
        compressor.proactive_prune_min_reclaim_tokens = 1000000
        cache = {}
        rows = _transcript(10, 5400)
        boundary = len(rows)
        rows.extend([{"role": "user", "content": "continue"}, *_round(100, "y" * 7000)])
        results = []
        for step in range(4):
            if step == 1:
                rows.extend(_round(101, rows[3]["content"]))
            if step == 2:
                rows[4]["tool_calls"][0]["function"]["arguments"] = '{"path":"changed"}'
            if step == 3:
                compressor.proactive_prune_min_reclaim_tokens = 1000
            prior = deepcopy(rows)
            result, count = compressor.prune_tool_results_only(
                rows, current_tokens=205000, turn_start=boundary, round_cache=cache
            )
            assert rows == prior and result[boundary:] == prior[boundary:]
            assert bool(count) == (step == 3)
            results.append(json.dumps((result, count, compressor._proactive_prune_rearm_tokens)).encode())
        assert result[3]["content"].startswith("[Duplicate tool output")
        assert "changed" in result[5]["content"]
        archives = sorted((tmp_path / "cache" / "pruned").iterdir())
        assert len(archives) == count
        for path in archives:
            results.append(path.read_bytes())
            path.unlink()
        return results

    assert replay("off") == replay(None)

def test_uncached_prune_preserves_override_signatures():
    from agent.context_compressor import ContextCompressor

    class Custom(ContextCompressor):
        @staticmethod
        def _dedupe_tool_results(result):
            return ContextCompressor._dedupe_tool_results(result)

        @staticmethod
        def _demote_tool_result_at(result, idx, calls, minimum, skills=None):
            return ContextCompressor._demote_tool_result_at(result, idx, calls, minimum, skills)

    from unittest.mock import patch

    with patch("agent.context_compressor.get_model_context_length", return_value=1_000_000):
        compressor = Custom(model="test", quiet_mode=True, protect_first_n=2, protect_last_n=4)
    assert compressor._prune_old_tool_results(_transcript(), protect_tail_count=4)[1] > 0

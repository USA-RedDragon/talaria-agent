import time

import pytest

from tests.agent.test_proactive_prune_archive import _compressor, _transcript


@pytest.mark.parametrize("prefix", [0, 1, 8])
def test_skip_protected_only_projection(monkeypatch, tmp_path, prefix):
    from agent import context_compressor_prune as prune

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    rows = _transcript(150, 6500)[1:]
    rows[:0] = [dict(role="system", content="system")] * prefix
    scans, prices = [], []
    budget = prune._prune_budget

    def price(*args):
        prices.append(1)
        return budget(*args)

    monkeypatch.setattr(prune, "_prune_budget", price)
    for mode in ("off", "on"):
        monkeypatch.setenv("TALARIA_NATIVE_ROUND", mode)
        compressor = _compressor()
        scan = compressor._prune_old_tool_results

        def project(*args, **kwargs):
            scans.append(1)
            return scan(*args, **kwargs)

        monkeypatch.setattr(compressor, "_prune_old_tool_results", project)
        cache = {}
        scans.clear()
        prices.clear()
        start = time.thread_time_ns()
        for _ in range(5):
            result, count = compressor.prune_tool_results_only(
                rows, current_tokens=205000, turn_start=prefix, round_cache=cache
            )
            assert result is rows and count == 0
        print(mode, "protected prune ms", (time.thread_time_ns() - start) / 5e6)
        assert len(scans) == len(prices) == (0 if mode == "on" else 5)
        assert not (tmp_path / "cache" / "pruned").exists()


def test_only_project_old_text_but_keep_active_duplicates_and_images(
    monkeypatch, tmp_path
):
    from agent import context_compressor as cc, context_compressor_prune as restore

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    prior = _transcript(8, 3500)
    current = _transcript(60, 5500)[1:]
    current[2]["content"] = prior[3]["content"]
    for group in (current, prior):
        for idx in (4, 6):
            group[idx + (group is prior)]["content"] = [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,YQ=="},
                }
            ]
    rows = prior + current
    counts, projected = [], []
    summarize = cc._summarize_tool_result
    seen = []

    def count(*args):
        seen.append(args[-1])
        return summarize(*args)

    monkeypatch.setattr(cc, "_summarize_tool_result", count)
    for mode in ("off", "on"):
        monkeypatch.setenv("TALARIA_NATIVE_ROUND", mode)
        compressor = _compressor()
        compressor.proactive_prune_min_reclaim_tokens = 1000000
        original = restore._keep_running_turn

        def witness(*args):
            kept = original(*args)
            projected.append(kept[0])
            return kept

        with monkeypatch.context() as m:
            m.setattr(restore, "_keep_running_turn", witness)
            seen.clear()
            result, changed = compressor.prune_tool_results_only(
                rows, current_tokens=205000, turn_start=len(prior), round_cache={}
            )
            assert result is rows and changed == 0
            counts.append(len(seen))
    assert projected[0] == projected[1]
    assert projected[0][len(prior) :] == current
    assert projected[0][3]["content"].startswith("[Duplicate tool output")
    assert 0 < counts[1] < counts[0] / 3

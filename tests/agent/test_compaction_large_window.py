"""A 1M-window chat keeps a large recent tail and a real summary, and its in-flight work state is restored by code.

Jacob's rule: compaction should be rare and, when it happens, seamless. A fixed 25K tail and 10K summary
ceiling left an 850K chat with ~3% of its history and no memory of what it was doing."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import compaction_structured as cs
from agent import compaction_workstate as ws
from agent.context_compressor import ContextCompressor
from agent.context_compressor_tail import lean_tail_budget
from agent.model_metadata import estimate_messages_tokens_rough as est

ONE_M = 1_048_576


def _comp(window, threshold=0.80):
    with patch("agent.context_compressor.get_model_context_length", return_value=window):
        c = ContextCompressor(model="glm-5.3", threshold_percent=threshold, protect_first_n=3, protect_last_n=20,
                              quiet_mode=True, tail_mode="lean")
        c.context_length  # resolve while patched
    return c


def test_tail_of_a_1m_chat_is_a_share_of_the_window():
    c = _comp(ONE_M)
    assert c.tail_token_budget >= 60_000, c.tail_token_budget  # was 25,000


def test_small_and_mid_windows_keep_their_tails():
    assert lean_tail_budget(200_000, 160_000) == 10_000
    assert lean_tail_budget(262_144, 209_715) == 10_000
    assert lean_tail_budget(400_000, 320_000) == 10_000


def test_summary_ceiling_grows_with_the_window():
    assert _comp(ONE_M).max_summary_tokens >= 20_000  # was 10,000
    assert _comp(200_000).max_summary_tokens == 10_000


def test_compact_summary_caps_scale_with_the_window():
    assert cs.window_scale(ONE_M) == 4
    assert cs.window_scale(200_000) == 1
    big = cs.build_prompt("x", style=cs.STYLE_COMPACT, scale=4)
    small = cs.build_prompt("x", style=cs.STYLE_COMPACT)
    assert "At most 600 words" in big and "At most 150 words" in small
    long_reply = "## 1. Primary Request and Intent\n" + "w " * 400 + "\n## 2. Key Facts\n- a\n## 3. Current Work and Next Step\n" + "v " * 400
    assert len(cs.normalize(long_reply, style=cs.STYLE_COMPACT, scale=4).split()) > 600
    assert len(cs.normalize(long_reply, style=cs.STYLE_COMPACT).split()) < 400


def _agent():
    return SimpleNamespace(session_id="sess-1", task_id="task-1")


def _msgs():
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Migrate the widget table, then run the e2e suite and report."},
        {"role": "assistant", "content": "Starting the migration; next I will run make e2e and wait on it."},
        {"role": "tool", "tool_call_id": "x", "content": "pad " * 25_000},
    ]


def test_workstate_names_request_processes_and_subagents():
    proc = SimpleNamespace(id="proc_abc", command="make e2e", pid=4242, started_at=1_765_000_000.0,
                           output_buffer="step 41/90 ok\nstep 42/90 ok\n")
    sub = {"subagent_id": "sa-1-xx", "goal": "port the widget tests", "status": "running", "depth": 1,
           "tool_count": 17, "model": "sonnet"}
    with patch.object(ws, "_running_processes", return_value=[proc]), \
            patch.object(ws, "_open_subagents", return_value=[sub]):
        block = ws.build(_agent(), _msgs())
    assert ws.WORKSTATE_HEADING in block
    assert "Migrate the widget table" in block
    assert "run make e2e and wait on it" in block
    assert "proc_abc" in block and "make e2e" in block and "step 42/90 ok" in block
    assert "sa-1-xx" in block and "port the widget tests" in block


def test_workstate_is_empty_without_anything_in_flight():
    with patch.object(ws, "_running_processes", return_value=[]), patch.object(ws, "_open_subagents", return_value=[]):
        block = ws.build(_agent(), [{"role": "system", "content": "s"}])
    assert block == ""


def test_fold_replaces_the_old_block_and_is_idempotent():
    proc = SimpleNamespace(id="proc_abc", command="make e2e", pid=1, started_at=1.0, output_buffer="ok")
    compressed = [{"role": "system", "content": "s"}, {"role": "user", "content": "carry on"},
                  {"role": "assistant", "content": "ok"}]
    with patch.object(ws, "_running_processes", return_value=[proc]), patch.object(ws, "_open_subagents", return_value=[]):
        ws.fold(_agent(), compressed, _msgs())
        ws.fold(_agent(), compressed, _msgs())
    text = json.dumps(compressed, ensure_ascii=False)
    assert text.count(ws.WORKSTATE_HEADING) == 1
    assert "proc_abc" in compressed[-1]["content"]
    assert compressed[-1]["role"] == "user"


def _history(tokens):
    m = [{"role": "system", "content": "sys " * 500}]
    i = 0
    while est(m) < tokens:
        i += 1
        m.append({"role": "user", "content": f"step {i}: please do task number {i} " + "detail " * 60})
        m.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function",
                  "function": {"name": "terminal", "arguments": json.dumps({"command": f"make step{i}"})}}]})
        m.append({"role": "tool", "tool_call_id": f"c{i}", "content": "out " * 1500})
        m.append({"role": "assistant", "content": f"done step {i} " + "result " * 80})
    return m


def test_an_850k_chat_keeps_a_large_tail_after_compaction():
    reply = MagicMock()
    reply.choices = [MagicMock()]
    reply.choices[0].message.content = (
        "## 1. Primary Request and Intent\n" + "Ship the widget. " * 20 + "\n## 2. Key Facts\n- fact a\n"
        "## 3. Current Work and Next Step\n" + "Finish migration. " * 20)
    reply.usage = None
    msgs = _history(850_000)
    with patch("agent.context_compressor.get_model_context_length", return_value=ONE_M), \
            patch("agent.context_compressor.call_llm", return_value=reply):
        c = ContextCompressor(model="glm-5.3", threshold_percent=0.80, protect_first_n=3, protect_last_n=20,
                              quiet_mode=True, tail_mode="lean")
        c.summary_style = "compact"
        out = c.compress(msgs, current_tokens=est(msgs), force=True)
    kept = est(out)
    print(f"tokens before={est(msgs)} after={kept} tail_budget={c.tail_token_budget}")
    assert kept >= 90_000, kept  # was ~64,000 with a 25K tail
    assert kept <= 0.20 * ONE_M


def test_fold_merges_into_a_trailing_user_row_and_strips_it_again():
    proc = SimpleNamespace(id="proc_abc", command="make e2e", pid=1, started_at=1.0, output_buffer="ok")
    compressed = [{"role": "system", "content": "s"}, {"role": "user", "content": "carry on"}]
    with patch.object(ws, "_running_processes", return_value=[proc]), patch.object(ws, "_open_subagents", return_value=[]):
        ws.fold(_agent(), compressed, _msgs())
    assert len(compressed) == 2 and compressed[-1]["content"].startswith("carry on\n\n" + ws.WORKSTATE_HEADING)
    with patch.object(ws, "_running_processes", return_value=[]), patch.object(ws, "_open_subagents", return_value=[]):
        ws.fold(_agent(), compressed, [{"role": "system", "content": "s"}])
    assert compressed[-1]["content"] == "carry on"

"""``compression.keep_last_skill_chars`` with ``proactive_prune_tokens``: the proactive prune spares the skill
compaction would keep, so the handoff can still carry its body instead of a reload marker."""

import json

from agent.compaction_skill_pin import keepable_newest_skill
from tests.agent.test_compaction_skill_pin import PDF_BODY, SHEET_BODY, _compressor, _skill_view


def _tool_round(call_id, n):
    return [
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": call_id, "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f"f{n}"})},
        }]},
        {"role": "tool", "tool_call_id": call_id, "content": f"file {n}\n" + "log line\n" * 2000},
    ]


def _session():
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "start"}]
    msgs += _skill_view("s1", "sheets", SHEET_BODY) + _skill_view("s2", "pdf", PDF_BODY)
    for n in range(12):
        msgs += _tool_round(f"r{n}", n)
    return msgs + [{"role": "user", "content": "go on"}, {"role": "assistant", "content": "ok"}]


def _body(msgs, call_id):
    row = next(m for m in msgs if m.get("tool_call_id") == call_id)
    try:
        return json.loads(row["content"]).get("content") or ""
    except ValueError:
        return ""


def _prune(keep_chars):
    c = _compressor(proactive_prune_tokens=1, proactive_prune_min_result_chars=1000, keep_last_skill_chars=keep_chars)
    out, count = c.prune_tool_results_only(_session(), current_tokens=None)
    assert count > 0
    return out


def test_prune_spares_the_skill_compaction_keeps():
    out = _prune(20_000)
    assert _body(out, "s2") == PDF_BODY
    assert _body(out, "s1") != SHEET_BODY  # only the newest skill is spared
    assert "log line" not in next(m for m in out if m.get("tool_call_id") == "r0")["content"]  # others still pruned


def test_without_the_key_or_over_the_cap_the_prune_is_unchanged():
    assert _body(_prune(0), "s2") != PDF_BODY
    assert _body(_prune(len(PDF_BODY) - 1), "s2") != PDF_BODY


def test_keepable_newest_skill():
    msgs = _session()
    assert keepable_newest_skill(msgs, 20_000) == "pdf"
    assert keepable_newest_skill(msgs, 0) is None
    assert keepable_newest_skill(msgs, 10) is None
    assert keepable_newest_skill([{"role": "user", "content": "hi"}], 20_000) is None

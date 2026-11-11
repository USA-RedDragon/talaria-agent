"""``compression.keep_last_skill_chars``: the handoff keeps the most recently loaded skill's body.

Without it, a skill loaded early in a session sits outside the just-loaded window
(``_SKILL_PRUNE_RECENT_WINDOW``) and the protected tail, so compaction replaces its body with a
``[SKILL_PRUNED]`` marker and the model reloads the whole skill on the next turn.
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from agent.compaction_skill_pin import ACTIVE_SKILL_HEADING, active_skills, active_skills_as_markers
from agent.context_compressor import SUMMARY_PREFIX, ContextCompressor, _skill_pruned_marker
from agent.context_compressor_tail import SKILL_SAFETY_RULE
from agent.skill_commands import _build_skill_message, skill_invocation_body
from hermes_cli.config_defaults import DEFAULT_CONFIG

PDF_BODY = "# pdf\nRULE: cite page numbers.\n" + "pdf skill prose. " * 200
SHEET_BODY = "# sheets\nRULE: freeze the header row.\n" + "sheet skill prose. " * 100


def _compressor(**overrides):
    kwargs = dict(model="test/model", quiet_mode=True, protect_first_n=1, protect_last_n=2)
    kwargs.update(overrides)
    with patch("agent.context_compressor.get_model_context_length", return_value=100_000):
        return ContextCompressor(**kwargs)


def _skill_view(call_id, name, body, file_path=None):
    args = {"name": name, **({"file_path": file_path} if file_path else {})}
    return [
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": call_id, "type": "function", "function": {"name": "skill_view", "arguments": json.dumps(args)},
        }]},
        {"role": "tool", "tool_call_id": call_id,
         "content": json.dumps({"success": True, "name": name, "content": body})},
    ]


def _chatter(n):
    return [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i} " + "w" * 300}
        for i in range(n)
    ]


def _ask(text):
    return [{"role": "user", "content": text}, {"role": "assistant", "content": "ok"}]


def _compress(c, msgs, summary="## Goal\nWork on the report."):
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = summary
    with (
        patch.object(c, "_find_tail_cut_by_tokens", return_value=len(msgs) - 2),
        patch("agent.context_compressor.call_llm", return_value=response),
    ):
        return c.compress(msgs, force=True)


def _handoff(result):
    return next(m["content"] for m in result if ContextCompressor.classify_summary_content(m.get("content")))


def _early_skill_transcript(body=PDF_BODY):
    return (
        [{"role": "system", "content": "System prompt"}, {"role": "user", "content": "Build the PDF report"}]
        + _skill_view("call_pdf", "pdf", body)
        + _chatter(12)
        + [{"role": "user", "content": "latest ask"}, {"role": "assistant", "content": "ack"}]
    )


def test_off_by_default_an_early_skill_becomes_a_reload_marker():
    assert DEFAULT_CONFIG["compression"]["keep_last_skill_chars"] == 0
    c = _compressor()
    assert c.keep_last_skill_chars == 0
    handoff = _handoff(_compress(c, _early_skill_transcript()))
    assert _skill_pruned_marker("pdf") in handoff
    assert "RULE: cite page numbers." not in handoff
    assert ACTIVE_SKILL_HEADING not in handoff


def test_early_skill_body_rides_the_handoff_without_its_marker():
    c = _compressor(keep_last_skill_chars=8_000)
    result = _compress(c, _early_skill_transcript())
    handoff = _handoff(result)
    assert active_skills(handoff) == [("pdf", PDF_BODY)]
    assert _skill_pruned_marker("pdf") not in "\n".join(str(m.get("content")) for m in result)
    assert "## Pruned Skills" not in handoff and SKILL_SAFETY_RULE not in handoff
    # The iterative-summary base never carries the body: the next summarizer call would pay for it.
    assert "RULE: cite page numbers." not in c._previous_summary


def test_body_over_the_cap_keeps_the_marker():
    c = _compressor(keep_last_skill_chars=len(PDF_BODY) - 1)
    handoff = _handoff(_compress(c, _early_skill_transcript()))
    assert _skill_pruned_marker("pdf") in handoff
    assert active_skills(handoff) == []


def test_only_the_newest_skill_is_kept():
    msgs = _early_skill_transcript()
    msgs[4:4] = _skill_view("call_sheets", "sheets", SHEET_BODY)
    c = _compressor(keep_last_skill_chars=8_000)
    handoff = _handoff(_compress(c, msgs))
    assert active_skills(handoff) == [("sheets", SHEET_BODY)]
    assert _skill_pruned_marker("pdf") in handoff
    assert _skill_pruned_marker("sheets") not in handoff


def test_kept_skill_view_body_lists_its_linked_files():
    msgs = _early_skill_transcript()
    payload = json.loads(msgs[3]["content"])
    payload["linked_files"] = {"references": ["references/api.md"], "scripts": ["scripts/build.py"]}
    msgs[3]["content"] = json.dumps(payload)
    [(name, body)] = active_skills(_handoff(_compress(_compressor(keep_last_skill_chars=8_000), msgs)))
    assert name == "pdf" and body.startswith(PDF_BODY)
    assert body.endswith("file_path=...): references/api.md, scripts/build.py]")


def test_supporting_files_and_repeat_view_stubs_are_not_skill_loads():
    msgs = _early_skill_transcript()
    dedup = _skill_view("call_again", "pdf", "")
    dedup[1]["content"] = json.dumps({"success": True, "status": "unchanged", "name": "pdf", "dedup": True})
    msgs[4:4] = _skill_view("call_ref", "pdf", "reference text", file_path="references/api.md") + dedup
    c = _compressor(keep_last_skill_chars=8_000)
    assert active_skills(_handoff(_compress(c, msgs))) == [("pdf", PDF_BODY)]


def test_slash_skill_turn_keeps_the_body_but_not_the_typed_instruction():
    note = ('[IMPORTANT: The user has invoked the "pdf" skill, indicating they want '
            "you to follow its instructions. The full skill content is loaded below.]")
    invocation = _build_skill_message({"name": "pdf", "content": PDF_BODY}, Path("/skills/pdf"), note,
                                      user_instruction="remember PLUM-77")
    body = skill_invocation_body(invocation)
    assert body.startswith(PDF_BODY.strip()) and "PLUM-77" not in body and note not in body
    msgs = _early_skill_transcript()
    msgs[2:4] = [{"role": "assistant", "content": "ok"}, {"role": "user", "content": invocation},
                 {"role": "assistant", "content": "loaded"}]
    handoff = _handoff(_compress(_compressor(keep_last_skill_chars=8_000), msgs))
    assert active_skills(handoff) == [("pdf", body)]
    assert _skill_pruned_marker("pdf") not in handoff
    assert "/pdf remember PLUM-77" in handoff
    # The same turn in the protected head still holds the body: nothing is copied and no marker is added.
    head = [msgs[0], msgs[3], *_chatter(13)[1:], *_ask("latest ask")]
    handoff = _handoff(_compress(_compressor(keep_last_skill_chars=8_000), head))
    assert active_skills(handoff) == [] and _skill_pruned_marker("pdf") not in handoff


def test_body_still_in_the_kept_tail_is_not_copied():
    msgs = _early_skill_transcript()[:-2] + _skill_view("call_late", "pdf", PDF_BODY) + [
        {"role": "user", "content": "latest ask"}]
    c = _compressor(keep_last_skill_chars=8_000)
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = "## Goal\nWork."
    with (
        patch.object(c, "_find_tail_cut_by_tokens", return_value=len(msgs) - 3),
        patch("agent.context_compressor.call_llm", return_value=response),
    ):
        handoff = _handoff(c.compress(msgs, force=True))
    assert active_skills(handoff) == []
    assert _skill_pruned_marker("pdf") not in handoff


def test_kept_skill_survives_the_next_compaction_until_a_newer_skill_loads():
    c = _compressor(keep_last_skill_chars=8_000)
    first = _compress(c, _early_skill_transcript())
    second = _compress(c, first + _chatter(12) + _ask("next ask"))
    assert active_skills(_handoff(second)) == [("pdf", PDF_BODY)]
    third = _compress(c, second + _skill_view("call_sheets", "sheets", SHEET_BODY) + _chatter(12) + _ask("third ask"))
    handoff = _handoff(third)
    assert active_skills(handoff) == [("sheets", SHEET_BODY)]
    assert _skill_pruned_marker("pdf") in handoff


def test_turning_the_key_off_restores_the_marker():
    c = _compressor(keep_last_skill_chars=8_000)
    first = _compress(c, _early_skill_transcript())
    c.keep_last_skill_chars = 0
    handoff = _handoff(_compress(c, first + _chatter(12) + _ask("next")))
    assert active_skills(handoff) == []
    assert _skill_pruned_marker("pdf") in handoff


def test_rehydrated_previous_summary_and_salvage_carry_a_marker_not_the_body():
    from agent.context_compressor import _SUMMARY_END_MARKER, COMPRESSED_SUMMARY_METADATA_KEY, salvage_grown_transcript
    from agent.compaction_skill_pin import active_skill_block

    handoff = SUMMARY_PREFIX + "\n\n## Goal\nOld work." + active_skill_block("pdf", PDF_BODY)
    assert active_skills_as_markers(handoff).endswith(_skill_pruned_marker("pdf"))
    # A restarted process rebuilds the summarizer's previous-summary input from the handoff row.
    c = _compressor()
    msgs = [{"role": "system", "content": "System prompt"}, {"role": "user", "content": handoff}] + _chatter(8)
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = "## Goal\nWork."
    with (
        patch.object(c, "_find_tail_cut_by_tokens", return_value=len(msgs) - 2),
        patch("agent.context_compressor.call_llm", return_value=response) as call,
    ):
        c.compress(msgs, force=True)
    prompt = json.dumps(call.call_args.kwargs.get("messages") or call.call_args.args)
    assert "RULE: cite page numbers." not in prompt
    assert "reload with skill_view(name='pdf')" in prompt
    # The salvage cap cuts a long handoff from the end; it must not leave half a skill body behind.
    original = msgs + [{"role": "tool", "tool_call_id": "x", "content": "z" * 200_000}]
    long_handoff = SUMMARY_PREFIX + "\n\n## Goal\nOld work." + active_skill_block("pdf", PDF_BODY * 3)
    carrier = {"role": "user", "content": f"{long_handoff}\n\n{_SUMMARY_END_MARKER}",
               COMPRESSED_SUMMARY_METADATA_KEY: True}
    candidate = [msgs[0], carrier, {"role": "user", "content": "latest"}]
    salvaged = salvage_grown_transcript(original, candidate)
    assert salvaged and "RULE: cite page numbers." not in salvaged[1]["content"]
    assert _skill_pruned_marker("pdf") in salvaged[1]["content"]


def test_head_stub_does_not_ask_to_reload_a_body_the_head_still_holds():
    """First compaction protects the head: a /skill turn keeps its body there while the skill_view right after
    it is demoted to a stub whose marker asked for a needless reload of the same body."""
    note = ('[IMPORTANT: The user has invoked the "pdf" skill, indicating they want '
            "you to follow its instructions. The full skill content is loaded below.]")
    big = PDF_BODY * 20
    invocation = _build_skill_message({"name": "pdf", "content": big}, Path("/skills/pdf"), note, user_instruction="go")
    msgs = (
        [{"role": "system", "content": "System prompt"}, {"role": "user", "content": invocation}]
        + _skill_view("call_pdf", "pdf", big) + _chatter(13)[1:]
        + [{"role": "user", "content": "latest ask"}, {"role": "assistant", "content": "ack"}]
    )
    off = "\n".join(str(m.get("content")) for m in _compress(_compressor(protect_first_n=3), msgs))
    assert _skill_pruned_marker("pdf") in off

    c = _compressor(protect_first_n=3, keep_last_skill_chars=1_000)
    result = _compress(c, msgs)
    texts = "\n".join(str(m.get("content")) for m in result)
    assert "[SKILL_PRUNED:" not in texts and SKILL_SAFETY_RULE not in texts
    assert texts.count("RULE: cite page numbers.") == 20 and active_skills(texts) == []
    assert "[SKILL_KEPT: the body of 'pdf' is still in context]" in result[3]["content"]

    # Turned off, the next compaction folds the head away and lists the skill for reload again.
    c.keep_last_skill_chars = 0
    handoff = _handoff(_compress(c, result + _chatter(12) + _ask("next")))
    assert _skill_pruned_marker("pdf") in handoff

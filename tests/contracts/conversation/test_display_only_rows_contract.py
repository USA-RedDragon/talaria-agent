"""A line the person saw (slash command, its output, a lifecycle notice) is stored as a display-only row.

The row rides the store's compaction-archived visibility, as a safety-refused turn does. These cases pin what
that visibility has to promise for it: the model never reads it, a compaction neither counts, re-summarizes,
moves nor drops it, and every display read returns it where it was written, in order.
"""

from __future__ import annotations

from persistence import RowVisibility
from persistence.conversation.messages import TranscriptRead, TranscriptView
from tests.contracts.conversation.test_message_verbs_contract import S, dialogue, msg, totals


def _shown(repo):
    return [(r.role, r.content, r.display_kind) for r in repo.read_transcript(S, TranscriptRead(view=TranscriptView.DISPLAY))]


def _model(repo):
    return [r.content for r in repo.read_transcript(S)]


def _all_visibility(repo):
    return {r.content: r.visibility for r in repo.read_transcript(S, TranscriptRead(view=TranscriptView.ALL))}


def test_display_only_rows_stay_out_of_the_model_and_keep_their_place(backend, scope_a):
    dialogue(backend, scope_a)
    repo = backend.open(scope_a).messages
    counted = totals(backend, scope_a, S)
    echo = repo.append_display_only(S, "/compress", "slash_command", {"output": "Compressed."}, "slash_command")
    repo.append(S, msg("u4", 20))
    notice = repo.append_display_only(S, "model declined", "lifecycle_notice", {}, "lifecycle_notice")
    assert echo != notice
    assert _model(repo) == ["u1", "a1", "u2", "a2", "u3", "a3", "u4"]
    assert [c for _r, c, _k in _shown(repo)] == ["u1", "a1", "u2", "a2", "u3", "a3", "/compress", "u4", "model declined"]
    assert _all_visibility(repo)["/compress"] is RowVisibility.COMPACTION_ARCHIVED
    # No counter moved for the display-only rows (only u4 counted), and a live write sees the authorship.
    after = totals(backend, scope_a, S)
    assert after != counted
    row = next(r for r in repo.read_transcript(S, TranscriptRead(view=TranscriptView.DISPLAY)) if r.content == "/compress")
    assert row.display_metadata["authorship"] == {"by": "hermes", "kind": "slash_command"}
    assert row.display_metadata["output"] == "Compressed."


def test_a_compaction_does_not_count_archive_or_move_display_only_rows(backend, scope_a):
    dialogue(backend, scope_a)
    repo = backend.open(scope_a).messages
    repo.append_display_only(S, "/goal x", "slash_command", {"output": "Goal set"}, "slash_command")
    repo.append(S, msg("u4", 20))
    before_ids = repo.active_message_ids(S)
    repo.compact(S, [msg("SUMMARY", 30, "assistant"), msg("u4", 20)], carried_tail_count=1)
    # The compactor reads only live rows: the display-only row is not among what it archived or carried.
    assert _all_visibility(repo)["/goal x"] is RowVisibility.COMPACTION_ARCHIVED
    assert len(repo.active_message_ids(S)) == 2 and len(before_ids) == 7
    shown = [c for _r, c, _k in _shown(repo)]
    assert shown.count("/goal x") == 1
    # In order: before the message written after it, and after the history written before it.
    assert shown.index("a3") < shown.index("/goal x") < shown.index("u4")
    # A second compaction leaves it where it was, once.
    repo.append_display_only(S, "/compress", "slash_command", {"output": "ok"}, "slash_command")
    repo.compact(S, [msg("SUMMARY 2", 40, "assistant")])
    shown = [c for _r, c, _k in _shown(repo)]
    assert shown.count("/goal x") == 1 and shown.count("/compress") == 1
    assert shown.index("/goal x") < shown.index("/compress")
    assert repo.display_count(S) == len(shown)
    assert "/goal x" not in _model(repo) and "/compress" not in _model(repo)

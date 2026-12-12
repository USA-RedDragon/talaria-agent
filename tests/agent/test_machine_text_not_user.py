"""Harness text is never the user's words: not in the compaction summary's "All User Messages", not for the
standing-rules extractor, not in the decision ledger. Each kind of row Hermes wrote into the user role is fed
both stamped (authorship by its producer) and unstamped (a row stored before authorship existed)."""
from __future__ import annotations

import json

import pytest

from agent import authorship as A
from agent import compaction_structured as cs
from agent import decision_ledger as dl
from agent import rule_extractor as rx
from agent.prompt_builder import combined_steer_text, steer_user_row, steer_user_rows, steer_parts_metadata
from tools import created_paths as cp

REAL = "please make the extractor read authorship"
GATE = cp.notice_text([{"path": "/home/u/scratch", "size": 10, "time": 1.0, "by": "me", "tool": "terminal"}], "me")
TIDY_TEXT = "\n".join([cp.REVIEW_TITLE, "", "The user asked you to review everything your agents created that "
                       "still exists. Do only this: no other work."])
ROUTES_NOTE = ("[Subagents in this chat (this replaces any earlier subagent note): auto. Pick each subagent's "
               "`option`: haiku for volume work, sonnet for normal work, opus or fable only for hard judgment or "
               "after a cheaper route failed.]")
WAIT_NOTE = ("[Waiting: to wait for something slow, start it with terminal(background=true), then call "
             "process_manage(action='wait', session_id=..., timeout=...). Repeat the wait if it times out.]")
PARTS = [("t1", "first thing I said", A.typed(), {"at": 1_700_000_000.0}),
         ("t2", "and a second thing", A.typed(), {"at": 1_700_000_005.0})]


def _hermes(content, kind):
    return A.user_row(content, A.injected(kind))


def _legacy(content):
    return {"role": "user", "content": content}


def _combined():
    row = steer_user_row(combined_steer_text(PARTS), A.typed("first thing I said\nand a second thing"))
    row["display_metadata"] = {**row["display_metadata"], "steer_parts": steer_parts_metadata(PARTS)}
    return row


def _harness_rows():
    return [
        _hermes(GATE, A.LEFTOVERS_GATE), _legacy(GATE),
        _hermes(TIDY_TEXT, A.LEFTOVERS_REVIEW), _legacy(TIDY_TEXT),
        _hermes(ROUTES_NOTE, A.NOTE),
    ]


def _all_text(out) -> str:
    return json.dumps(out, ensure_ascii=False)


def test_summary_user_list_has_no_harness_text():
    turns = [A.user_row(REAL, A.typed()), *_harness_rows(), {"role": "assistant", "content": "ok"}]
    section = cs.user_messages_section("", turns)
    assert REAL in section
    for needle in ("Before you report done", "Tidy up your leftovers", "Files this agent created",
                   "Pick each subagent"):
        assert needle not in section, needle


def test_summary_splits_a_combined_steer_into_the_users_messages():
    section = cs.user_messages_section("", [_combined()])
    assert "since your last step" not in section and "Message 1 of 2" not in section
    assert '- "first thing I said"' in section and '- "and a second thing"' in section


def test_summary_splits_an_unstamped_combined_steer_by_text():
    row = _legacy(steer_user_row(combined_steer_text(PARTS))["content"])
    section = cs.user_messages_section("", [row])
    assert "since your last step" not in section
    assert '- "first thing I said"' in section and '- "and a second thing"' in section


@pytest.mark.parametrize("stamped", [True, False])
def test_a_routes_note_after_the_users_words_is_not_theirs(stamped):
    content = f"{REAL}\n\n{ROUTES_NOTE}\n\n{WAIT_NOTE}"
    row = A.user_row(content, A.typed()) if stamped else _legacy(content)
    assert "Pick each subagent" not in cs.user_messages_section("", [row])
    from agent.conversation_compression_scaffolding import typed_user_words
    assert typed_user_words(row) == REAL


def test_extractor_sources_exclude_harness_text():
    messages = [A.user_row(REAL, A.typed()), *_harness_rows(), A.user_row(f"{REAL} too\n\n{ROUTES_NOTE}", A.typed()),
                _combined()]
    sources = [w for w, _ in rx._user_messages(messages)]
    assert sources[0] == REAL and sources[1] == f"{REAL} too"
    assert "first thing I said\n\nand a second thing" in sources
    blob = _all_text(sources)
    for needle in ("Before you report done", "Tidy up your leftovers", "Files this agent created",
                   "Pick each subagent", "since your last step"):
        assert needle not in blob, needle


def test_a_quote_of_harness_text_is_refused_by_the_extractor():
    sources = [w for w, _ in rx._user_messages([A.user_row(REAL, A.typed()), *_harness_rows()])]
    raw = {"items": [{"kind": "rule", "quote": "Before you report done, decide each item below:"},
                     {"kind": "rule", "quote": "Pick each subagent's `option`: haiku for volume work"}]}
    assert rx.check(raw, sources, set()) == []


def test_ledger_takes_no_entry_from_harness_text():
    messages = [A.user_row(REAL, A.typed()), *_harness_rows()]
    ledger = dl.current(messages)
    blob = _all_text([e.text for e in ledger.entries])
    for needle in ("Before you report done", "Keep what is the work product", "An item marked kept",
                   "Pick each subagent"):
        assert needle not in blob, needle


def test_the_producers_stamp_hermes():
    from agent.authorship import authorship_of
    assert cp.review_request.__doc__ and "LEFTOVERS_REVIEW" in cp.review_request.__code__.co_names
    row = _hermes(GATE, A.LEFTOVERS_GATE)
    assert authorship_of(row) == {"by": "hermes", "kind": "leftovers_gate"}
    assert authorship_of(steer_user_rows.__globals__["steer_user_row"]("x", A.injected(A.NOTE))) == {
        "by": "hermes", "kind": "note"}


def test_extractor_never_keeps_or_merges_an_exact_harness_sentence(tmp_path, monkeypatch):
    from agent.harness_text import HARNESS_QUOTES
    monkeypatch.setattr(dl, "archive_dir", lambda: tmp_path)
    for quote in HARNESS_QUOTES:
        assert rx.check({"items": [{"kind": "rule", "quote": quote}]}, [quote + " and more words"], set()) == []
    rx._append("s1", [{"kind": "rule", "quote": HARNESS_QUOTES[0], "id": "Xharness"}])
    assert rx.merge(dl.Ledger(), "s1").entries == []


def test_cleanup_script_lists_only_exact_harness_entries(tmp_path, capsys):
    from agent.harness_text import HARNESS_QUOTES
    ledger = dl.Ledger([
        dl.Entry("L111111", "USER", HARNESS_QUOTES[0], "", {}),
        dl.Entry("L222222", "USER", HARNESS_QUOTES[0] + " now", "", {}),  # not exact: kept
        dl.Entry("L333333", "AGENT", HARNESS_QUOTES[1], "", {}),  # the agent's own: kept
        dl.Entry("L444444", "USER", "do not use /tmp", "", {}),
    ])
    path = tmp_path / "ledger.md"
    path.write_text(dl.render(ledger), encoding="utf-8")
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "close_harness", A.__file__.replace("agent/authorship.py", "scripts/close_harness_ledger_entries.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "would close L111111:" in out and "L222222" not in out and "L333333" not in out and "L444444" not in out

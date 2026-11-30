"""Rules the extractor and the ledger lost or invented in a long, busy chat (sanitized).

A loaded skill's body was pinned as the user's own rule; rules said in anger were dropped with the anger;
and the background extraction was cancelled by every new turn, so in a busy chat it never finished.
"""

import json
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import decision_ledger as dl
from agent import pinned_rules as pr
from agent import rule_extractor as rx

CFG = {
    "compression": {"rule_extractor_routes": ["haiku"]},
    "delegation": {"backends": {"model_map": {"options": [
        {"name": "haiku", "description": "fast", "provider": "anthropic", "model": "claude-haiku"}]}}},
}
SKILL_BODY = ("# Debugging\n\n**Core principle:** ALWAYS find root cause before attempting fixes. "
              "Symptom fixes are failure.\n\nNever skip the measurement step.")
SKILL_TURN = ('[IMPORTANT: The user has invoked the "systematic-debugging" skill, indicating they want you to '
              "follow its instructions. The full skill content is loaded below.]\n\n" + SKILL_BODY +
              "\n\nThe user has provided the following instruction alongside the skill invocation: "
              "find out why the frame time regressed")
AUTO_LOAD_TURN = ('[IMPORTANT: The "systematic-debugging" skill is auto-loaded. Follow its instructions for this '
                  "session.]\n\n" + SKILL_BODY + "\n\n[Skill directory: /skills/systematic-debugging]\n"
                  "Resolve any relative paths in this skill (e.g. `scripts/foo.js`, `templates/config.yaml`) "
                  "against that directory, then run them with the terminal tool using the absolute path.\n\n"
                  "hello")
ANGRY_RULES = [
    "This is useless. Fixes should not be settings",
    "ok, stop delegating. Time to do the work yourself",
    "I'm tired of this. Delegating work to me is not appropriate. YOU ARE TASKED WITH ENSURING CONVERGENCE",
    "NO DELAY, NO BULLSHIT, JUST PATCHES AND FRAME NUMBERS. NO MEASUREMENTS",
]


@pytest.fixture(autouse=True)
def _archive(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "archive_dir", lambda: tmp_path)
    rx._RUNS.clear()
    yield
    rx._RUNS.clear()


def _msgs(*user_rows):
    out = [{"role": "system", "content": "sys"}]
    for row in user_rows:
        out += [row if isinstance(row, dict) else {"role": "user", "content": row}, {"role": "assistant", "content": "ok"}]
    return out


def _texts(ledger):
    return [e.text for e in ledger.entries if e.section == "user"]


@pytest.mark.parametrize("turn", [SKILL_TURN, AUTO_LOAD_TURN])
def test_a_loaded_skills_text_never_becomes_a_user_rule(turn):
    ledger = dl.current(_msgs(turn))
    assert not any("root cause" in t or "measurement" in t for t in _texts(ledger))
    assert not pr.pinned_entries(ledger)
    shown = [w for w, _ in rx._user_messages(_msgs(turn))]
    assert not any("root cause" in w for w in shown)


def test_the_instruction_typed_with_a_skill_still_reaches_the_extractor():
    shown = [w for w, _ in rx._user_messages(_msgs(SKILL_TURN))]
    assert shown == ["find out why the frame time regressed"]


def test_rows_hermes_wrote_never_count_and_typed_text_wins():
    hermes_row = {"role": "user", "content": "Never push to main.",
                  "display_metadata": {"authorship": {"by": "hermes", "kind": "skill"}}}
    typed = {"role": "user", "content": "Fixes should not be settings\n\n[note: 3 files attached]",
             "display_metadata": {"authorship": {"by": "user", "typed_text": "Fixes should not be settings"}}}
    ledger = dl.current(_msgs(hermes_row, typed))
    assert _texts(ledger) == ["Fixes should not be settings"]
    assert [w for w, _ in rx._user_messages(_msgs(hermes_row, typed))] == ["Fixes should not be settings"]


def test_a_carried_entry_holding_skill_text_is_never_pinned(tmp_path):
    skill = tmp_path / "SKILL.md"
    skill.write_text("---\nname: systematic-debugging\n---\n" + SKILL_BODY, encoding="utf-8")
    ledger = dl.Ledger()
    ledger.add(dl.Entry("Lbf57e6", "USER", "**Core principle:** ALWAYS find root cause before attempting fixes.",
                        "", {"keep": "rule", "at": "2026-11-28"}))
    ledger.add(dl.Entry("L000002", "USER", "Fixes should not be settings", "", {"keep": "rule"}))
    with patch("agent.skill_commands.get_skill_commands",
               return_value={"/systematic-debugging": {"skill_md_path": str(skill)}}):
        assert [e.id for e in pr.pinned_entries(ledger)] == ["L000002"]


@pytest.mark.parametrize("said", ANGRY_RULES)
def test_an_angry_rule_is_still_a_rule(said):
    assert dl.keep_reason(said) == "rule"
    ask = MagicMock(return_value=json.dumps({"items": [{"kind": "rule", "quote": said, "scope": "chat"}]}))
    assert [r["quote"] for r in rx.extract("s1", _msgs(said), ask=ask, cfg=CFG)] == [said]


def test_a_rule_wrapped_in_an_insult_keeps_its_rule():
    said = "You're god damn useless... I want concrete verifiable answers not more fucking vibe guesses"
    assert rx.check(json.dumps({"items": [{"kind": "rule", "quote": said}]}), [said], set())


@pytest.mark.parametrize("said", ["you're burning so much trust by the hour", "I don't care, this is garbage",
                                  "UNACCEPTABLE. that's a hack and not a fix", "THIS IS RIDICULOUS"])
def test_a_message_with_no_instruction_is_still_dropped(said):
    assert dl.keep_reason(said) != "rule"
    assert not rx.check(json.dumps({"items": [{"kind": "rule", "quote": said}]}), [said], set())


def test_a_new_turn_does_not_cancel_a_running_extraction():
    started, release, done = threading.Event(), threading.Event(), threading.Event()
    stored = []

    def slow(route, prompt):
        started.set()
        release.wait(5)
        return json.dumps({"items": [{"kind": "rule", "quote": "Fixes should not be settings"}]})

    agent = SimpleNamespace(session_id="busy", skip_background_review=False, _delegate_depth=0)
    with patch.object(rx, "_ask", side_effect=slow), patch.object(rx, "_config", return_value=CFG):
        assert rx.schedule(agent, _msgs("Fixes should not be settings"), on_done=lambda *a: done.set())
        assert started.wait(5)
        rx.yield_to_turn("busy")
        assert rx.schedule(agent, _msgs("Fixes should not be settings", "and the next one"))
        release.set()
        assert done.wait(5)
        rx.wait_idle("busy", 5)
        stored = rx.items("busy")
    assert [r["quote"] for r in stored] == ["Fixes should not be settings"]


def test_messages_from_turns_during_a_run_are_extracted_after_it():
    calls = []
    gate = threading.Event()

    def ask(route, prompt):
        calls.append(prompt)
        if len(calls) == 1:
            gate.wait(5)
        return json.dumps({"items": []})

    agent = SimpleNamespace(session_id="busy2", skip_background_review=False, _delegate_depth=0)
    with patch.object(rx, "_ask", side_effect=ask), patch.object(rx, "_config", return_value=CFG):
        rx.schedule(agent, _msgs("first message"))
        for _ in range(50):
            if calls:
                break
            threading.Event().wait(0.05)
        rx.schedule(agent, _msgs("first message", "second message"))
        gate.set()
        rx.wait_idle("busy2", 5)
    assert len(calls) == 2 and "second message" in calls[1] and "first message" not in calls[1]

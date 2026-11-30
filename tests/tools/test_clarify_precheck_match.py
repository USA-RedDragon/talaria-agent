"""The clarify pre-check matched unrelated old answers (sanitized from a long chat): a question about killing
a stuck profiler and one about disk space both got "No, work around it (shrink the mode's memory first)", and
the question was not asked. Only an exact earlier question holds a new ask; a related answer is a hint."""

import json
from unittest.mock import MagicMock, patch

from agent import decision_ledger as dl
from agent.context_compressor import ContextCompressor
from tools.clarify_tool import PRECHECK_OUTCOME, clarify_tool

OLD_QUESTION = "The emulator runs out of memory in the new mode. Fix the allocator or work around it?"
OLD_ANSWER = "No, work around it (shrink the mode's memory first)"


def _transcript(*entries):
    ledger = dl.Ledger()
    for e in entries:
        ledger.add(e)
    return [{"role": "system", "content": "sys"},
            {"role": "user", "content": ContextCompressor._with_summary_prefix("s") + "\n\n" + dl.render(ledger)},
            {"role": "user", "content": "keep going"}]


def _ask(questions, msgs):
    callback = MagicMock(return_value={"answers": {"q0": "yes"}, "outcome": "submitted"})
    with patch("tools.clarify_tool._precheck_enabled", return_value=True):
        return json.loads(clarify_tool(questions, callback=callback, messages=msgs)), callback


def _clarify_entry(question, answer):
    return dl.Entry(dl.entry_id("clarify", question), "CLARIFY", answer, "", {"answering": question})


def test_an_unrelated_old_answer_never_stops_the_question():
    msgs = _transcript(_clarify_entry(OLD_QUESTION, OLD_ANSWER),
                       dl.Entry("L0000a2", "USER", "Read the GPL notice in the NDS build before shipping.", "",
                                {"keep": "rule"}))
    for q in ({"question": "Can I kill my stuck perf report process (pid 4242)?",
               "choices": ["Yes, kill it", "No, work around it"]},
              {"question": "The disk is at 39 GB free. Clean the build cache or work around it?",
               "choices": ["Clean the cache", "Work around it"]},
              {"question": "The game file is encrypted. Decrypt it with the user's keys?"}):
        result, callback = _ask([q], msgs)
        assert callback.called and result["outcome"] == "submitted"
        assert "prior_user_words" not in result


def test_a_related_answer_is_a_hint_and_the_user_is_still_asked():
    msgs = _transcript(dl.Entry("L0000a3", "USER", "Hold + to skip the cutscene.", "", {"keep": "fact"}))
    result, callback = _ask([{"question": "How do you skip the intro cutscene?"}], msgs)
    assert callback.called and result["outcome"] == "submitted"
    assert any("Hold + to skip the cutscene." in line for line in result["prior_user_words"])


def test_the_same_question_answered_before_returns_the_answer():
    msgs = _transcript(_clarify_entry(OLD_QUESTION, OLD_ANSWER))
    result, callback = _ask([{"question": OLD_QUESTION + " "}], msgs)
    assert not callback.called and result["outcome"] == PRECHECK_OUTCOME
    assert any(OLD_ANSWER in line for line in result["prior_user_words"])

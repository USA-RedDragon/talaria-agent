"""Compaction eval: what a long working session still knows after one or two real compactions.

Jacob's rule: compaction should be rare and seamless. A 1M-window chat on a month-long task kept its task list
and latest numbers through a compaction but lost its ordered plan's current step and gates, the tool it had
built for a rule, and its open audit items, and then skipped step 1 of its own plan. Each synthetic session
(tests/agent/compaction_eval/sessions.py, 200K to 900K tokens) is compacted by the real compaction path with
the production settings, and every planted fact is looked up in the request the next turn sends.

Two summarizers stand in for the model (see harness.py): ``floor`` writes valid headings and nothing else, so
whatever survives it is carried by code; ``recorded`` replays what the real summary model wrote for the same
session. Both must keep every fact.
"""

from __future__ import annotations

import re

import pytest

from tests.agent.compaction_eval.harness import RECORDINGS, run
from tests.agent.compaction_eval.sessions import SESSIONS



@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    return tmp_path


def _report(result):
    print(result.line())
    for call in result.summary_calls:
        print("   ", call)


@pytest.mark.parametrize("name", sorted(SESSIONS))
@pytest.mark.parametrize("path", ["agent", "gateway"])
def test_code_carries_every_fact_whatever_the_summary_says(name, path, home):
    result = run(name, "floor", home, path=path)
    _report(result)
    assert not result.lost(), f"{name} via {path}: lost {result.lost()} ({result.line()})"
    assert not result.authorship_violations, result.authorship_violations
    assert not result.resent, result.resent
    assert len(set(result.session_ids)) == 1, f"the chat changed its id: {result.session_ids}"

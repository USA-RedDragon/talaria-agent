"""Compaction eval with the real summary model's replies (claude-pool, recorded through a Hermes pod; see
tests/agent/compaction_eval/harness.py): every planted fact survives what the model actually wrote."""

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
def test_the_recorded_summary_model_run_keeps_every_fact(name, home):
    if not (RECORDINGS / name).is_dir():
        pytest.fail(f"no recording for {name}: record it with HERMES_COMPACTION_EVAL_RECORD=<namespace>/<pod> (see harness.py)")
    result = run(name, "recorded", home)
    _report(result)
    assert not result.lost(), f"{name}: lost {result.lost()} ({result.line()})"
    assert not result.authorship_violations, result.authorship_violations
    assert not result.resent, result.resent

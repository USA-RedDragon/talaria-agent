"""Jacob: \"/compress and auto-compaction should be the same code path.\" The same long session compacts to the
same stored transcript whether automatic compaction, the CLI's /compress or the hub's /compress ran it
(agent.compaction_pipeline); only what says when it ran (timestamps, archive file names) may differ."""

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


def _shape(messages):
    """What a compaction produced, without what only says when it ran (timestamps, row ids)."""
    out = []
    for m in messages:
        content = m.get("content")
        text = content if isinstance(content, str) else repr(content)
        text = re.sub(r"(full result|saved to|archived at): \S+", r"\1: <file>", text)
        text = re.sub(r"\d{8}T\d{6}Z", "<time>", text)
        # Each run has its own HERMES_HOME (archive and pruned-output files live under it).
        text = re.sub(r"\S*/home/cache/pruned/", "<home>/cache/pruned/", text)
        text = re.sub(r"\S*/home/(?=\S)", "<home>/", text)
        out.append((m.get("role"), text,
                    tuple((tc["function"]["name"], tc["function"]["arguments"]) for tc in m.get("tool_calls") or []),
                    m.get("tool_call_id")))
    return out


def test_every_entry_point_produces_the_same_compaction(home):
    """Automatic compaction, the CLI's /compress and the hub's /compress are one code path: the same session
    compacts to the same stored transcript through each of them."""
    shapes = {}
    for path in ("agent", "manual", "gateway"):
        sub = home / path
        sub.mkdir()
        result = run("ops-262k", "floor", sub, path=path)
        assert not result.lost(), (path, result.lost())
        shapes[path] = _shape(result.stored)
    for path in ("manual", "gateway"):
        diff = [(i, a, b) for i, (a, b) in enumerate(zip(shapes["agent"], shapes[path])) if a != b]
        assert len(shapes[path]) == len(shapes["agent"]) and not diff, (path, len(shapes[path]),
                                                                         len(shapes["agent"]), diff[:2])

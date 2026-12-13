"""Every compaction path keeps the chat's ONE permanent id.

A long chat once got a new internal id when it compacted; in-place compaction (``compression.in_place``,
always on) exists so a chat never does. Each entry point below compacts a chat with a real AIAgent over a
real sqlite store (the summarizer mocked at its model boundary) and then checks every place an id is
visible: the agent's ``session_id``, the ``sessions`` rows (no new row), the compression lineage (root and
tip, which the gateway admission identity and the hub listing project), and the transcript (one summary row
per compaction, the last user message kept). Synthetic data only.
"""

from __future__ import annotations

import json
import time
from unittest.mock import patch

import pytest

from agent import decision_ledger as dl
from agent.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY
from tests.agent import test_seamless_compaction as sc
from tests.fixtures.legacy_seed import append_message, create_session, owner_store
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import conversation, session_row, transcript_rows

SID = sc.SID
LAST_USER = "continue (23)"


@pytest.fixture
def summarizer():
    with patch("agent.context_compressor.call_llm", return_value=sc._summary_response()) as llm:
        yield llm


@pytest.fixture
def window():
    with patch("agent.context_compressor.get_model_context_length", return_value=200_000), \
         patch("agent.model_metadata.get_model_context_length", return_value=200_000):
        yield


@pytest.fixture
def db(tmp_path):
    database = owner_store(tmp_path)
    create_session(database, SID, "cli", model="test/model")
    yield database
    database.close()


@pytest.fixture(autouse=True)
def _archive(tmp_path):
    with patch.object(dl, "archive_dir", return_value=tmp_path / "ledger-archive"):
        yield


def _session_ids(db):
    with raw_holder(db)._read_ctx() as conn:
        return sorted(r[0] for r in conn.execute("SELECT id FROM sessions").fetchall())


def _hub_ids(db):
    """The ids the hub's chat list shows: each listed row projected onto its lineage root."""
    rows = db.lineage.lineage(SID)
    return {rows[0] if rows else SID}


def _seed(db, messages):
    for m in messages:
        append_message(db, SID, m["role"], m.get("content"), tool_calls=m.get("tool_calls"),
                       tool_call_id=m.get("tool_call_id"),
                       display_metadata={"authorship": {"by": "user"}} if m["role"] == "user" else None)


def _stored_summaries(db):
    """Active summary rows in the stored transcript (what a resumed chat replays)."""
    return [r for r in transcript_rows(db, SID) if r.get(COMPRESSED_SUMMARY_METADATA_KEY) and r.get("active", 1)]


# --------------------------------------------------------------------------- entry points
#
# Each returns the agent that compacted (None for the gateway mutation, which has no agent) after the
# compaction is committed to the store.


def _auto(db):
    agent = sc._agent(db)
    _seed(db, sc._long_task())
    agent._compress_context(conversation(db, SID), None, approx_tokens=150_000, task_id="t")
    return agent


def _manual(db):
    from agent.conversation_compression_manual import CompressRequest, compress_now

    agent = sc._agent(db)
    _seed(db, sc._long_task())
    compress_now(agent, conversation(db, SID), CompressRequest(), task_id="t")
    return agent


def _hygiene(db):
    from gateway.run import _seed_hygiene_system_prompt

    agent = sc._agent(db, enabled_toolsets=["memory"])
    _seed_hygiene_system_prompt(agent, {"system_prompt": "You are Hermes.\n\nstored prompt"})
    _seed(db, sc._long_task())
    agent._compress_context(conversation(db, SID), "", approx_tokens=150_000, task_id="t",
                            trigger="gateway_hygiene")
    return agent


def _prepared(db):
    from agent import prepared_compaction as pc

    agent = sc._agent(db, config={"compression": {**sc.COMPRESSION, "prepare_ahead": True}})
    _seed(db, sc._long_task())
    messages = conversation(db, SID)
    cc = agent.context_compressor
    cc.last_prompt_tokens = cc.threshold_tokens - 1
    thread = pc.maybe_prepare(agent, messages, origin="tool-batch")
    assert thread is not None
    thread.join(10.0)
    assert cc.prepared_compaction._entry is not None
    agent._compress_context(messages, None, approx_tokens=cc.threshold_tokens + 1, task_id="t")
    return agent


def _idle(db):
    """Turn-start idle compaction: the chat sat idle past ``idle_compact_after_seconds``."""
    from agent.turn_context_compaction import CompactionOutcome, _idle_compaction

    agent = sc._agent(db, config={"compression": {**sc.COMPRESSION, "idle_compact_after_seconds": 60}})
    stale = time.time() - 3600
    _seed(db, [{**m, "timestamp": stale} for m in sc._long_task()])
    messages = conversation(db, SID)
    for m in messages:
        m["timestamp"] = stale
    out = CompactionOutcome(messages=messages, active_system_prompt=None, conversation_history=list(messages),
                            current_turn_user_idx=len(messages) - 1)
    with patch("agent.turn_context_compaction.idle_compaction_admission",
               return_value=type("A", (), {"tokens": 150_000, "floor_tokens": 40_000,
                                           "last_compaction_tokens": 0})()):
        _idle_compaction(agent, out, None, LAST_USER, "t")
    assert out.messages is not messages, "idle compaction did not run"
    return agent


def _gateway_mutation(db):
    """The hub's ``session.mutate compress``: prepare off the transaction, then commit inside it."""
    prepared = sc._prepare_gateway_compress(db, sc._long_task())
    sc._commit_gateway_compress(db, prepared)
    return None


ENTRIES = [_auto, _manual, _hygiene, _prepared, _idle, _gateway_mutation]
IDS = ["auto", "manual", "gateway-hygiene", "prepared", "idle", "gateway-mutation"]


def _assert_one_id(db, agent, compactions=1):
    if agent is not None:
        assert agent.session_id == SID
    assert _session_ids(db) == [SID], _session_ids(db)
    assert session_row(db, SID) is not None and session_row(db, SID).get("ended_at") in (None, 0)
    assert db.lineage.tip(SID) == SID
    assert tuple(db.lineage.lineage(SID)) in ((), (SID,)), db.lineage.lineage(SID)
    assert _hub_ids(db) == {SID}
    summaries = _stored_summaries(db)
    assert len(summaries) == 1, [str(s.get("content"))[:60] for s in summaries]
    assert LAST_USER in json.dumps(conversation(db, SID))


@pytest.mark.parametrize("entry", ENTRIES, ids=IDS)
def test_compaction_keeps_the_chats_one_id(entry, db, summarizer, window):
    assert _session_ids(db) == [SID]
    agent = entry(db)
    assert summarizer.called
    _assert_one_id(db, agent)


def test_positive_control_a_rotating_compaction_is_caught(db, summarizer, window):
    """The checks above can go red: the legacy rotation (a new id per compaction) fails them."""
    agent = sc._agent(db)
    agent.compression_in_place = False
    _seed(db, sc._long_task())
    agent._compress_context(conversation(db, SID), None, approx_tokens=150_000, task_id="t")
    with pytest.raises(AssertionError):
        _assert_one_id(db, agent)


@pytest.mark.parametrize("second", ENTRIES, ids=IDS)
@pytest.mark.parametrize("first", [_auto, _gateway_mutation], ids=["auto", "gateway-mutation"])
def test_two_compactions_in_a_row_keep_the_chats_one_id(first, second, db, summarizer, window):
    agent = first(db)
    if agent is not None:
        agent.context_compressor._summary_failure_cooldown_until = 0.0
    agent = second(db)
    assert summarizer.call_count >= 2
    if agent is not None:
        assert agent.session_id == SID
    assert _session_ids(db) == [SID], _session_ids(db)
    assert db.lineage.tip(SID) == SID
    assert _hub_ids(db) == {SID}
    assert len(_stored_summaries(db)) == 1, "the second summary must replace the first, not stack on it"
    assert LAST_USER in json.dumps(conversation(db, SID))

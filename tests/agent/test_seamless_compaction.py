"""Compaction is seamless on every path: the handoff carries the decision ledger, the files and the skill the
task was using, the system prompt keeps the user's standing rules, and the open todo items ride the next
turn, whichever entry point compacted (auto, manual /compress, TUI hot-reloaded config, gateway hygiene,
the gateway's ``session.mutate compress``, prepared compaction).

Sanitized from a real chat ('relift') whose Hub /compress produced a summary with no ``## Decision Ledger``:
the gateway built its own ContextCompressor and never gave it the ledger, file-restore and skill settings.
The summarizer is mocked at its model boundary; no real model is called.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import decision_ledger as dl
from agent import pinned_rules as pr
from agent.compaction_restore import RESTORED_HEADING
from agent.compaction_skill_pin import ACTIVE_SKILL_HEADING
from agent.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY
from tests.fixtures.storage_read import conversation
from tests.fixtures.legacy_seed import append_message, create_session, get_session, owner_store

GOAL = "The goal for this chat: move the billing exporter onto the queue API, CSV output byte-identical."
RULE = "Never push to main without asking me first."
CORRECTION = "Fixes should not be settings."
SKILL_BODY = "Release steps for the exporter: build, diff the golden CSVs, then tag."
LAST_FILE = "src/exporter/part23.py"
TODOS = [
    {"id": "t1", "content": "Port the exporter to the queue API", "status": "completed"},
    {"id": "t2", "content": "Diff the CSV output against the golden files", "status": "in_progress"},
    {"id": "t3", "content": "Remove the legacy cron exporter", "status": "pending"},
]
OPEN_TODOS = [t["content"] for t in TODOS if t["status"] != "completed"]
COMPRESSION = {
    "decision_ledger_chars": 6000, "pin_user_rules_chars": 8000, "restore_budget_chars": 40000,
    "keep_last_skill_chars": 4000, "protect_first_n": 3, "protect_last_n": 4,
}
CONFIG = {"compression": COMPRESSION}
SID = "20261130_120000_relift"
SUMMARY = "## Active Task\nWork continues on the current step."


def _call(cid, name, args):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def _long_task(rounds=24):
    msgs = [{"role": "user", "content": GOAL, "timestamp": 1795300000.0},
            {"role": "assistant", "content": "On it."}]
    for i in range(rounds):
        if i == 2:
            msgs += [{"role": "user", "content": RULE, "timestamp": 1795300100.0, "_row_id": 5002},
                     {"role": "assistant", "content": "Understood."}]
        if i == 4:
            msgs += [_call("sk", "skill_view", {"name": "exporter-release"}),
                     {"role": "tool", "tool_call_id": "sk", "content": json.dumps(
                         {"success": True, "name": "exporter-release", "content": SKILL_BODY})}]
        path = f"src/exporter/part{i}.py"
        msgs += [_call(f"r{i}", "read_file", {"path": path}),
                 {"role": "tool", "tool_call_id": f"r{i}", "content": json.dumps(
                     {"content": f"1|# part {i}\n" + "\n".join(f"{n}|x = {n}" for n in range(2, 60))})},
                 {"role": "assistant", "content": f"Read part {i}."},
                 {"role": "user", "content": f"continue ({i})"}]
    msgs += [{"role": "assistant", "content": "Adding a setting to toggle the old behaviour."},
             {"role": "user", "content": CORRECTION},
             _call("w1", "terminal", {"command": "pytest -q"}),
             {"role": "tool", "tool_call_id": "w1", "content": "3 passed"},
             {"role": "assistant", "content": "Reworked the fix in code; tests pass."}]
    return msgs


def _summary_response():
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = SUMMARY
    return response


@pytest.fixture
def summarizer():
    with patch("agent.context_compressor.call_llm", return_value=_summary_response()) as llm:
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


def _agent(db, config=CONFIG, **kwargs):
    from run_agent import AIAgent

    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}), \
         patch("hermes_cli.config.load_config_readonly", return_value=json.loads(json.dumps(config))), \
         patch("model_tools.get_tool_definitions", return_value=[]), \
         patch("model_tools.check_toolset_requirements", return_value={}), \
         patch("agent.process_bootstrap.OpenAI"):
        agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
                        quiet_mode=True, persistence=db, session_id=SID, skip_context_files=True,
                        skip_memory=True, **kwargs)
    agent.compression_in_place = True
    return agent


def _store_todos(db, agent=None):
    from tools.todo_durable import transact
    from tools.todo_tool import TodoStore

    store = agent._todo_store if agent is not None else TodoStore()
    transact(db, SID, store, lambda s: s.write(TODOS))


def _summary_text(messages):
    rows = [m for m in messages if m.get(COMPRESSED_SUMMARY_METADATA_KEY)]
    assert len(rows) == 1, [m.get("content", "")[:80] for m in messages]
    content = rows[0]["content"]
    return content if isinstance(content, str) else json.dumps(content)


def _assert_handoff(summary):
    assert dl.LEDGER_HEADING in summary
    assert RULE in summary
    assert RESTORED_HEADING in summary and LAST_FILE in summary
    assert f"{ACTIVE_SKILL_HEADING}: exporter-release" in summary and SKILL_BODY in summary


def _assert_pinned(prompt):
    block = pr.extract(prompt or "")
    assert block.startswith(pr.OPEN) and json.dumps(RULE) in block


# --------------------------------------------------------------------------- (a) every entry point


def _auto(db):
    agent = _agent(db)
    compressed, prompt = agent._compress_context(_long_task(), None, approx_tokens=150_000, task_id="t")
    return compressed, prompt


def _manual(db):
    from agent.conversation_compression_manual import CompressRequest, compress_now

    agent = _agent(db)
    result = compress_now(agent, _long_task(), CompressRequest(), task_id="t")
    return result.after_messages, agent._cached_system_prompt


def _tui_hot_reload(db):
    from tui_gateway.session_compression import _apply_live_compression_config

    agent = _agent(db, config={})
    assert agent.context_compressor.decision_ledger_chars == 0
    _apply_live_compression_config(agent, CONFIG)
    return agent._compress_context(_long_task(), None, approx_tokens=150_000, task_id="t")


def _hygiene(db):
    from gateway.run import _seed_hygiene_system_prompt

    agent = _agent(db, enabled_toolsets=["memory"])
    _seed_hygiene_system_prompt(agent, {"system_prompt": "You are Hermes.\n\nstored prompt"})
    return agent._compress_context(_long_task(), "", approx_tokens=150_000, task_id="t",
                                   trigger="gateway_hygiene")


def _prepared(db):
    from agent import prepared_compaction as pc

    agent = _agent(db, config={"compression": {**COMPRESSION, "prepare_ahead": True}})
    cc = agent.context_compressor
    assert cc.prepared_compaction is not None
    messages = _long_task()
    cc.last_prompt_tokens = cc.threshold_tokens - 1
    thread = pc.maybe_prepare(agent, messages, origin="tool-batch")
    assert thread is not None
    thread.join(10.0)
    assert cc.prepared_compaction._entry is not None
    compressed, prompt = agent._compress_context(messages, None, approx_tokens=cc.threshold_tokens + 1, task_id="t")
    return compressed, prompt


def _gateway_mutation(db):
    prepared = _prepare_gateway_compress(db, _long_task())
    return prepared["messages"], None


@pytest.mark.parametrize("entry", [_auto, _manual, _tui_hot_reload, _hygiene, _prepared, _gateway_mutation],
                         ids=["auto", "manual", "tui-hot-reload", "gateway-hygiene", "prepared", "gateway-mutation"])
def test_every_compaction_path_carries_the_ledger_files_skill_and_rules(entry, db, summarizer, window):
    compressed, prompt = entry(db)
    _assert_handoff(_summary_text(compressed))
    if prompt is not None:
        _assert_pinned(prompt)


# --------------------------------------------------------------------------- the gateway mutation


class _Policy:
    safe_mode = False

    def __init__(self, config):
        self._config = config

    def config(self, authority):
        return self._config


def _authority(db):
    runtime = {"base_url": "https://openrouter.ai/api/v1", "api_key": "test-key", "provider": "openrouter",
               "api_mode": "chat_completions"}
    runner = SimpleNamespace(_resolve_session_agent_runtime=lambda source, session_key: ("test/model", runtime),
                             _cached_agent_for=lambda route: None)
    return SimpleNamespace(persistence=db, runner=runner, profile_id="default")


def _prepare_gateway_compress(db, messages, config=CONFIG):
    from gateway import session_policy
    from gateway.session_mutation_compress import prepare_compress

    for m in messages:
        append_message(db, SID, m["role"], m.get("content"), tool_calls=m.get("tool_calls"),
                          tool_call_id=m.get("tool_call_id"),
                          display_metadata={"authorship": {"by": "user"}} if m["role"] == "user" else None)
    live = SimpleNamespace(source=SimpleNamespace(platform="cli"), route="route-1")
    prepared = {"snapshot": {"receipt": {"policy": {"source": "cli", "model": "test/model", "cwd": None}},
                             "target": SID}}
    with patch.object(session_policy, "restore_policy", return_value=_Policy(json.loads(json.dumps(config)))), \
         patch.object(session_policy, "policy_scope", lambda *a, **k: contextlib.nullcontext()):
        return asyncio.run(prepare_compress(_authority(db), live, {}, prepared))


def _commit_gateway_compress(db, prepared):
    from persistence.sqlite.authority import _mutation_publish as commit

    holder = db._bound_store().holder()
    with patch.object(commit, "validate_prepared", return_value=prepared["snapshot"]):
        return holder._execute_write(lambda conn: commit.compress_in_transaction(holder, conn, SID, {}, prepared))


# --------------------------------------------------------------------------- (b) a long task through a compaction


def _next_turn_request(db):
    """The request a fresh agent (the gateway builds one per message) sends for the turn after the compaction."""
    agent = _agent(db)
    agent.client = MagicMock()
    agent.client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Continuing.", tool_calls=None),
                                 finish_reason="stop")],
        model="test/model", usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15))
    history = conversation(db, SID)
    agent.run_conversation("Next step please.", conversation_history=history)
    kwargs = agent.client.chat.completions.create.call_args.kwargs
    return kwargs["messages"]


def _compact_in_agent(db):
    agent = _agent(db)
    _store_todos(db, agent)
    agent._cached_system_prompt = agent._build_system_prompt(None)
    db.sessions.update_system_prompt(SID, agent._cached_system_prompt)
    messages = _long_task()
    for m in messages:
        append_message(db, SID, m["role"], m.get("content"), tool_calls=m.get("tool_calls"),
                          tool_call_id=m.get("tool_call_id"),
                          display_metadata={"authorship": {"by": "user"}} if m["role"] == "user" else None)
    agent._compress_context(conversation(db, SID), None, approx_tokens=150_000, task_id="t")


def _compact_in_gateway(db):
    starter = _agent(db)
    starter._pinned_user_rules = None
    pr.prime(starter, [{"role": "user", "content": GOAL}])
    db.sessions.update_system_prompt(SID, starter._build_system_prompt(None))
    assert not pr.extract(get_session(db, SID)["system_prompt"])
    _store_todos(db)
    prepared = _prepare_gateway_compress(db, _long_task())
    _commit_gateway_compress(db, prepared)


@pytest.mark.parametrize("compact", [_compact_in_agent, _compact_in_gateway], ids=["agent", "gateway-compress"])
def test_a_long_task_continues_through_a_compaction(compact, db, summarizer, window):
    compact(db)
    assert summarizer.called
    request = _next_turn_request(db)
    system = request[0]
    assert system["role"] == "system"
    _assert_pinned(system["content"])
    wire = json.dumps(request[1:])
    assert GOAL in wire
    assert CORRECTION in wire
    for item in OPEN_TODOS:
        assert item in wire
    assert TODOS[0]["content"] not in wire
    assert dl.LEDGER_HEADING in wire and json.dumps(RULE)[1:-1] in wire
    assert RESTORED_HEADING in wire and LAST_FILE in wire
    assert SKILL_BODY in wire
    assert request[-1]["role"] == "user" and "Next step please." in json.dumps(request[-1])

"""Exercise the agent, SQLite and the actual HTTP request with only the model scripted."""
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

from agent.compaction_workstate import build
from run_agent import AIAgent
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall, write_hermes_home
from tests.fixtures.legacy_seed import create_session, owner_store
from tools import async_delegation as ad
from tools.delegation_inbox import pending_reminder


def test_delivered_result_survives_reopen_and_two_handoffs_until_explicit_ack():
    home = Path(os.environ["HERMES_HOME"])
    owner, did = "inbox-owner", "deleg_abc12345"
    requests = []

    def responder(record):
        requests.append(record["body"]["messages"])
        if len(requests) == 1:
            return Text("Premature finish")
        if len(requests) == 2:
            return ToolCall("delegate_task", {"action": "ack", "receipt_ids": [receipt]})
        return Text("Result accounted for")

    with FakeLLMServer(responder) as srv:
        write_hermes_home(home, srv.base_url)
        with owner_store(home) as db:
            create_session(db, session_id=owner, source="cli")
            ad._persist_dispatch({"delegation_id": did, "parent_session_id": owner, "dispatched_at": time.time()})
            ad._persist_completion({"delegation_id": did, "status": "completed", "completed_at": time.time()},
                                   {"results": [{"task_index": 0, "status": "completed", "subagent_id": "sa-0-aabbccdd",
                                                 "summary": "Verified the green tree"}]})
            assert ad.claim_completion_delivery(did, "transport")
            assert ad.complete_completion_delivery(did, "transport")
            before = SimpleNamespace(session_id=owner, persistence=db)
            notice = pending_reminder(before)
            assert "sa-0-aabbccdd" in notice
            receipt = json.loads(notice.splitlines()[1])["receipt_id"]
            handoff = build(before, [{"role": "tool", "content": "x" * 46000}])
            handoff = build(before, [{"role": "user", "content": handoff}])
            assert receipt not in handoff
        with owner_store(home) as reopened:
            parent = AIAgent(provider="custom", base_url=srv.base_url, api_key="sk-fake-e2e", model="fake-model",
                             session_id=owner, persistence=reopened, platform="cli", quiet_mode=True,
                             enabled_toolsets=["delegation"], max_iterations=6)
            try:
                result = parent.run_conversation("Finish the task", conversation_history=[
                    {"role": "user", "content": handoff or "Previous task"},
                    {"role": "assistant", "content": "Checking remaining work"}])
                assert len(requests) == 3
                assert all(receipt in str(request[-1]) for request in requests[:2])
                assert "Unacknowledged subagent results" not in str(requests[-1])
                assert "Unacknowledged subagent results" not in str(result["messages"])
                assert not pending_reminder(parent)
            finally:
                parent.close()
        with owner_store(home) as reopened:
            assert not pending_reminder(SimpleNamespace(session_id=owner, persistence=reopened))

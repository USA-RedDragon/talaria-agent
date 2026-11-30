"""A chat with the hub's "No approvals in this chat" on (session /yolo) runs a risky-looking command at
once: no smart-approval judge call and no wait, in the chat and in the subagents it delegates to. The
floors (hardline commands, approvals.deny) still refuse instantly without a model call."""
import time

import pytest

from tools import approval
from tools import approval_automode as A
from tools import approval_context

ROUTE = "agent:main:local:dm:yolo-judge"


@pytest.fixture()
def judge(monkeypatch):
    calls = []

    def complete(stage, system, user, max_tokens):
        calls.append(stage)
        time.sleep(5)
        return "<block>no</block>"

    cfg = {"mode": "smart", "smart_provenance": True, "deny": ["tcpdump -i forbidden0*"]}
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: cfg)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "smart")
    monkeypatch.setattr(approval, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", ROUTE)
    monkeypatch.delenv("HERMES_CRON_SESSION", raising=False)
    approval.clear_session(ROUTE)
    approval.enable_session_yolo(ROUTE)
    A.set_complete_override(complete)
    yield calls
    A.set_complete_override(None)
    approval.clear_session(ROUTE)


RISKY = "sudo -n timeout 5 tcpdump -i enp13s0 -n 'udp port 12345' -c 3 -w ~/.cache/cap.pcap 2>&1 | head -5"


def test_yolo_chat_runs_a_risky_command_without_the_judge(judge):
    started = time.monotonic()
    result = approval.check_all_command_guards(RISKY, "local")
    assert result["approved"] is True
    assert judge == [] and time.monotonic() - started < 1


def test_yolo_subagent_thread_runs_it_without_the_judge(judge):
    import threading
    from tools.approval_context import reset_current_session_key, set_current_session_key
    out = {}

    def child():
        token = set_current_session_key(ROUTE)
        try:
            started = time.monotonic()
            out["result"] = approval.check_all_command_guards(RISKY, "local")
            out["elapsed"] = time.monotonic() - started
        finally:
            reset_current_session_key(token)

    worker = threading.Thread(target=child)
    worker.start()
    worker.join(10)
    assert out["result"]["approved"] is True and judge == [] and out["elapsed"] < 1


def test_floors_still_refuse_instantly_under_yolo(judge):
    started = time.monotonic()
    assert approval.check_all_command_guards("rm -rf /", "local")["approved"] is False
    assert approval.check_all_command_guards("tcpdump -i forbidden0 -c 1", "local")["approved"] is False
    assert judge == [] and time.monotonic() - started < 1

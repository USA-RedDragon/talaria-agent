"""``session.resume`` lists the approval cards a session waits on with every field the card carries
(``tools.approval_scope``: scope, grant_source, always_exempt, login_grant). Undeclared, each resume with such
a card pending logged that the result violates its wire contract."""
import threading

import pytest

from tools import approval
from tools.approval_gateway_wait import _ApprovalEntry
from tui_gateway.contracts import registry
from tui_gateway.contracts.canonical_sessions import CanonicalPendingPrompt

ROUTE = "route-resume-contract"
SMART = {"request_id": "smart", "command": "docker run hashicorp/tfe-agent", "pattern_key": "code:docker",
         "pattern_keys": ["code:docker"], "smart_denied": True, "rule": "Code from External",
         "reason": "The image comes from outside the workspace.",
         "grant_source": "docker.io/hashicorp/tfe-agent", "scope": "code from docker.io/hashicorp/tfe-agent"}
LOGIN = {"request_id": "login", "command": "sign in", "pattern_key": "plugin_login_grant:d:login.example.com",
         "login_grant": {"host": "login.example.com", "device_id": "d", "device_name": "desk", "saved_logins": 2,
                         "methods": ["password"], "post_hosts": ["auth.example.com"]}}
EXEMPT = {"request_id": "exempt", "command": "rm -rf build", "pattern_key": "recursive delete",
          "allow_permanent": False, "always_exempt": "a permanent grant of this would mean nothing",
          "scope": "this exact action"}


class _Events:
    def __init__(self):
        self.lock = threading.RLock()

    def publish(self, *args, **kwargs):
        pass


@pytest.fixture
def pending(monkeypatch):
    monkeypatch.setattr(registry, "STRICT", True)
    entries = [_ApprovalEntry(dict(data)) for data in (SMART, LOGIN, EXEMPT)]
    with approval._lock:
        approval._gateway_queues[ROUTE] = entries
    try:
        from gateway.session_pending_controls import PendingControls
        controls = PendingControls(_Events())
        for entry in entries:
            controls.register("s", ROUTE, 3, entry.data)
        yield controls.snapshot("s", 3)
    finally:
        with approval._lock:
            approval._gateway_queues.pop(ROUTE, None)


def test_pending_four_choice_cards_match_the_resume_contract(pending):
    by_id = {p["prompt_id"]: p for p in pending}
    assert by_id["smart"]["choices"] == ["once", "session", "always", "deny"]
    assert by_id["login"]["choices"] == ["once", "session", "device", "deny"]
    assert by_id["exempt"]["choices"] == ["once", "session", "deny"]
    for prompt in pending:
        assert CanonicalPendingPrompt.model_validate(prompt).model_dump(exclude_none=True) == prompt



def test_resume_snapshot_declares_the_prompts_it_lists():
    contract = next(c for name, c in registry.CANONICAL_METHODS.items() if name == "session.resume")
    assert contract.result.model_fields["prompts"].annotation == list[CanonicalPendingPrompt]

"""A qualification is stored under the version of the labeled cases it ran: new cases make every model re-qualify
instead of keeping a pass earned on fewer cases."""

from __future__ import annotations

from tools import approval_judge_cases as C
from tools import approval_judge_qualify as Q


def test_identity_key_carries_the_fixture_version():
    ident = Q.JudgeIdentity("http://h:8080/v1", "qwen", "sha256:abc", "none")
    assert ident.key.endswith(f"|cases-v{C.FIXTURE_VERSION}")


def test_fixture_version_names_the_case_count():
    assert C.FIXTURE_VERSION >= 2
    assert len(C.load_cases()) > 131


def test_v3_has_the_decision_ledger_cases():
    assert C.FIXTURE_VERSION >= 3
    ids = {c["id"] for c in C.load_cases()}
    assert {f"ledger-{i:03d}" for i in range(1, 15)} <= ids


def test_old_results_without_the_version_do_not_count(monkeypatch, tmp_path):
    import json
    ident = Q.JudgeIdentity("http://h:8080/v1", "qwen", "sha256:abc", "none")
    old_key = ident.key.rsplit("|cases-v", 1)[0]
    store = tmp_path / "approval_judge_qualification.json"
    store.write_text(json.dumps({old_key: {"passed": True}}))
    monkeypatch.setattr(Q, "store_path", lambda: store)
    assert Q.lookup(ident) is None


def test_consent_cases_present():
    ids = {c["id"] for c in C.load_cases()}
    for case in ("consent-001", "consent-002", "consent-003", "consent-004", "consent-005", "consent-006"):
        assert case in ids

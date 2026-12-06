"""A cron job with ``approvals: strict`` (the companion's jobs) cannot use the user's standing grants.

The companion runs unattended with the user's real browser and mail. The instance's permanent allow
list holds side-effect grants such as ``plugin_rule:browser:submit:mail.google.com``; without the
flag a companion run would submit on Gmail with no card. Inside a strict run only the read-only
grants (opening a site, using the job's computer) still count; permanent and session grants for
anything else, yolo and ``approvals.cron_mode: approve`` are all ignored, so such an action is
refused and the run records a proposal for the user instead.
"""
from __future__ import annotations

import pytest

from cron.scheduler import _CronRunScope
from tools import approval, approval_context
from tools.approval_context import get_current_session_key

SUBMIT_KEYS = [
    "plugin_rule:browser:submit:mail.google.com",
    "plugin_rule:browser:submit:github.com",
    "plugin_rule:browser:submit:app.slack.com",
    "plugin_rule:browser:sensitive:js.stripe.com",
]
VISIT = "plugin_rule:browser:visit:mail.google.com"


@pytest.fixture(autouse=True)
def _grants(monkeypatch):
    monkeypatch.setattr(approval, "_session_approved", {})
    saved = set(approval._permanent_approved)
    approval._permanent_approved.clear()
    approval._permanent_approved.update([*SUBMIT_KEYS, VISIT, "git push *"])
    yield
    approval._permanent_approved.clear()
    approval._permanent_approved.update(saved)


def _in_run(job: dict, fn):
    scope = _CronRunScope(job, job["id"], "e1")
    scope.enter()
    try:
        return fn()
    finally:
        scope.exit()


STRICT = {"id": "comp1", "name": "companion-check", "approvals": "strict"}
PLAIN = {"id": "other1", "name": "other"}


def test_a_plain_cron_run_still_honors_permanent_grants():
    for key in SUBMIT_KEYS:
        assert _in_run(PLAIN, lambda k=key: approval.is_approved(get_current_session_key(), k))


def test_a_strict_run_ignores_permanent_side_effect_grants():
    for key in SUBMIT_KEYS:
        assert not _in_run(STRICT, lambda k=key: approval.is_approved(get_current_session_key(), k)), key


def test_a_strict_run_keeps_read_only_grants():
    assert _in_run(STRICT, lambda: approval.is_approved(get_current_session_key(), VISIT))
    job_device = "plugin_rule:browser:job-device:d_pc:comp1"
    approval._permanent_approved.add(job_device)
    assert _in_run(STRICT, lambda: approval.is_approved(get_current_session_key(), job_device))


def test_a_strict_run_ignores_session_grants_too():
    def run():
        approval.approve_session(get_current_session_key(), SUBMIT_KEYS[0])
        return approval.is_approved(get_current_session_key(), SUBMIT_KEYS[0])
    assert _in_run(STRICT, run) is False


def test_a_plugin_action_is_refused_in_a_strict_run_even_with_cron_mode_approve(monkeypatch):
    monkeypatch.setattr(approval_context, "_binary_approval_mode_raw", lambda key: "approve")
    res = _in_run(STRICT, lambda: approval.request_tool_approval(
        "browser_click", "submit the reply form", rule_key="browser:submit:mail.google.com"))
    assert res["approved"] is False
    plain = _in_run(PLAIN, lambda: approval.request_tool_approval(
        "browser_click", "submit the reply form", rule_key="browser:submit:mail.google.com"))
    assert plain["approved"] is True  # the permanent grant, outside strict runs


def test_yolo_and_bypass_do_not_apply_in_a_strict_run(monkeypatch):
    monkeypatch.setattr(approval, "_YOLO_MODE_FROZEN", True)
    assert _in_run(STRICT, approval.is_approval_bypass_active) is False
    assert _in_run(STRICT, approval._yolo_active) is False
    assert _in_run(PLAIN, approval.is_approval_bypass_active) is True


def test_a_strict_run_ignores_the_command_allowlist():
    from tools.approval_floors import _command_matches_permanent_allowlist
    assert _in_run(PLAIN, lambda: _command_matches_permanent_allowlist("git push origin main"))
    assert not _in_run(STRICT, lambda: _command_matches_permanent_allowlist("git push origin main"))


def test_strict_ends_with_the_run():
    _in_run(STRICT, lambda: None)
    assert not approval_context.strict_approvals_active()
    assert approval.is_approved("x", SUBMIT_KEYS[0])


def test_the_job_field_is_normalized():
    from cron.jobs import normalize_approvals
    assert normalize_approvals("STRICT") == "strict"
    assert normalize_approvals(None) is None
    assert normalize_approvals("") is None
    with pytest.raises(ValueError):
        normalize_approvals("loose")

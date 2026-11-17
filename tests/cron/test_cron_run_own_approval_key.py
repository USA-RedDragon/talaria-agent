"""A cron run uses its own approval session key, also when it starts from a chat's context.

``cronjob(action="run")`` dispatches the run with a copy of the chat's context. The run then kept the
chat's approval session key: it counted the chat's session approvals, and state a tool keeps by that
key (a plugin's recorded working directory) was written over the chat's own.
"""
from __future__ import annotations

import contextvars

from cron.scheduler import _CronRunScope
from tools.approval import approve_session, is_approved
from tools.approval_context import get_current_session_key, set_current_session_key

CHAT_KEY = "agent:main:local:dm:chat-1"


def _in_chat_context(fn):
    def run():
        set_current_session_key(CHAT_KEY)
        return fn()
    return contextvars.copy_context().run(run)


def test_run_started_from_a_chat_has_its_own_approval_key():
    def run():
        scope = _CronRunScope({"id": "job1", "name": "j"}, "job1", "e1")
        scope.enter()
        try:
            inside = get_current_session_key(default="")
        finally:
            scope.exit()
        return inside, get_current_session_key(default="")

    inside, after = _in_chat_context(run)
    assert inside == "cron:job1:e1"
    assert after == CHAT_KEY


def test_run_does_not_count_the_chats_session_approvals():
    approve_session(CHAT_KEY, "plugin_rule:browser:visit:example.com")

    def run():
        scope = _CronRunScope({"id": "job1", "name": "j"}, "job1", "e2")
        scope.enter()
        try:
            return is_approved(get_current_session_key(), "plugin_rule:browser:visit:example.com")
        finally:
            scope.exit()

    assert _in_chat_context(run) is False
    assert is_approved(CHAT_KEY, "plugin_rule:browser:visit:example.com")

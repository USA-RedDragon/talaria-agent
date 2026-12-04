"""``auxiliary.<task>.main_model_fallback: false`` keeps a task on its own route.

Invariants:
  1. By default an explicit auxiliary provider that fails for a capacity reason (5xx, timeout, connection) falls
     back to the main agent's model as a last resort.
  2. With ``main_model_fallback: false`` it does not: the call fails and the caller handles it (a smart-approval
     review then asks the user instead of sending the transcript to the chat's hosted model).
  3. The task's own ``fallback_chain`` still applies either way.
"""
from __future__ import annotations

from unittest.mock import patch

import pytest

from tests.agent.test_auxiliary_error_policy import run_ladder, sdk


def _cfg(value):
    def get(task):
        return {} if value is None else {"main_model_fallback": value}
    return get


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("setting,falls_back", [(None, True), (True, True), (False, False), ("false", False)])
def test_main_model_fallback_switch(is_async, setting, falls_back):
    with patch("agent.auxiliary_client._get_auxiliary_task_config", _cfg(setting)):
        out = run_ladder([sdk(502, "bad gateway")] * 3, provider="custom", retries=0, is_async=is_async,
                         task="approval")
    assert out.fell_back is falls_back
    if not falls_back:
        assert isinstance(out.result, Exception)


def test_configured_chain_still_applies_without_the_main_model_fallback():
    from agent import auxiliary_client as aux
    with patch("agent.auxiliary_client._get_auxiliary_task_config", _cfg(False)):
        assert aux._main_model_fallback_allowed("approval") is False
    with patch("agent.auxiliary_client._get_auxiliary_task_config", _cfg(None)):
        assert aux._main_model_fallback_allowed("approval") is True
    assert aux._main_model_fallback_allowed(None) is True

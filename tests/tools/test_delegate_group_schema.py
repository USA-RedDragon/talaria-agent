"""`group` is gone from the delegate_task schema; older callers that still send it are accepted and ignored."""

import json
import logging

from tools.delegate_tool import DELEGATE_TASK_SCHEMA, _strip_model_hidden_task_fields
from tools.delegate_tool_tasks import _normalize_task_list
from tools.registry import registry


def test_schema_never_advertises_group(monkeypatch):
    from tools import delegate_tool_config

    for config in ({}, {"independent_completions": True}):
        monkeypatch.setattr(delegate_tool_config, "_load_config", lambda: config)
        function = registry.get_definitions({"delegate_task"})[0]["function"]
        task = function["parameters"]["properties"]["tasks"]["items"]
        assert "group" not in task["properties"] and task["required"] == ["goal"]
        assert "group" not in function["description"]
    assert "group" not in json.dumps(DELEGATE_TASK_SCHEMA)


def test_old_caller_group_is_dropped_and_logged(caplog):
    tasks = [{"goal": "Review first module", "group": "join"}, {"goal": "Review second module"}]
    with caplog.at_level(logging.INFO):
        stripped = _strip_model_hidden_task_fields(tasks)
    assert stripped == [{"goal": "Review first module"}, {"goal": "Review second module"}]
    assert "group" in caplog.text
    normalized, error = _normalize_task_list(None, None, stripped, None, "leaf", 3)
    assert error is None and normalized == stripped

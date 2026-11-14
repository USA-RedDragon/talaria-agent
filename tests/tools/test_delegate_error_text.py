"""A child that raises ends with an error that names the exception, never a bare ``str(exc)``.

``str(KeyError("20261107_034217_644791"))`` is just the quoted key, so a subagent that died on a missing dict
entry reported the parent's session id as its whole error.
"""
from unittest.mock import MagicMock

import pytest

from tools.delegate_tool_child_run import describe_exception


def _raise_missing():
    sessions = {}
    return sessions["20261107_034217_644791"]


def test_a_key_error_names_the_exception_and_says_the_key_is_missing():
    with pytest.raises(KeyError) as caught:
        _raise_missing()
    text = describe_exception(caught.value)
    assert text.startswith("KeyError: missing key '20261107_034217_644791'")
    assert "_raise_missing" in text and "test_delegate_error_text.py" in text  # where it came from


def test_other_exceptions_keep_their_message_after_the_name():
    assert describe_exception(RuntimeError("boom")) == "RuntimeError: boom"


def test_an_exception_without_a_message_is_its_name():
    assert describe_exception(ValueError()) == "ValueError"


def test_a_raised_key_error_reaches_the_entry_and_the_result_line():
    from tools.delegate_tool import _run_single_child

    child = MagicMock()
    child._credential_pool = None
    child.run_conversation.side_effect = KeyError("20261107_034217_644791")
    parent = MagicMock()
    parent._active_children = []
    parent._delegate_depth = 0
    result = _run_single_child(task_index=0, goal="g", child=child, parent_agent=parent)
    assert result["status"] == "error"
    assert result["error"].startswith("KeyError: missing key '20261107_034217_644791'")

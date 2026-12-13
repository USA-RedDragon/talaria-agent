"""A device-offline gate result is told by the router's ``not_run`` marker, not by its wording."""

from __future__ import annotations

from hermes_cli.goal_session_env import _is_offline


def test_marker_marks_offline_whatever_the_words():
    assert _is_offline({"output": "[gerät getrennt]", "returncode": 255, "not_run": "device_offline"})


def test_marker_alone_decides_even_with_another_exit_code():
    assert _is_offline({"output": "", "returncode": 1, "not_run": "device_offline"})


def test_legacy_text_is_read_while_the_router_has_no_marker():
    # Plugin releases before the marker send only text and exit 255.
    assert _is_offline({"output": "[device pc is not connected, so the command did not run]", "returncode": 255})


def test_another_marker_value_is_not_offline():
    assert not _is_offline({"output": "[x]", "returncode": 255, "not_run": "refused"})

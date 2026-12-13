"""A child its parent or the user stopped carries who stopped it and no interrupt notice as its summary; the
completion's display metadata hands that to the surface as structured outcomes."""
from types import SimpleNamespace

from tools.delegate_tool_child_run import _SchemaOutcome, _build_result_entry
from tools.process_registry_notifications import delegation_outcomes

NOTICE = "Operation interrupted: waiting for model response (0.9s elapsed)."


def _entry(child_attrs=None, messages=None):
    child = SimpleNamespace(model="m", **(child_attrs or {}))
    result = {"interrupted": True, "final_response": NOTICE, "api_calls": 3,
              "messages": messages if messages is not None else
              [{"role": "assistant", "content": NOTICE, "display_metadata": {"interrupted": True}}]}
    return _build_result_entry(child, result, 0, 17.0, _SchemaOutcome(None, None, [], 0))


def test_a_requested_stop_names_its_cause_and_keeps_no_notice_as_summary():
    entry = _entry()
    assert entry["status"] == "interrupted"
    assert entry["stop_cause"] == "requested"
    assert not entry["summary"]


def test_real_partial_output_is_kept_and_the_marked_row_is_not_read_as_prose():
    entry = _entry(messages=[{"role": "assistant", "content": "Read the config; nothing changed yet."},
                             {"role": "assistant", "content": NOTICE, "display_metadata": {"interrupted": True}}])
    assert entry["summary"] == "Read the config; nothing changed yet."


def test_a_restart_stop_names_gateway_shutdown():
    assert _entry({"_delegate_stop_cause": "gateway_shutdown"})["stop_cause"] == "gateway_shutdown"
    assert _entry({"_tool_interrupt_reason": "gateway shutdown"})["stop_cause"] == "gateway_shutdown"


def test_outcomes_ride_the_display_metadata():
    from gateway.wake import _delegation_display_metadata
    evt = {"delegation_id": "d1", "results": [{"task_index": 0, "status": "interrupted", "stop_cause": "requested"}]}
    assert _delegation_display_metadata(evt)["outcomes"] == [
        {"task_index": 0, "status": "interrupted", "interrupted": True, "stop_cause": "requested"}]


def test_partial_output_rides_the_outcome():
    out = delegation_outcomes({"results": [{"status": "interrupted", "stop_cause": "requested", "summary": "Read it."}]})
    assert out[0]["partial"] == "Read it."


def test_a_stall_stop_is_not_a_requested_one_and_a_done_child_has_no_cause():
    evt = {"stalled_after_quiet_seconds": 60.0, "results": [
        {"task_index": 0, "status": "interrupted", "stop_cause": "requested"},
        {"task_index": 1, "status": "completed"}]}
    assert delegation_outcomes(evt) == [
        {"task_index": 0, "status": "interrupted", "interrupted": True, "stop_cause": "stalled"},
        {"task_index": 1, "status": "completed"}]

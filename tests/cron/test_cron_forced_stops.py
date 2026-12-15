"""A harness fallback is not a cron result, regardless of its visible text."""

import pytest

from cron.scheduler import _final_response_from_result


@pytest.mark.parametrize("reason", [
    "empty_response_exhausted", "guardrail_halt", "budget_exhausted", "interrupted_by_user",
    "fallback_prior_turn_content", "partial_stream_recovery", "local_processing_error(x)",
    "review_input_budget_exhausted", "unknown", "text_response(finish_reason=length)",
    "text_response(finish_reason=tool_calls)", "text_response(finish_reason=content_filter)",
])
def test_forced_stop_overrides_success_flags_and_silence(reason):
    result = {"completed": True, "failed": False, "turn_exit_reason": reason, "final_response": "[SILENT]"}
    with pytest.raises(RuntimeError) as exc:
        _final_response_from_result(result, "job1", "Morning brief", object)
    assert reason in str(exc.value)


@pytest.mark.parametrize("flag", ["partial", "interrupted"])
def test_stop_flags_alone_fail_the_job(flag):
    with pytest.raises(RuntimeError, match=flag):
        _final_response_from_result({flag: True, "final_response": "done"}, "job1", "brief", object)


@pytest.mark.parametrize("text", ["I stopped retrying", "(No response generated)", "[SILENT]"])
def test_real_reply_with_fallback_wording_is_not_a_forced_stop(text):
    result = {"turn_exit_reason": "text_response(finish_reason=stop)", "final_response": text}
    assert _final_response_from_result(result, "j", "brief", object) == result["final_response"]


def test_a_failed_turn_still_raises_so_the_job_is_marked_failed():
    result = {"final_response": "stopped", "failed": True, "completed": False, "error": "boom",
              "turn_exit_reason": "repeated_outer_errors(x)", "messages": [], "api_calls": 3}
    with pytest.raises(RuntimeError):
        _final_response_from_result(result, "job1", "Morning brief", object)

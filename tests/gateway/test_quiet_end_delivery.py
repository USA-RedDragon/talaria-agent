"""A turn that ended quietly (agent/quiet_end.py) delivers nothing: no retry hint, no "no response" text."""

from unittest.mock import AsyncMock

import pytest

from tests.gateway.test_gateway_silence_tokens import _event, _runner, _source


@pytest.mark.asyncio
@pytest.mark.parametrize("reason,expect_text", [("quiet_end", False), ("text_response(stop)", True)])
async def test_quiet_end_is_not_replaced_by_a_no_response_text(monkeypatch, tmp_path, reason, expect_text):
    runner = _runner(monkeypatch, tmp_path)
    runner._run_agent = AsyncMock(return_value={
        "final_response": "", "api_calls": 2, "messages": [], "turn_exit_reason": reason,
    })
    response = await runner._handle_message_with_agent(_event(), _source(), "lane", 1)
    assert bool(response) is expect_text

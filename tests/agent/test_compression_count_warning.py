"""Many compactions in a row are routine: no count-based warning, no stored warning text.

A long chat is never told to start over because it was compacted N times.
"""

from __future__ import annotations


import os
from pathlib import Path
from unittest.mock import MagicMock, patch

from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def _build_agent_with_db(db, session_id: str, compression_count: int):
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            model="test/model",
            quiet_mode=True,
            persistence=db,
            session_id=session_id,
            skip_context_files=True,
            skip_memory=True,
        )

    compressor = MagicMock()
    compressor.compress.return_value = [
        {"role": "user", "content": "[CONTEXT COMPACTION] summary"},
        {"role": "user", "content": "tail"},
    ]
    compressor.compression_count = compression_count
    compressor.last_prompt_tokens = 0
    compressor.last_completion_tokens = 0
    compressor._last_summary_error = None
    compressor._last_compress_aborted = False
    compressor._last_aux_model_failure_model = None
    compressor._last_aux_model_failure_error = None
    agent.context_compressor = compressor
    return agent


def test_many_compactions_in_a_row_emit_no_count_warning(tmp_path: Path) -> None:
    db = storage_handle(tmp_path)
    sid = "PARENT_NO_COUNT_WARNING"
    seed_session(db, sid, "cli")
    agent = _build_agent_with_db(db, sid, compression_count=1)

    emitted: list[tuple[str, str]] = []
    agent.status_callback = lambda kind, message=None: emitted.append((kind, str(message)))

    messages = [{"role": "user", "content": f"m{i}"} for i in range(20)]
    for count in (1, 2, 3, 7, 12, 50):
        agent.context_compressor.compression_count = count
        agent._compress_context(messages, "sys", approx_tokens=120_000)
        stored = (getattr(agent, "_compression_warning", "") or "").lower()
        assert "times" not in stored and "/new" not in stored and "accuracy" not in stored, (count, stored)

    texts = " ".join(m for _, m in emitted).lower()
    assert "accuracy may degrade" not in texts, emitted
    assert "/new" not in texts, emitted
    assert not [m for k, m in emitted if k == "warn" and "compressed" in m.lower()], emitted

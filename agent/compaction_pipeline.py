"""The one compaction pipeline every entry point runs: automatic compaction, the CLI's and TUI's /compress, the
hub's /compress (``session.mutate compress``), gateway hygiene, prepared and idle compaction.

Jacob: "/compress and auto-compaction should be the same code path." Two parts used to be built twice and
drifted apart: the gateway's /compress built its own compressor (no tail mode, no window-scaled tail, no
proactive prune, a different protected tail) and folded only the todo list into the result, so a hub
/compress dropped the work-state block (the plan and its gates, open items, built tools, running subagents,
the goal). Now both are here:

- :func:`build_compressor`: the compressor, from the ``compression`` config section, for an agent or for a
  gateway that has no agent.
- :func:`assemble_handoff`: what follows the summary on every path, in order: the just-delivered reply is
  put back, the open todo items and then the work state ride the trailing user row, and a real user turn is
  guaranteed.

The callers differ only in why they compact (the trigger) and the user's optional focus text, and in how the
result is committed (the agent's lease and in-place rewrite, or the gateway's receipt transaction; both use
the store's same in-place archive).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Optional


def compression_settings(compression_cfg: Any, *, model: str, provider: str = "", base_url: str = "",
                         api_mode: str = "") -> Any:
    """``CompressionSettings`` from a ``compression`` section, for a caller without an agent."""
    from agent.agent_init import _parse_compression_config

    owner = SimpleNamespace(model=model, provider=provider, base_url=base_url, api_mode=api_mode,
                            _compression_threshold_autoraised=None)
    return _parse_compression_config(owner, {"compression": compression_cfg if isinstance(compression_cfg, dict)
                                             else {}})


def build_compressor(compression_cfg: Any, cs: Any, *, model: str, base_url: str = "", api_key: str = "",
                     provider: str = "", api_mode: str = "", quiet_mode: bool = True,
                     config_context_length: Optional[int] = None, custom_providers: Any = None,
                     max_tokens: Optional[int] = None, collapse_agent_messages: bool = False,
                     abort_on_summary_failure: Optional[bool] = None) -> Any:
    """The built-in compressor, configured the same way for every entry point."""
    from agent.compaction_settings import apply_handoff_settings
    from agent.context_compressor import ContextCompressor

    compressor = ContextCompressor(
        model=model, threshold_percent=cs.threshold, protect_first_n=cs.protect_first,
        protect_last_n=cs.protect_last, summary_target_ratio=cs.target_ratio,
        summary_model_override=None, quiet_mode=quiet_mode, base_url=base_url,
        api_key=api_key, config_context_length=config_context_length,
        provider=provider, api_mode=api_mode,
        abort_on_summary_failure=(cs.abort_on_summary_failure if abort_on_summary_failure is None
                                  else abort_on_summary_failure),
        max_tokens=max_tokens, model_thresholds=cs.model_thresholds,
        threshold_tokens_cap=cs.threshold_tokens,
        proactive_prune_tokens=cs.proactive_prune_tokens,
        proactive_prune_min_result_chars=cs.proactive_prune_min_chars,
        proactive_prune_min_reclaim_tokens=cs.proactive_prune_min_reclaim,
        min_tail_user_messages=cs.min_tail_users, tail_mode=cs.tail_mode,
        custom_providers=custom_providers, keep_last_skill_chars=cs.keep_last_skill_chars,
    )
    try:
        compressor.collapse_agent_messages = collapse_agent_messages
    except Exception:  # health: allow BLE001 -- an optional display setting
        pass
    apply_handoff_settings(compressor, compression_cfg if isinstance(compression_cfg, dict) else None)
    return compressor


def assemble_handoff(owner: Any, messages: list, compressed: list, *, verbatim_tail: Optional[list] = None,
                     session_id: str = "") -> tuple[Any, Any]:
    """Everything that follows the summary, in place on *compressed*; returns ``(reinserted_reply,
    user_turn_outcome)``. *owner* is the agent, or an agent-shaped namespace with ``_todo_store``,
    ``persistence`` and ``session_id`` (the gateway). *messages* is the transcript before the compaction."""
    from agent.conversation_compression import (
        _ensure_compressed_has_user_turn, _fold_todo_snapshot, _fold_workstate,
    )
    from agent.conversation_compression_reply_anchor import _ensure_compressed_keeps_last_assistant_reply

    # `/compress here N` hands only the HEAD in as `messages`: its last assistant is an old reply the user
    # asked to fold, not the just-delivered one (which lives in the verbatim tail).
    reinserted = None if verbatim_tail else _ensure_compressed_keeps_last_assistant_reply(
        messages, compressed, session_id=session_id or getattr(owner, "session_id", None),
    )
    _fold_todo_snapshot(owner, compressed)
    _fold_workstate(owner, compressed, messages)
    outcome = _ensure_compressed_has_user_turn(messages, compressed)
    return reinserted, outcome

"""Text-response stop gates for the conversation turn loop.

When the model stops with a text answer, five gates may instead append the answer as an
interim row plus a user-role nudge and continue the turn: late language-server verdicts on this
turn's edits (a durable row, see ``_late_lsp_verdicts``), verify-on-stop (#65919),
the ``pre_verify`` plugin hook after code edits, the kanban worker terminal-tool guard, and the
notice of files the agent created that still exist (``tools/created_paths.py``).
Each keeps the candidate answer as a budget-exhaustion fallback
(``pending_verification_response``) and clears ``final_response`` so the finalizer can tell
this gate from error exits (#61631). Nothing here imports ``agent.conversation_loop`` at
module level (cycle).
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from agent.message_metadata import append_message

logger = logging.getLogger("agent.conversation_loop")


@dataclass
class StopGateVerdict:
    """``continue_turn`` True → a nudge was appended; re-enter the turn loop with
    ``final_response=None`` and the pending-verification fields updated."""

    continue_turn: bool
    final_response: Any
    pending_verification_response: Any
    pending_verification_response_previewed: Any


def _verify_on_stop_nudge(agent) -> Optional[str]:
    try:
        from agent.verification_stop import (
            build_verify_on_stop_nudge, verify_on_stop_enabled
        )

        if verify_on_stop_enabled():
            return build_verify_on_stop_nudge(
                session_id=getattr(agent, "session_id", None),
                changed_paths=getattr(agent, "_turn_file_mutation_paths", set()),
                attempts=getattr(agent, "_verification_stop_nudges", 0),
            )
    except Exception:
        logger.debug("verification stop-loop check failed", exc_info=True)
    return None


def _pre_verify_nudge(agent, final_response, attempt: int) -> Optional[str]:
    """After code edits a registered ``pre_verify`` hook may keep the agent going one
    more turn; no default continuation cost."""
    _edited = sorted(getattr(agent, "_turn_file_mutation_paths", set()) or [])
    try:
        from agent.verify_hooks import max_verify_nudges
        from hermes_cli.lifecycle import has_hook
        from hermes_cli.plugins import get_pre_verify_continue_message

        if _edited and has_hook("pre_verify") and attempt < max_verify_nudges():
            # Posture is fixed for the session — resolve once + cache.
            coding = getattr(agent, "_resolved_is_coding", None)
            if coding is None:
                from agent.coding_context import is_coding_context
                coding = bool(is_coding_context(platform=getattr(agent, "platform", "") or ""))
                agent._resolved_is_coding = coding
            return get_pre_verify_continue_message(
                session_id=getattr(agent, "session_id", None) or "",
                platform=getattr(agent, "platform", "") or "",
                model=getattr(agent, "model", "") or "", coding=coding, attempt=attempt,
                final_response=final_response, changed_paths=_edited,
            )
    except Exception:
        logger.debug("pre_verify hook check failed", exc_info=True)
    return None


def _kanban_stop_nudge(agent, messages) -> Optional[str]:
    """Workers must end with a terminal board tool (kanban_complete / kanban_block /
    kanban_request_review / kanban_request_changes); a narrated stop is recorded
    as protocol_violation, so nudge once or twice first."""
    try:
        from agent.kanban_stop import build_kanban_stop_nudge

        return build_kanban_stop_nudge(
            messages=messages, attempts=getattr(agent, "_kanban_stop_nudges", 0)
        )
    except Exception:
        logger.debug("kanban stop-loop check failed", exc_info=True)
        return None


_MAX_LSP_TURN_END_NOTES = 3

# A subagent's final text that says its work is not done or that it still waits for something. Its parent takes
# that text as the result, so the turn must not end on it silently.
_UNFINISHED_RE = re.compile(
    r"not (?:yet )?(?:the )?final\b|not (?:yet )?(?:done|finished|complete[d]?)\b"
    r"|\b(?:still|currently) (?:waiting|blocked|pending)\b|\bi(?:'m| am) (?:still )?waiting (?:on|for)\b"
    r"|\bwaiting (?:on|for) (?:the )?[\w-]+ (?:lane|agent|subagent|chat)\b", re.IGNORECASE)


def _unfinished_notice(agent, final_response: Any) -> Optional[str]:
    """Once per turn: a subagent whose answer says it is not finished or still waits, with no wait open, is told how to
    wait (``process_manage`` ``wait_agent`` / ``handoff`` ``resume_on_exit``) or to finish the work, instead of being
    reported completed with an unfinished result."""
    if not _carries_report(agent) or not isinstance(final_response, str) or not _UNFINISHED_RE.search(final_response):
        return None
    turn = getattr(agent, "_current_turn_id", None)
    if getattr(agent, "_unfinished_nudged", None) == turn:
        return None
    try:
        from tools import created_paths
        if created_paths.pending_work(agent):
            return None
    except Exception:
        logger.debug("unfinished-report check failed", exc_info=True)
        return None
    agent._unfinished_nudged = turn
    return ("[System note: your last reply says your work is not finished or that you are waiting. Ending your turn "
            "finishes you, and your parent takes that reply as your final result. If you wait for another agent's "
            "message, call process_manage(action='wait_agent', from_agent='<its name or id>', timeout=<seconds>) and "
            "end your turn: Hermes keeps you waiting and resumes you with the message. If you wait for a background "
            "process, use process_manage(action='handoff', session_id=..., data=..., resume_on_exit=true). Otherwise "
            "do the remaining work now. If you cannot continue, give your final answer stating plainly what is "
            "still undone.]")


def _leftovers_notice(agent) -> Optional[str]:
    """What this agent (or a finished subagent below it) created that still exists and has no decision yet
    (``tools/created_paths.py``). A final answer is not accepted while any is undecided: the agent is shown the
    list and its turn goes on, as often as it takes, with a stricter prompt after the first. A turn that ends
    while the agent still waits on its own background work (a process, a subagent, an undelivered completion)
    is not its finish, so nothing is asked then. Nothing is deleted or decided for the agent."""
    if os.environ.get("HERMES_LEFTOVERS_ON_STOP", "").strip().lower() in ("0", "false", "no", "off"):
        return None
    try:
        from tools import created_paths

        items = created_paths.pending(agent)
        if not items:
            return None
        waiting = created_paths.pending_work(agent)
        if waiting:
            logger.info("leftovers: %s still waits on %s; not its finish", created_paths.creator_id(agent),
                        ", ".join(waiting[:5]))
            return None
        items = created_paths.refresh(agent, created_paths.agent_run(agent), items)
        if not items:
            return None
        turn = getattr(agent, "_current_turn_id", None)
        asked = getattr(agent, "_leftovers_asked", None)
        count = asked[1] + 1 if isinstance(asked, tuple) and asked[0] == turn else 1
        agent._leftovers_asked = (turn, count)
        if count > 1:
            logger.warning("leftovers: %s answered without deciding %d item(s); asking again (%d)",
                           created_paths.creator_id(agent), len(items), count)
        record = created_paths.load(created_paths.chat_key(agent))
        names = record.get("names") or {}
        inner = created_paths.inner_items(agent, record, items, created_paths.agent_run(agent))
        return created_paths.notice_text(items, created_paths.creator_id(agent), names, attempt=count, inner=inner)
    except Exception:
        logger.debug("leftovers check failed", exc_info=True)
        return None


def _late_lsp_verdicts(agent) -> Optional[str]:
    """Language-server verdicts on this turn's edits that no tool result carried yet (the edit was the
    last tool call; a one-shot run has no next turn to carry them): waits briefly for checks still
    running (``agent.lsp.deferred.settle_for_agent``) and returns them as a message for the model."""
    issued = getattr(agent, "_lsp_turn_end_notes", 0)
    if not isinstance(issued, int) or issued >= _MAX_LSP_TURN_END_NOTES:
        return None
    try:
        from agent.lsp.deferred import settle_for_agent

        notes = settle_for_agent(agent)
    except Exception:
        logger.debug("late LSP verdict check failed", exc_info=True)
        return None
    if not notes:
        return None
    body = "\n\n".join(text for _path, text in notes)
    return ("[System note: the language server reported problems in files you edited this turn, after "
            "those tool results had returned. Fix them if they are real, then give your final answer.]\n\n"
            + body)


def _carries_report(agent) -> bool:
    """Only a subagent's final text is a deliverable returned to a caller who never saw its interim rows."""
    return bool(getattr(agent, "_subagent_id", None))


def _hold_report(agent, answer: Any) -> None:
    """A gate is about to re-prompt after ``answer``: remember the longest answer of this turn as its report."""
    if not _carries_report(agent) or not isinstance(answer, str) or not answer.strip():
        return
    turn = getattr(agent, "_current_turn_id", None)
    held = getattr(agent, "_gate_held_report", None)
    if isinstance(held, tuple) and held[0] == turn and len(held[1]) >= len(answer):
        return
    agent._gate_held_report = (turn, answer)


def _with_held_report(agent, final_response: Any) -> Any:
    """The text a subagent returns once no gate re-prompts it any more: the report it gave before the harness
    asked it something else, with its last reply (the cleanup outcome) appended, never that reply alone. A child
    with an output_schema returns its valid JSON, which prose around it would break."""
    held = getattr(agent, "_gate_held_report", None)
    if not _carries_report(agent) or not isinstance(held, tuple) or held[0] != getattr(agent, "_current_turn_id", None):
        return final_response
    report = held[1]
    if not isinstance(final_response, str) or not final_response.strip() or final_response.strip() in report:
        return report if isinstance(final_response, str) and final_response.strip() else final_response
    if report.strip() in final_response:
        return final_response
    schema = getattr(agent, "_delegate_output_schema", None)
    if isinstance(schema, dict):
        from tools.delegation_output_schema import validate_output
        return final_response if validate_output(final_response, schema)[0] or not validate_output(report, schema)[0] else report
    return f"{report.rstrip()}\n\n{final_response.strip()}"


def _append_interim_answer(agent, final_msg, messages, conversation_history, flush_fail_msg: str) -> None:
    """Real content: persist and emit as interim so the user sees the attempted answer;
    only the nudge is flagged synthetic (#65919). A held turn's answer (typed hidden) is not shown
    and flushes with the turn instead, so a budget fallback can still publish it as the rewrite."""
    agent._emit_interim_assistant_message(final_msg)
    append_message(messages, final_msg)
    if final_msg.get("display_kind") == "hidden":
        return
    try:
        agent._flush_messages_to_session_db(messages, conversation_history)
    except Exception:
        logger.debug(flush_fail_msg, exc_info=True)


def apply_stop_gates(
    agent: Any, final_msg: dict[str, Any], *, final_response: Any, messages: list[dict[str, Any]],
    conversation_history: Any, pending_verification_response: Any,
    pending_verification_response_previewed: Any,
) -> StopGateVerdict:
    """Run verify-on-stop → pre_verify hook → kanban stop guard, in that order. Nudges
    are user-role rows appended only after the assistant answer row, so role alternation
    holds. Hook lookups are imported lazily from their origin modules (tests patch them
    there)."""

    def _continue(nudge: str, flag: str) -> StopGateVerdict:
        """Append the synthetic nudge row and hand the turn back to the loop."""
        _hold_report(agent, final_response)
        from agent.authorship import NUDGE, injected, user_row
        append_message(messages, user_row(nudge, injected(NUDGE), **{flag: True}))
        agent._session_messages = messages
        # Keep the answer only as a budget-exhaustion fallback; clear ``final_response`` so
        # the finalizer can tell this gate from error exits. Mark previewed only if the
        # candidate is reused (#61631).
        return StopGateVerdict(
            continue_turn=True, final_response=None,
            pending_verification_response=final_response,
            # Prefix semantics on purpose: the streamed prefix IS on screen here. The gateway
            # interim verdict uses _interim_content_fully_streamed instead (#88954).
            pending_verification_response_previewed=agent._interim_content_was_streamed(
                final_response or ""
            ),
        )

    _lsp_note = _late_lsp_verdicts(agent)
    if _lsp_note:
        agent._lsp_turn_end_notes = getattr(agent, "_lsp_turn_end_notes", 0) + 1  # int: checked above
        final_msg["finish_reason"] = "verification_required"
        _hold_report(agent, final_response)
        _append_interim_answer(
            agent, final_msg, messages, conversation_history, "late-LSP interim flush failed"
        )
        # A durable row (no scaffolding flag): it is never stripped, so no sent byte changes later.
        from agent.authorship import NOTE, injected, user_row
        append_message(messages, user_row(_lsp_note, injected(NOTE)))
        agent._session_messages = messages
        logger.debug("late LSP verdicts delivered before the final answer (%d)", agent._lsp_turn_end_notes)
        return StopGateVerdict(
            continue_turn=True, final_response=None,
            pending_verification_response=final_response,
            pending_verification_response_previewed=agent._interim_content_was_streamed(final_response or ""),
        )

    _verify_nudge = _verify_on_stop_nudge(agent)
    if _verify_nudge:
        agent._verification_stop_nudges = getattr(agent, "_verification_stop_nudges", 0) + 1
        final_msg["finish_reason"] = "verification_required"
        _append_interim_answer(
            agent, final_msg, messages, conversation_history, "verify-on-stop interim flush failed"
        )
        verdict = _continue(_verify_nudge, "_verification_stop_synthetic")
        # Internal nudge: stay silent on the terminal, debug-log only.
        logger.debug("verification stop-loop nudge issued (attempt %d)", agent._verification_stop_nudges)
        return verdict

    _attempt = getattr(agent, "_pre_verify_nudges", 0)
    _verify_nudge2 = _pre_verify_nudge(agent, final_response, _attempt)
    if _verify_nudge2:
        agent._pre_verify_nudges = _attempt + 1
        final_msg["finish_reason"] = "verify_hook_continue"
        _append_interim_answer(
            agent, final_msg, messages, conversation_history, "pre_verify interim flush failed"
        )
        verdict = _continue(_verify_nudge2, "_pre_verify_synthetic")
        logger.debug("pre_verify nudge issued (attempt %d)", agent._pre_verify_nudges)
        return verdict

    _kanban_nudge = _kanban_stop_nudge(agent, messages)
    if _kanban_nudge:
        agent._kanban_stop_nudges = getattr(agent, "_kanban_stop_nudges", 0) + 1
        final_msg["finish_reason"] = "kanban_terminal_required"
        final_msg["_kanban_stop_synthetic"] = True
        append_message(messages, final_msg)
        verdict = _continue(_kanban_nudge, "_kanban_stop_synthetic")
        logger.info(
            "kanban stop-loop nudge issued (attempt %d) task=%s",
            agent._kanban_stop_nudges,
            os.environ.get("HERMES_KANBAN_TASK", ""),
        )
        agent._emit_diagnostic_status(
            "⚠️ Kanban worker tried to exit without a terminal board call "
            "(kanban_complete/kanban_request_review/kanban_block) — nudging to finish"
        )
        return verdict
    _unfinished = _unfinished_notice(agent, final_response)
    if _unfinished:
        final_msg["finish_reason"] = "unfinished_report"
        _hold_report(agent, final_response)
        _append_interim_answer(agent, final_msg, messages, conversation_history, "unfinished-report interim flush failed")
        # A durable row (no scaffolding flag), like the late-LSP note: it is never stripped.
        from agent.authorship import NOTE, injected, user_row
        append_message(messages, user_row(_unfinished, injected(NOTE)))
        agent._session_messages = messages
        logger.info("subagent %s ended its turn unfinished; resumed once", getattr(agent, "_subagent_id", None))
        return StopGateVerdict(
            continue_turn=True, final_response=None,
            pending_verification_response=final_response,
            pending_verification_response_previewed=agent._interim_content_was_streamed(final_response or ""),
        )
    _leftovers = _leftovers_notice(agent)
    if _leftovers:
        final_msg["finish_reason"] = "leftovers_required"
        _hold_report(agent, final_response)
        _append_interim_answer(
            agent, final_msg, messages, conversation_history, "leftovers interim flush failed"
        )
        from agent.authorship import LEFTOVERS_GATE, injected, user_row
        append_message(messages, user_row(_leftovers, injected(LEFTOVERS_GATE)))
        agent._session_messages = messages
        return StopGateVerdict(
            continue_turn=True, final_response=None,
            pending_verification_response=final_response,
            pending_verification_response_previewed=agent._interim_content_was_streamed(final_response or ""),
        )
    return StopGateVerdict(
        continue_turn=False, final_response=_with_held_report(agent, final_response),
        pending_verification_response=pending_verification_response,
        pending_verification_response_previewed=pending_verification_response_previewed,
    )

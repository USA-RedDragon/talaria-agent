"""Text-response stop gates for the conversation turn loop.

When the model stops with a text answer, five gates may instead append the answer as an
interim row plus a user-role nudge and continue the turn: late language-server verdicts on this
turn's edits (a durable row, see ``_late_lsp_verdicts``), verify-on-stop (#65919),
the ``pre_verify`` plugin hook after code edits, the kanban worker terminal-tool guard, and the
notice of files the agent created that still exist (``tools/created_paths/``).
Each keeps the candidate answer as a budget-exhaustion fallback
(``pending_verification_response``) and clears ``final_response`` so the finalizer can tell
this gate from error exits (#61631). Nothing here imports ``agent.conversation_loop`` at
module level (cycle).
"""

from __future__ import annotations

import contextvars
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from agent.message_metadata import append_message

logger = logging.getLogger("agent.conversation_loop")

STOP_GATE_BUDGET_S = 3.0
_TIMED_OUT = object()


def _bounded(deadline: float, name: str, fn, *args):
    """``fn(*args)`` on a thread of its own, given only what is left of the stop-gate budget; on timeout the
    gate is skipped for this turn and the turn ends without it."""
    left = deadline - time.monotonic()
    if left <= 0:
        logger.warning("stop gates: budget spent before %s; skipping it this turn", name)
        return _TIMED_OUT
    box: list = []
    ctx = contextvars.copy_context()

    def work() -> None:
        try:
            box.append(ctx.run(fn, *args))
        except Exception:
            logger.debug("stop gate %s failed", name, exc_info=True)
            box.append(None)

    worker = threading.Thread(target=work, name=f"stop-gate-{name}", daemon=True)
    worker.start()
    worker.join(left)
    if not box:
        logger.warning("stop gates: %s took over %.1f s; skipping it this turn", name, STOP_GATE_BUDGET_S)
        return _TIMED_OUT
    return box[0]


def _gate(deadline: float, name: str, fn, *args):
    got = _bounded(deadline, name, fn, *args)
    return None if got is _TIMED_OUT else got


class _Job(threading.Thread):
    def __init__(self, fn, *args):
        super().__init__(name="stop-gate-leftovers", daemon=True)
        self.result = None
        self._call = (contextvars.copy_context(), fn, args)

    def run(self) -> None:
        ctx, fn, args = self._call
        try:
            self.result = ctx.run(fn, *args)
        except Exception:
            logger.debug("stop gate leftovers failed", exc_info=True)


def _leftovers_gate(deadline: float, agent) -> Optional[str]:
    """The leftovers notice, given in this turn when it comes within what is left of the stop-gate budget; a check
    still running after that goes on alone and its notice is given at the next turn end that does not get a fresh
    one."""
    job = getattr(agent, "_leftovers_job", None)
    if job is not None and job.is_alive():
        logger.info("stop gates: leftovers of an earlier turn still running; not waiting on it")
        return None
    late = job.result if job is not None else None
    job = _Job(_leftovers_notice, agent)
    agent._leftovers_job = job
    job.start()
    job.join(max(0.0, deadline - time.monotonic()))
    if job.is_alive():
        logger.info("stop gates: leftovers still running; its notice comes at the next turn end")
        return late
    agent._leftovers_job = None
    return job.result


@dataclass
class StopGateVerdict:
    """``continue_turn`` True → a nudge was appended; re-enter the turn loop with
    ``final_response=None`` and the pending-verification fields updated."""

    continue_turn: bool
    final_response: Any
    pending_verification_response: Any
    pending_verification_response_previewed: Any
    # A subagent's answers given before this final one (its report, then its replies to re-prompts); the turn
    # composes them with its own final text after output transforms, so the stored row stays what the model wrote.
    held_answers: Any = ()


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

def _leftovers_notice(agent) -> Optional[str]:
    """What this agent (or a finished subagent below it) created that still exists and has no decision yet
    (``tools/created_paths/``). A final answer is not accepted while any is undecided: the agent is shown the
    list and its turn goes on, as often as it takes, with a stricter prompt after the first. A turn that ends
    while the agent still waits on its own background work (a process, a subagent, an undelivered completion)
    is not its finish, so nothing is asked then. Nothing is deleted or decided for the agent."""
    if os.environ.get("HERMES_LEFTOVERS_ON_STOP", "").strip().lower() in ("0", "false", "no", "off"):
        return None
    try:
        from tools import created_paths

        waiting = created_paths.pending_work(agent)
        if waiting:
            logger.info("leftovers: %s still waits on %s; not its finish", created_paths.creator_id(agent),
                        ", ".join(waiting[:5]))
            return None
        created_paths.refresh_soon(agent)
        items = created_paths.pending(agent, probe=False)
        if not items:
            return None
        turn = getattr(agent, "_current_turn_id", None)
        asked = getattr(agent, "_leftovers_asked", None)
        count = asked[1] + 1 if isinstance(asked, tuple) and asked[0] == turn else 1
        seen = tuple(sorted((e.get("path"), repr(e.get("decision"))) for e in items))
        if isinstance(asked, tuple) and asked[0] == turn and len(asked) > 2 and asked[2] == seen:
            # one round brought no change: never loop; the turn ends and the items stay on the Leftovers page
            logger.warning("leftovers: %s left %d item(s) unchanged after being asked; letting the turn end",
                           created_paths.creator_id(agent), len(items))
            return None
        agent._leftovers_asked = (turn, count, seen)
        if count > 1:
            logger.warning("leftovers: %s answered without deciding %d item(s); asking again (%d)",
                           created_paths.creator_id(agent), len(items), count)
        record = created_paths.load_names(created_paths.chat_key(agent))
        names = record.get("names") or {}
        inner = created_paths.inner_items(agent, record, items, None)
        return created_paths.notice_text(items, created_paths.creator_id(agent), names, attempt=count, inner=inner,
                                         sudo_roots=[created_paths.device_home(agent)])
    except Exception:
        logger.debug("leftovers check failed", exc_info=True)
        return None


def _late_lsp_verdicts(agent, timeout: Optional[float] = None) -> Optional[str]:
    """Language-server verdicts on this turn's edits that no tool result carried yet (the edit was the
    last tool call; a one-shot run has no next turn to carry them): waits briefly for checks still
    running (``agent.lsp.deferred.settle_for_agent``) and returns them as a message for the model."""
    issued = getattr(agent, "_lsp_turn_end_notes", 0)
    if not isinstance(issued, int) or issued >= _MAX_LSP_TURN_END_NOTES:
        return None
    try:
        from agent.lsp.deferred import settle_for_agent

        notes = settle_for_agent(agent) if timeout is None else settle_for_agent(agent, timeout=timeout)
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
    """A gate is about to re-prompt after ``answer``, a text-only assistant message that ended its turn.
    The first such answer is the child's report; each later one is its reply to a harness re-prompt. They are
    kept in order, whatever their length, until the summary is composed."""
    if not _carries_report(agent) or not isinstance(answer, str) or not answer.strip():
        return
    turn = getattr(agent, "_current_turn_id", None)
    held = getattr(agent, "_gate_held_answers", None)
    kept = held[1] if isinstance(held, tuple) and held[0] == turn else []
    agent._gate_held_answers = (turn, [*kept, answer])


def compose_report(agent, parts: Any, final_response: Any) -> Any:
    """The text a subagent returns once no gate re-prompts it any more: the answer it gave before the first
    harness re-prompt (the report), then its replies to the re-prompts in order, ``final_response`` last. A child
    with an output_schema returns its valid JSON, which prose around it would break."""
    if not isinstance(parts, list) or not parts:
        return final_response
    texts = [p.strip() for p in (*parts, final_response) if isinstance(p, str) and p.strip()]
    report = texts[0]
    if len(texts) == 1:
        return report if final_response is not None else final_response
    schema = getattr(agent, "_delegate_output_schema", None)
    if isinstance(schema, dict):
        from tools.delegation_output_schema import validate_output
        if isinstance(final_response, str) and validate_output(final_response, schema)[0]:
            return final_response
        return report if validate_output(report, schema)[0] else final_response
    if report in texts[-1]:
        return texts[-1]  # the last answer restates the report: not doubled
    kept = [report]
    for text in texts[1:]:
        if not any(text in k for k in kept):
            kept.append(text)
    return "\n\n".join(kept)


def take_held_report(agent) -> list:
    """The answers held across this run's re-prompts, cleared: the summary is composed once."""
    held = getattr(agent, "_gate_held_answers", None)
    agent._gate_held_answers = None
    same_turn = isinstance(held, tuple) and held[0] == getattr(agent, "_current_turn_id", None)
    return list(held[1]) if same_turn and _carries_report(agent) else []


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

    _deadline = time.monotonic() + STOP_GATE_BUDGET_S
    _lsp_note = _gate(_deadline, "lsp", _late_lsp_verdicts, agent,
                      max(0.0, min(5.0, _deadline - time.monotonic() - 0.2)))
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

    _verify_nudge = _gate(_deadline, "verify_on_stop", _verify_on_stop_nudge, agent)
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
    _verify_nudge2 = _gate(_deadline, "pre_verify", _pre_verify_nudge, agent, final_response, _attempt)
    if _verify_nudge2:
        agent._pre_verify_nudges = _attempt + 1
        final_msg["finish_reason"] = "verify_hook_continue"
        _append_interim_answer(
            agent, final_msg, messages, conversation_history, "pre_verify interim flush failed"
        )
        verdict = _continue(_verify_nudge2, "_pre_verify_synthetic")
        logger.debug("pre_verify nudge issued (attempt %d)", agent._pre_verify_nudges)
        return verdict

    _kanban_nudge = _gate(_deadline, "kanban", _kanban_stop_nudge, agent, messages)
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
    from tools.delegation_inbox import needs_review
    if _gate(_deadline, "inbox", needs_review, agent):
        final_msg["finish_reason"] = "verification_required"
        _append_interim_answer(agent, final_msg, messages, conversation_history, "inbox interim flush failed")
        return _continue(
            "Before finishing, review outstanding delegate_task results. Acknowledge only results you have "
            "accounted for. If you cannot, report what remains unresolved.", "_verification_stop_synthetic")
    _leftovers = _leftovers_gate(_deadline, agent)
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
    held = take_held_report(agent)
    return StopGateVerdict(
        continue_turn=False, final_response=compose_report(agent, held, final_response),
        pending_verification_response=pending_verification_response,
        pending_verification_response_previewed=pending_verification_response_previewed,
        held_answers=held,
    )

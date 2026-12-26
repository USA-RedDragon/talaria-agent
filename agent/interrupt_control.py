"""Interrupt / steer / redirect control surface for ``AIAgent``.

Soft/hard interrupt requests, tool-thread interrupt propagation, pending steer/redirect queues.
Extracted from ``run_agent.py``; every method resolves through ``AIAgent``'s MRO unchanged.
"""
import contextlib
import logging
import threading
import time
from typing import Optional

from agent.interrupt_compat import request_hard_interrupt
from tools.interrupt import request_yield as _request_yield
from tools.interrupt import set_interrupt as _set_interrupt

# Same logger name as the origin module so log records / caplog filters are unchanged.
logger = logging.getLogger("run_agent")

# ``interrupt()`` categories that mean a human stopped the turn. Any other ``_tool_interrupt_reason`` was
# supplied by a system producer via ``tool_reason`` (watchdogs, lease loss, lifecycle cancellation) and is
# attributed to it in the turn exit reason instead of being booked as a user stop (#112647).
_REASON_HARD_STOP = "explicit stop requested"
_REASON_NEW_MESSAGE = "user sent a new message"
_REASON_USER_INTERRUPT = "user interrupt"
USER_INTERRUPT_REASONS = frozenset({_REASON_HARD_STOP, _REASON_NEW_MESSAGE, _REASON_USER_INTERRUPT})
# The ``tool_reason`` a host passes when a NEW user message interrupts the turn without carrying its text
# (the TUI busy-input ``interrupt`` mode queues the message, then stops the turn): a user interrupt, not
# a cancel, so the interrupted turn's message is kept instead of answered with "send it again".
NEW_MESSAGE_INTERRUPT_REASON = _REASON_NEW_MESSAGE
# Reasons that mean the user cancelled the turn (Stop, Ctrl-C, prompt.cancel): only these close the
# turn with the "not processed, send it again" copy (``agent.turn_failure_copy.failed_turn_notice``).
USER_CANCEL_REASONS = frozenset({_REASON_HARD_STOP, _REASON_USER_INTERRUPT})
# ``tool_reason`` the gateway's restart/shutdown stop passes (gateway.run._INTERRUPT_TOOL_REASON_GATEWAY_SHUTDOWN).
_REASON_GATEWAY_SHUTDOWN = "gateway shutdown"


def interrupt_issuer(agent) -> Optional[str]:
    """Slug of the system producer behind the pending interrupt, or ``None`` for a human stop."""
    reason = getattr(agent, "_tool_interrupt_reason", None)
    if not reason or reason in USER_INTERRUPT_REASONS:
        return None
    return str(reason).strip().replace(" ", "_")


def interrupt_skip_wording(agent) -> str:
    """Reason a tool call was skipped/cancelled, in words safe for tool output.

    Derived from the RECORDED reason rather than the call site, so a system-initiated
    abort reads as one instead of asserting a user message that never existed (#130207)."""
    reason = getattr(agent, "_tool_interrupt_reason", None)
    if not reason:
        return "Turn interrupted"
    if reason in USER_INTERRUPT_REASONS:
        return reason.capitalize()
    return f"Turn aborted — {str(reason).replace('_', ' ')}"


def interrupted_during_api_call_reason(agent) -> str:
    """Turn exit reason for an API call cut short by an interrupt (``turn_explainers`` matches the prefix)."""
    issuer = interrupt_issuer(agent)
    return f"interrupted_during_api_call({issuer})" if issuer else "interrupted_during_api_call"


def _fence_cancel_before_commit(fence, *, when_in_flight: bool, failure_log: str) -> None:
    """Call ``type(fence).cancel_before_commit(fence)`` when ``commit_in_flight`` matches.

    Hard-cancel admission has two halves (#99758 P1). BEFORE the generation claim is
    consumed only a commit already in flight is waited out (the call blocks on the fence
    lock and returns False WITHOUT setting ``_cancelled``) — cancelling a still-pending
    fence there would be irreversible for an abort that may yet be declined. AFTER the
    claim survived, only a still-pending commit is cancelled; one that started meanwhile
    owns the fence and completes on its own."""
    if fence is None or bool(getattr(fence, "commit_in_flight", False)) is not when_in_flight:
        return
    cancel_before_commit = getattr(type(fence), "cancel_before_commit", None)
    if callable(cancel_before_commit):
        try:
            cancel_before_commit(fence)
        except Exception:
            logger.debug(failure_log, exc_info=True)


def _ic_lock(agent, attr: str):
    """``with`` the lock stored at ``attr`` when present; __init__-less test stubs run unlocked."""
    lock = getattr(agent, attr, None)
    return contextlib.nullcontext() if lock is None else lock


def _ic_slot(agent, lock_attr: str, slot: str):
    """Read the pending-text ``slot`` guarded by ``lock_attr``. An initialized agent always has both
    attributes, so under the lock the slot is read directly and a missing one fails loud (a real bug);
    only ``__init__``-less test stubs (no lock) get the ``getattr`` fallback."""
    if getattr(agent, lock_attr, None) is None:
        return getattr(agent, slot, None)
    return getattr(agent, slot)


def _part(part) -> tuple:
    """``(ticket, text, authorship, info)`` of a buffered part (a pair from an older writer has no authorship; ``info``
    is ``{"at": epoch seconds it arrived, "submission_id": the client's id for it}``, each key optional)."""
    return (part[0], part[1], part[2] if len(part) > 2 else None, dict(part[3]) if len(part) > 3 and part[3] else {})


def _steer_parts(agent) -> list:
    """The buffered steers as ``(ticket, text, authorship, info)`` tuples; ``_pending_steer`` is their newline join.
    A ticket names one submission (a gateway transfer); authorship (agent/authorship.py) who wrote the text. A
    buffer another writer set directly is one ticketless part of unknown authorship."""
    pending = _ic_slot(agent, "_pending_steer_lock", "_pending_steer")
    parts = [_part(p) for p in vars(agent).get("_pending_steer_parts") or []]
    if "\n".join(p[1] for p in parts) != (pending or ""):
        return [(None, pending, None, {})] if pending else []
    return parts


def _set_steer_parts(agent, parts: list) -> None:
    agent._pending_steer_parts = [_part(p) for p in parts]
    if not agent._pending_steer_parts:
        agent._steer_yield_owed = False
    agent._pending_steer = "\n".join(p[1] for p in agent._pending_steer_parts) or None


def drained_steer_authorship(agent, steer_text: str) -> Optional[dict]:
    """Who wrote *steer_text* (what the last drain returned; agent/authorship.py). Typed when any part is the
    user's, with ``typed_text`` the user's parts alone; else Hermes', of the parts' one kind (``note`` when
    they differ). None when a part's author is unknown and no part is the user's."""
    from agent import authorship as A
    drained, parts = vars(agent).get("_steer_last_drain", (None, None)) if hasattr(agent, "__dict__") else (None, None)
    if drained != steer_text or not parts:
        return None
    typed_parts, kinds, unknown = [], set(), False
    for _ticket, text, authorship, _info in (_part(p) for p in parts):
        found = A.normalize(authorship)
        if found is None:
            unknown = True
        elif found["by"] == A.BY_USER:
            typed_parts.append(found.get(A.TYPED_TEXT, text))
        else:
            kinds.add(found["kind"])
    if typed_parts:
        return A.typed("\n".join(typed_parts))
    if unknown:
        return None
    return A.injected(kinds.pop() if len(kinds) == 1 else A.NOTE)


def drained_steer_parts(agent, steer_text: str) -> list:
    """The ``(ticket, text, authorship, info)`` parts that make up *steer_text*, what the last drain returned
    (empty when it was another text)."""
    drained, parts = vars(agent).get("_steer_last_drain", (None, None)) if hasattr(agent, "__dict__") else (None, None)
    if drained != steer_text or not parts:
        return []
    return [_part(p) for p in parts]


def _steer_fates(agent) -> dict:
    """``{ticket: consumed}`` for ticketed steers that left the buffer: True when a drain handed the text
    to the turn, False when it was dropped unread. ``withdraw_steer`` reads each one once."""
    return vars(agent).setdefault("_steer_ticket_fates", {})


def steer_consumed(agent, ticket) -> bool:
    """True once a drain of the turn handed the ticketed steer to it (read-only, takes no lock)."""
    return hasattr(agent, "__dict__") and vars(agent).get("_steer_ticket_fates", {}).get(ticket) is True


def notify_steer_read(agent, tickets) -> None:
    """Tell ``agent.steer_read_callback`` (the gateway's hook, set where it hands the turn a transfer) which
    tickets the turn has now read. Call outside every agent lock; a no-op without tickets or a hook, and
    a failing hook never reaches the turn."""
    callback = vars(agent).get("steer_read_callback") if hasattr(agent, "__dict__") else None
    tickets = [ticket for ticket in tickets if ticket is not None]
    if not tickets or not callable(callback):
        return
    try:
        callback(tickets)
    except Exception:
        logger.debug("steer_read_callback failed", exc_info=True)


def requeue_drained_steer(agent, steer_text: str) -> None:
    """Put drained steer text back (nothing took it). When it is the last drain's text, its parts go back
    with their tickets, so a transfer in it reads unconsumed again."""
    with _ic_lock(agent, "_pending_steer_lock"):
        drained, parts = vars(agent).pop("_steer_last_drain", (None, None))
        if drained != steer_text or not parts:
            parts = [(None, steer_text, None, {})]
        for ticket, *_ in parts:
            _steer_fates(agent).pop(ticket, None)
        _set_steer_parts(agent, _steer_parts(agent) + parts)


def _ic_codex_method(agent, name: str):
    """Codex app-server owns its model/tool loop; return its ``name`` hook or None."""
    if getattr(agent, "api_mode", None) != "codex_app_server":
        return None
    method = getattr(getattr(agent, "_codex_session", None), name, None)
    return method if callable(method) else None


def _ic_abort_active_request(agent, reason: str, failure_log: str) -> None:
    """Shut the registered in-flight request's sockets (cron turns register their client here)."""
    abort = getattr(agent, "_active_request_abort", None)
    if callable(abort):
        try:
            abort(reason)
        except Exception:
            logger.debug(failure_log, exc_info=True)


def _ic_signal_tool_workers(agent, active: bool, **kw) -> None:
    """Fan the tool interrupt bit out to concurrent-tool worker tids.

    ``is_interrupted()`` inside a tool only sees its own tid, so without this a hung
    concurrent tool runs to its own timeout (and a stale bit could survive a turn
    boundary onto a recycled tid). getattr covers __init__-less stubs."""
    tracker = getattr(agent, "_tool_worker_threads", None)
    tracker_lock = getattr(agent, "_tool_worker_threads_lock", None)
    if tracker is None or tracker_lock is None:
        return
    with tracker_lock:
        worker_tids = list(tracker)
    for tid in worker_tids:
        try:
            _set_interrupt(active, tid, **kw)
        except Exception:
            pass


def _ic_child_tids(agent) -> set:
    """Thread ids that run this agent's live subagents: their execution threads and tool workers."""
    lock = getattr(agent, "_active_children_lock", None)
    children = getattr(agent, "_active_children", None)
    if lock is None or not isinstance(children, (list, tuple, set)):
        return set()
    with lock:
        snapshot = list(children)
    tids: set = set()
    for child in snapshot:
        tid = getattr(child, "_execution_thread_id", None)
        if isinstance(tid, int):
            tids.add(tid)
        tracker, tracker_lock = getattr(child, "_tool_worker_threads", None), getattr(child, "_tool_worker_threads_lock", None)
        if isinstance(tracker, set) and tracker_lock is not None:
            with tracker_lock:
                tids.update(tracker)
    return tids


_waiters_lock = threading.Lock()


@contextlib.contextmanager
def interrupt_wakeup(agent, wake=None):
    if not isinstance(agent, InterruptControlMixin):
        yield None
        return
    wake = threading.Event() if wake is None else wake
    with _waiters_lock:
        waiters = vars(agent).setdefault('_interrupt_waiters', set())
        waiters.add(wake)
    try:
        yield wake
    finally:
        with _waiters_lock:
            waiters.discard(wake)


def wake_interrupt_waiters(agent):
    with _waiters_lock:
        waiters = tuple(getattr(agent, '__dict__', {}).get('_interrupt_waiters', ()))
    for wake in waiters:
        wake.set()


class InterruptControlMixin:
    """interrupt()/hard_interrupt()/clear_interrupt()/steer()/redirect() (see module docstring)."""

    def interrupt(
        self, message: Optional[str] = None, *, hard_cancel: bool = False,
        tool_reason: Optional[str] = None, require_generation: Optional[int] = None,
    ) -> bool:
        """Request the agent to interrupt its current tool-calling loop (call from another thread).

        ``hard_cancel``: explicit stop; compression may honor it even while ordinary interrupts are masked.
        ``tool_reason``: trusted fixed category safe for tool output. ``require_generation``: activity-
        generation claim — published only if the turn's generation still matches at the final mutation edge;
        returns False if the turn resumed meanwhile.
        """
        if require_generation is not None:
            # RESERVE the claim under the SAME lock `_touch_activity` stamps with; real progress invalidates
            # it and it is CONSUMED at the final mutation edge, so a resumed turn abandons the abort.
            with self._liveness_activity_lock():
                if getattr(self, "_turn_liveness_activity_generation", 0) != require_generation:
                    return False
                self._turn_liveness_abort_claim = require_generation

        # Tool cancellation attribution stays separate from _interrupt_message, which may carry the user's
        # full next message. An explicit ``tool_reason`` wins on BOTH paths: a system producer that has to
        # stop the turn SOFTLY (batch guards, watchdogs) previously had no way to label itself — passing a
        # message made it look like "the user sent a new message", so the abort was attributed to the user
        # and rendered as a user-stop placeholder (#130207).
        tool_interrupt_reason = (
            (tool_reason or _REASON_HARD_STOP) if hard_cancel
            else (tool_reason or (_REASON_NEW_MESSAGE if message else _REASON_USER_INTERRUPT))
        )

        spares_children = not hard_cancel and tool_reason == NEW_MESSAGE_INTERRUPT_REASON

        def _publish_interrupt_state() -> None:
            # A shutdown stop never relabels a user Stop already pending (the user's Stop wins): the turn
            # records the first cause, so it is not announced as interrupted by the restart. A pending
            # redirect (a mid-request correction) is not a Stop: the restart drops it and is the cause.
            if not (tool_reason == _REASON_GATEWAY_SHUTDOWN and getattr(self, "_interrupt_requested", False)
                    and getattr(self, "_tool_interrupt_reason", None) in USER_INTERRUPT_REASONS):
                self._interrupt_message = message
                self._tool_interrupt_reason = tool_interrupt_reason
                # Outlives clear_interrupt() (the finalizer clears the reason before the failed-turn
                # closer runs); run_conversation resets it once the turn is closed.
                self._turn_user_cancelled = tool_interrupt_reason in USER_CANCEL_REASONS
            self._interrupt_requested = True
            wake_interrupt_waiters(self)
            self._interrupt_spares_children = spares_children
            self._turn_user_intervened = True
            # The turn record and the log must agree on WHO asked for the stop (#112647).
            logger.info("Interrupt requested (%s): %s", "hard" if hard_cancel else "soft", tool_interrupt_reason)
            _hard_event = getattr(self, "_hard_interrupt_requested", None) if hard_cancel else None
            if _hard_event is not None:
                _hard_event.set()

        def _fence():  # re-read each time: a finished commit may replace or clear the slot
            return vars(self).get("_active_compression_commit_fence") if hard_cancel else None

        # A hard stop and redirect share one lock so /stop cannot race with an accepted correction and
        # accidentally turn itself into a retry. The blocking in-flight-commit wait runs BEFORE the atomic
        # claim edge (redirect lock still held); the destructive pending-commit cancel runs AFTER the claim
        # survives (#99758 P1).
        with _ic_lock(self, "_pending_redirect_lock"):
            _fence_cancel_before_commit(
                _fence(), when_in_flight=True, failure_log="Compression hard-cancel fence wait failed"
            )
            if require_generation is None:
                # No claim to race: publish WITHOUT the liveness lock (bare AIAgent stand-ins in other
                # suites lack the liveness seam and would AttributeError).
                _publish_interrupt_state()
            else:
                # Final mutation edge: claim consumption and the FIRST observable publication are ONE
                # activity-lock critical section, so either the claim survives and commits before any later
                # activity stamp, or the stamp landed first and the abort declines without publishing.
                with self._liveness_activity_lock():
                    if getattr(self, "_turn_liveness_abort_claim", None) != require_generation:
                        return False
                    self._turn_liveness_abort_claim = None
                    _publish_interrupt_state()
            _fence_cancel_before_commit(
                _fence(), when_in_flight=False, failure_log="Compression hard-cancel fence admission failed"
            )
            self._pending_redirect = None
        if hard_cancel:
            self._withdraw_steers_for_stop()

        # Codex watches a private interrupt event rather than Hermes' per-thread flag.
        _request_interrupt = _ic_codex_method(self, "request_interrupt")
        if _request_interrupt is not None:
            try:
                _request_interrupt()
            except Exception:
                logger.debug("Failed to interrupt Codex app-server turn", exc_info=True)

        # Cron turns request on the conversation thread (no nested interrupt-worker deadlock); their client
        # is registered here so this cross-thread interrupt can still shut the sockets.
        _ic_abort_active_request(self, "interrupt_abort", "Failed to abort active inline request")
        # Scope the tool interrupt to this agent's execution thread so other in-process agents are unaffected.
        if self._execution_thread_id is not None:
            _set_interrupt(True, self._execution_thread_id, reason=tool_interrupt_reason)
            self._interrupt_thread_signal_pending = False
        else:
            # Interrupt arrived before run_conversation bound the execution thread: defer the tool-level
            # signal instead of targeting the caller thread.
            self._interrupt_thread_signal_pending = True
        _ic_signal_tool_workers(self, True, reason=tool_interrupt_reason)
        # A host that interrupts for a user's new message names it (``NEW_MESSAGE_INTERRUPT_REASON``). That
        # message is for this chat's own turn: its subagents are separate agents that the user steers
        # explicitly. Stopping them here released their process waits and cut their model calls, so a child
        # whose job was still running ended its turn with nobody watching the job.
        if spares_children:
            children_copy = []
        else:
            # Propagate interrupt to any running child agents (subagent delegation)
            with self._active_children_lock:
                children_copy = list(self._active_children)
        for child in children_copy:
            try:
                if hard_cancel:
                    request_hard_interrupt(child, message, tool_reason=tool_interrupt_reason)
                else:
                    child.interrupt(message)
            except Exception as e:
                logger.debug("Failed to propagate interrupt to child agent: %s", e)
        if not self.quiet_mode:
            print("\n⚡ Interrupt requested" + (f": '{message[:40]}...'" if message and len(message) > 40 else f": '{message}'" if message else ""))
        return True

    def _withdraw_steers_for_stop(self) -> None:
        """A Stop takes back every steer no drain has read, in the same step that publishes it: none is delivered
        later, and ``take_withdrawn_steers`` returns them to whoever sent them. A ticketed one reads unconsumed to
        ``withdraw_steer``."""
        with _ic_lock(self, "_pending_steer_lock"):
            parts = _steer_parts(self)
            for ticket, *_ in parts:
                if ticket is not None:
                    _steer_fates(self)[ticket] = False
            _set_steer_parts(self, [])
            withdrawn = vars(self).get("_withdrawn_steers") or []
            self._withdrawn_steers = withdrawn + [
                {"ticket": ticket, "submission_id": info.get("submission_id"), "text": text, "at": info.get("at"),
                 "authorship": authorship}
                for ticket, text, authorship, info in parts
            ]

    def take_withdrawn_steers(self) -> list:
        """The steers a Stop took back since the last call, oldest first (each ``{ticket, submission_id, text, at,
        authorship}``)."""
        with _ic_lock(self, "_pending_steer_lock"):
            withdrawn, self._withdrawn_steers = vars(self).get("_withdrawn_steers") or [], []
        return withdrawn

    def hard_interrupt(self, message: Optional[str] = None, *, tool_reason: Optional[str] = None) -> None:
        """Explicit stop preserving the ``interrupt()`` ABI (frontends feature-detect this and fall back to
        legacy ``interrupt()`` for third-party agents). Bypasses dynamic dispatch: legacy subclasses may
        override interrupt(message=None) without hard_cancel."""
        InterruptControlMixin.interrupt(self, message, hard_cancel=True, tool_reason=tool_reason)

    def clear_interrupt(self, *, preserve_redirect: bool = False, hard_cancel: bool = False) -> bool:
        """Clear the interrupt request and per-thread tool signal. ``preserve_redirect`` is only for the
        conversation loop rebuilding the same logical turn after cancelling a model request.
        ``hard_cancel`` also drops an unconsumed pending steer: the aborted turn's next tool iteration
        will no longer happen, and re-injecting the note into the post-stop turn would surprise the
        user. Every other caller (redirect rebuild, error recovery, turn-boundary hygiene) continues
        this session, so the already-accepted steer must survive: it stays buffered for the existing
        drains — the pre-API inject, the post-batch append, or the finalizer's leftover handoff —
        instead of silently vanishing after the surface was told it was delivered."""
        with _ic_lock(self, "_pending_redirect_lock"):
            if preserve_redirect and not _ic_slot(self, "_pending_redirect_lock", "_pending_redirect"):
                return False
            self._interrupt_requested = False
            self._interrupt_spares_children = False
            self._interrupt_message = self._tool_interrupt_reason = None
            getattr(self, "_hard_interrupt_requested", threading.Event()).clear()
            if not preserve_redirect:
                self._pending_redirect = None
        self._interrupt_thread_signal_pending = False
        if self._execution_thread_id is not None:
            _set_interrupt(False, self._execution_thread_id)
        _ic_signal_tool_workers(self, False)
        if hard_cancel:
            # Hard stop only (see docstring). The comment that used to run unconditionally here
            # claimed a hard interrupt supersedes the steer — but nothing gated this wipe on
            # hard_cancel, so a soft clear dropped a live user message with no trace.
            with _ic_lock(self, "_pending_steer_lock"):
                for ticket, *_ in _steer_parts(self):
                    if ticket is not None:
                        _steer_fates(self)[ticket] = False
                _set_steer_parts(self, [])
        return True

    def steer(self, text: str, *, ticket=None, authorship=None, submission_id=None, yield_tools: bool = True) -> bool:
        """Queue user text for delivery as its own user row after the current tool batch finishes (no
        interrupt); steers that arrive before that batch ends are delivered together, in order, each with the
        time it arrived. Returns False for empty text, or once a Stop is pending (the text then belongs to the
        next turn). ``ticket`` names the submission, so ``withdraw_steer`` can settle exactly it, whatever text
        others carry; ``submission_id`` is the client's own id for it. ``authorship`` (agent/authorship.py): who
        wrote *text*; the row it becomes carries it. A tool that runs a long foreground wait is asked to yield
        (``request_tool_yield``) so the text is read now, not when the wait ends; ``yield_tools=False`` is for
        text that can wait for the tool."""
        if not text or not text.strip():
            return False
        if getattr(self, "_hard_interrupt_requested", None) is not None and self._hard_interrupt_requested.is_set():
            return False
        cleaned = text.strip()
        info = {"at": time.time()}
        if submission_id:
            info["submission_id"] = submission_id
        with _ic_lock(self, "_pending_steer_lock"):
            _set_steer_parts(self, _steer_parts(self) + [(ticket, cleaned, authorship, info)])
            if yield_tools:
                self._steer_yield_owed = True
        # The turn no longer ran on its own (first-task-done detection reads this off the result).
        self._turn_user_intervened = True
        if yield_tools and self.request_tool_yield():
            with _ic_lock(self, "_pending_steer_lock"):
                self._steer_yield_owed = False
        return True

    def _take_owed_steer_yield(self) -> bool:
        """True once for a steer that asked its tool to yield before any worker was there to ask."""
        if not vars(self).get("_steer_yield_owed"):
            return False
        with _ic_lock(self, "_pending_steer_lock"):
            owed = bool(vars(self).get("_steer_yield_owed")) and bool(_steer_parts(self))
            self._steer_yield_owed = False
        return owed

    def request_tool_yield(self, tool_call_id: Optional[str] = None) -> int:
        """Ask the running tool workers to yield: a foreground terminal command hands its live
        process to the background registry and returns; other tools ignore the request. With
        ``tool_call_id`` only the worker running that call is asked. Returns how many workers were
        asked (0 when no tool batch is executing or no worker runs that call)."""
        if not getattr(self, "_executing_tools", False):
            return 0
        tracker = getattr(self, "_tool_worker_threads", None)
        tracker_lock = getattr(self, "_tool_worker_threads_lock", None)
        if tracker is None or tracker_lock is None:
            return 0
        with tracker_lock:
            if tool_call_id is None:
                worker_tids = list(tracker)
            else:
                call_ids = getattr(self, "_tool_worker_call_ids", None)
                call_ids = call_ids if isinstance(call_ids, dict) else {}
                worker_tids = [tid for tid in tracker if call_ids.get(tid) == tool_call_id]
        # A yield is aimed at this agent's own tools. A subagent that runs on one of these threads (it
        # shares the thread, so its process wait would take the request) is not released by its parent's
        # message; it is steered explicitly instead.
        if not worker_tids:
            return 0
        children = _ic_child_tids(self)
        return sum(_request_yield(tid) for tid in worker_tids if tid not in children)

    def redirect(self, text: str) -> bool:
        """Redirect the active turn without converting it into a new task: during a model request only that
        request is cancelled (completed messages kept, partial reasoning becomes assistant context, the
        correction is appended as a real user message, the loop retries); during tool execution it degrades
        to ``steer()``; Codex app-server uses native ``turn/steer``. False when no live turn / empty text.
        The correction is the user's own words (agent/authorship.py ``typed``)."""
        if not text or not text.strip():
            return False
        cleaned = text.strip()
        from agent.authorship import typed

        _native_steer = _ic_codex_method(self, "request_steer")
        if _native_steer is not None:
            with _ic_lock(self, "_pending_redirect_lock"):
                if self._interrupt_requested:
                    return False
            try:
                accepted = bool(_native_steer(cleaned))
                if accepted:
                    self._turn_user_intervened = True
                return accepted
            except Exception:
                logger.debug("Codex app-server turn/steer failed", exc_info=True)
                return False

        # Never kill a tool to deliver guidance; the steer drain puts it on the final tool result.
        # A foreground terminal command would park that delivery until it exits (a 5-minute
        # `sleep` poller, a build), so ask the tool workers to YIELD: terminal hands the live
        # process to the background registry and returns; tools that don't yield are unaffected.
        if getattr(self, "_executing_tools", False):
            return self.steer(cleaned, authorship=typed())

        _model_active = getattr(self, "_model_request_active", None)
        with _ic_lock(self, "_pending_redirect_lock"):
            if _model_active is None or not _model_active.is_set():
                return False  # response completed before we got the lock: surface queues a new turn
            existing = _ic_slot(self, "_pending_redirect_lock", "_pending_redirect")
            if self._interrupt_requested and not existing:
                return False
            self._pending_redirect = (
                f"{existing}\n\n[Additional user correction]\n{cleaned}" if existing else cleaned
            )
            self._interrupt_requested = True
            wake_interrupt_waiters(self)
            self._interrupt_message = None
            self._turn_user_intervened = True

        # Interrupt only the model request — no fan-out to tool workers / child agents as interrupt() does.
        _execution_thread_id = getattr(self, "_execution_thread_id", None)
        if _execution_thread_id is not None:
            _set_interrupt(True, _execution_thread_id)
            self._interrupt_thread_signal_pending = False
        else:
            self._interrupt_thread_signal_pending = True
        _ic_abort_active_request(self, "redirect_abort", "Failed to abort request for redirect")
        return True

    def _has_pending_redirect(self) -> bool:
        """Return whether an active-turn redirect is waiting to be applied."""
        with _ic_lock(self, "_pending_redirect_lock"):
            return bool(_ic_slot(self, "_pending_redirect_lock", "_pending_redirect"))

    def _drain_pending_redirect(self) -> Optional[str]:
        """Return and clear pending active-turn correction text."""
        with _ic_lock(self, "_pending_redirect_lock"):
            text = _ic_slot(self, "_pending_redirect_lock", "_pending_redirect")
            self._pending_redirect = None
        return text

    def _drain_pending_steer(self) -> Optional[str]:
        """Return the pending steer text (if any) and clear the slot; None when nothing is pending."""
        with _ic_lock(self, "_pending_steer_lock"):
            text = _ic_slot(self, "_pending_steer_lock", "_pending_steer")
            parts = _steer_parts(self)
            _set_steer_parts(self, [])
            for ticket, *_ in parts:
                if ticket is not None:
                    _steer_fates(self)[ticket] = True
            self._steer_last_drain = (text, parts)  # requeue_drained_steer restores its tickets
        notify_steer_read(self, [part[0] for part in parts])
        return text

    def _drain_leftover_steer(self) -> Optional[str]:
        """The turn finalizer's drain: return and clear the ticketless steers (they become the next user
        turn) and keep each ticketed one buffered. A transfer is never a follow-up a restart may discard:
        settlement withdraws it and its admission goes back to its own queue place."""
        with _ic_lock(self, "_pending_steer_lock"):
            parts = _steer_parts(self)
            _set_steer_parts(self, [part for part in parts if part[0] is not None])
            leftover = [part for part in parts if part[0] is None]
            text = "\n".join(part[1] for part in leftover) or None
            self._steer_last_drain = (text, leftover)  # drained_steer_authorship reads who wrote it
        return text

    def withdraw_steer(self, ticket) -> bool:
        """Settle one ``steer(text, ticket=...)`` by identity (the gateway's transfer of a queued prompt):
        True when no drain handed it to the turn, either still buffered (taken out now; every other steer
        stays, whatever its text) or dropped unread; False once a drain consumed it, or for an unknown one."""
        if ticket is None:
            return False
        with _ic_lock(self, "_pending_steer_lock"):
            parts = _steer_parts(self)
            kept = [part for part in parts if part[0] != ticket]
            consumed = _steer_fates(self).pop(ticket, True)
            if len(kept) == len(parts):
                return consumed is False
            _set_steer_parts(self, kept)
        return True

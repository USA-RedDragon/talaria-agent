"""Gateway-side clarify primitive (blocking event-based queue). The agent runs on a worker
thread while the event loop handles the user's reply, so a pending clarify is stored
module-level (same shape as ``tools.approval``) and the agent thread blocks on an ``Event``
until an adapter button callback or the gateway text-intercept resolves it, or the timeout
fires. Adapters render inline buttons (an "Other" row flips the entry into text-capture
mode) or a numbered-list text fallback."""

from __future__ import annotations
import json
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class _ClarifyEntry:
    """One pending clarify request inside a gateway session."""
    clarify_id: str
    session_key: str
    question: str
    choices: Optional[list[str]]
    multi_select: bool = False
    event: threading.Event = field(default_factory=threading.Event)
    response: Optional[str] = None
    awaiting_text: bool = False  # set when user picked "Other" or clarify is open-ended
    # Who may answer it from a chat (``gateway.approval_actor.clarify_refusal``).
    authority: Optional[dict] = None
    subagent: str = ""  # goal of the delegate_task child that asks; "" for the chat's own question
    # How the wait ended, for the card that keeps the question after it: when the user answered and where
    # (``answered_via``: "hub", "telegram", ... as the answering client names itself, "" when it did not), and
    # when the wait ended whatever the way (``ended_at``, epoch seconds; 0 while it waits).
    answered_at: float = 0.0
    answered_via: str = ""
    ended_at: float = 0.0


_lock = threading.RLock()
_entries: dict[str, _ClarifyEntry] = {}  # clarify_id -> entry (button callbacks)
_session_index: dict[str, list[str]] = {}  # session_key -> [clarify_id] FIFO (text intercept, cleanup)

# Per-session askers of subagents (session key -> ``asker(questions, goal) -> reply``): how a child's clarify reaches
# the chat that spawned it. Set by the chat's turn runner while the chat can show a question; a background child
# outlives the turn that started it, so the turn's end keeps it while the chat has live subagents.
_subagent_askers: dict[str, Callable[[list, str], dict]] = {}

# Outcomes for typed clarify replies. Gateway cancels the pending prompt on
# free prose (deadlock break) but keeps it armed for a retryable bad selection.
TEXT_RESOLVED = "resolved"
TEXT_REJECTED_PROSE = "rejected_prose"
TEXT_REJECTED_SELECTION = "rejected_selection"
TEXT_NO_PENDING = "no_pending"
SKIP_WORD = "skip"
SKIPPED = "\x00skipped"
CANCELLED = "\x00cancelled"
# The wait ended because the gateway stopped (a restart's hard interrupt) with the question still open: nobody
# declined it, so the agent is told to ask again, never that it was cancelled.
RESTARTED = "\x00restarted"
RESTART_INTERRUPT_REASONS = frozenset({"gateway restart", "gateway shutdown"})
RESTARTED_NOTICE = "Unanswered because the gateway restarted before you could answer; ask again."


def register(clarify_id: str, session_key: str, question: str, choices: Optional[list[str]],
             multi_select: bool = False, authority: Optional[dict] = None, subagent: str = "") -> _ClarifyEntry:
    """Register a pending clarify request; caller then blocks on ``wait_for_response``.
    Open-ended (no choices) entries start in text mode: the next message IS the response.
    *authority* says who may answer it; default: the current turn's actor, approvers and admins."""
    if authority is None:
        from tools.approval_context import prompt_authority
        authority = prompt_authority()
    entry = _ClarifyEntry(clarify_id, session_key, question, list(choices) if choices else None,
                          bool(multi_select) and bool(choices), awaiting_text=not bool(choices), authority=authority,
                          subagent=str(subagent or ""))
    with _lock:
        _entries[clarify_id] = entry
        _session_index.setdefault(session_key, []).append(clarify_id)
    return entry


def wait_for_response(clarify_id: str, timeout: float) -> Optional[str]:
    """Block until the entry resolves or ``timeout`` (``<= 0`` = unlimited) elapses; None on
    timeout/unknown id. Polls in 1s slices so the inactivity heartbeat keeps firing (a
    single long ``Event.wait`` would let the gateway watchdog kill a live prompt)."""
    with _lock:
        entry = _entries.get(clarify_id)
    if entry is None:
        return None
    try:
        from tools.environments.base import touch_activity_if_due
    except Exception:  # pragma: no cover - optional
        touch_activity_if_due = None
    from tools.interrupt import is_interrupted
    deadline = None if timeout is None or float(timeout) <= 0.0 else time.monotonic() + float(timeout)
    activity_state = {"last_touch": time.monotonic(), "start": time.monotonic()}
    while True:
        remaining = 1.0 if deadline is None else deadline - time.monotonic()
        if remaining <= 0 or entry.event.wait(timeout=min(1.0, remaining)):
            break
        if is_interrupted():
            # /stop or gateway shutdown on this turn's thread: withdraw the prompt the way the
            # approval wait does, or a planned stop sits out the whole clarify timeout and the
            # turn is left started (unknown after restart). A real answer that won the race stays.
            from tools.interrupt import get_interrupt_reason
            with _lock:
                if not entry.event.is_set():
                    entry.response = RESTARTED if get_interrupt_reason() in RESTART_INTERRUPT_REASONS else CANCELLED
            break
        # Periodic activity touch so the gateway's inactivity timeout doesn't kill the agent during long
        # code execution (#10807).
        if touch_activity_if_due is not None:
            touch_activity_if_due(activity_state, "waiting for user clarify response")
    with _lock:
        _entries.pop(clarify_id, None)  # regardless of outcome
        entry.ended_at = entry.ended_at or time.time()
        entry.event.set()  # Timeout also retires shared projections of this waiter.
        ids = _session_index.get(entry.session_key) or []
        if clarify_id in ids:
            ids.remove(clarify_id)
            if not ids:
                _session_index.pop(entry.session_key, None)
    return entry.response


def resolve_gateway_clarify(clarify_id: str, response: str, via: str = "") -> bool:
    """Unblock the waiter on ``clarify_id``; False if already resolved/expired/unknown. ``via`` names the client
    that answered (``"hub"``, ``"telegram"``); it is kept with the time for the card of the answered question."""
    with _lock:
        entry = _entries.get(clarify_id)
        if entry is None or entry.event.is_set():
            return False
        entry.response = str(response) if response is not None else ""
        entry.answered_at = entry.ended_at = time.time()
        entry.answered_via = str(via or "")[:32]
        entry.event.set()
        return True


def get_pending(clarify_id: str) -> Optional[_ClarifyEntry]:
    """The entry for ``clarify_id`` while it is still awaiting an answer, else None (unknown,
    answered, timed out or cleared). Read-only: adapters rendering native choice cards compare it
    by identity with the entry they rendered and read ``session_key`` / ``choices`` /
    ``multi_select`` from it; answering goes through ``resolve_gateway_clarify``."""
    with _lock:
        entry = _entries.get(clarify_id)
        return entry if entry is not None and not entry.event.is_set() else None


def _captures_text(entry: _ClarifyEntry, include_choice_prompts: bool, include_subagent: bool = True) -> bool:
    """Whether a typed message in the chat may answer ``entry``. A subagent's card belongs to the chat, not to a
    running turn: it takes typed text only once it waits for free text, so a message meant for the idle chat is
    never read as the answer to a choice card (and never cancels it as prose)."""
    if entry.subagent:
        return include_subagent and entry.awaiting_text
    return include_choice_prompts or entry.awaiting_text


def get_pending_for_session(session_key: str, *, include_choice_prompts: bool = False,
                            include_subagent: bool = True) -> Optional[_ClarifyEntry]:
    """Oldest pending entry awaiting free text (open-ended, or after "Other");
    ``include_choice_prompts=True`` returns the oldest unresolved entry of any kind (user
    typed at an active choice prompt: resolve it rather than queue a follow-up turn). A subagent's
    entry counts only while it awaits free text; ``include_subagent=False`` leaves them out."""
    with _lock:
        for cid in _session_index.get(session_key) or []:
            entry = _entries.get(cid)
            if entry is not None and _captures_text(entry, include_choice_prompts, include_subagent):
                return entry
        return None


def _match_label(text: str, choices: list[str]) -> Optional[str]:
    """Stripped choice text matching ``text`` case-insensitively, ignoring the '(Recommended)'
    suffix the first choice carries by the time it reaches adapters; None if no match."""
    from tools.clarify_tool import strip_recommended
    wanted = strip_recommended(text).casefold()
    for choice in choices:
        if strip_recommended(str(choice)).casefold() == wanted:
            return str(choice).strip()
    return None


def _split_tokens(text: str) -> Optional[list[str]]:
    """Comma-separated tokens, or space-separated all-numeric tokens ("1 3"); else None."""
    if "," in text:
        return [t.strip() for t in text.split(",") if t.strip()]
    parts = text.split()
    return parts if len(parts) > 1 and all(p.isdigit() for p in parts) else None


def _is_int(text: str) -> bool:
    try:
        int(text)
        return True
    except ValueError:
        return False


def _selection_attempt_tokens(text: str, choices: Optional[list[str]] = None) -> Optional[list[str]]:
    """Tokens when ``text`` looks like a typed selection (bare int, comma list,
    all-numeric space list); None for free prose so the gateway can release the
    clarify. Comma-list labels may span up to the longest choice's word count."""
    stripped = str(text).strip()
    if not stripped:
        return None
    tokens = _split_tokens(stripped)
    if tokens is None:
        digits = stripped.removeprefix("-")
        return [stripped] if digits.isdigit() or _is_int(stripped) else None
    if "," not in stripped or not tokens:
        return tokens or None
    max_words = max(1, max((len(str(c).split()) for c in choices or []), default=1))
    return tokens if all(t.isdigit() or len(t.split()) <= max_words for t in tokens) else None


def _coerce_text_response_detailed(entry: _ClarifyEntry, response: str) -> tuple[Optional[str], Optional[str]]:
    """Map a typed reply to ``(value, None)`` or ``(None, reason)``: ``"invalid_selection"``
    (selection-shaped but out of range/unrecognised — keep the clarify armed for a retry) or
    ``"prose"`` (free text on a native choice prompt — the gateway may cancel and route normally
    so a redirect-to-steer path cannot deadlock behind the waiting tool). Open-ended entries and
    ``awaiting_text`` accept any text; numeric picks and exact labels always resolve; multi-select
    returns a JSON array string (decoded tool-side); one bad token rejects the whole reply."""
    text = str(response).strip()
    is_skip = text.casefold() == SKIP_WORD
    if not entry.choices:
        return (SKIPPED if is_skip else text), None
    if entry.multi_select:
        coerced = _coerce_multi_select_text(entry, text)
        selection_shaped = _selection_attempt_tokens(text, entry.choices) is not None
    else:
        # Out-of-range / non-canonical integer is a failed selection, not prose.
        selection_shaped = _is_int(text)
        idx = int(text) - 1 if selection_shaped else -1
        coerced = entry.choices[idx] if 0 <= idx < len(entry.choices) else _match_label(text, entry.choices)
    if coerced is not None:
        return coerced, None
    if is_skip:
        return SKIPPED, None
    if entry.awaiting_text:
        return text, None
    return None, "invalid_selection" if selection_shaped else "prose"


def _coerce_multi_select_text(entry: _ClarifyEntry, text: str) -> Optional[str]:
    """Parse "1,3" / "1 3" / "staging, prod" into a JSON array of choice labels;
    None when any token is out of range or unrecognised (reject the whole reply)."""
    choices, selected = entry.choices or [], []
    if not text:
        return None
    tokens = _split_tokens(text)
    for token in [text] if tokens is None else tokens:
        if token.isdigit():
            idx = int(token) - 1
            label = str(choices[idx]).strip() if 0 <= idx < len(choices) else None
        else:
            label = _match_label(token, choices)
        if label is None:
            return None
        if label not in selected:
            selected.append(label)
    return json.dumps(selected, ensure_ascii=False) if selected else None


def attempt_text_response(clarify_id: str, response: str, via: str = "") -> str:
    """Try to resolve the entry ``clarify_id`` names from typed text; returns a TEXT_* outcome. A
    reply checked against one question (its requester) never settles another raised meanwhile.
    ``via`` names the client that answered, kept for the question's card."""
    return _attempt_text_response(get_pending(clarify_id), response, via)


def _attempt_text_response(entry: Optional[_ClarifyEntry], response: str, via: str = "") -> str:
    if entry is None:
        return TEXT_NO_PENDING
    coerced, reason = _coerce_text_response_detailed(entry, response)
    if coerced is None:
        return TEXT_REJECTED_SELECTION if reason == "invalid_selection" else TEXT_REJECTED_PROSE
    if resolve_gateway_clarify(entry.clarify_id, coerced, via):
        return TEXT_RESOLVED
    return TEXT_NO_PENDING  # lost a race with a button/callback resolution — no work left


def mark_awaiting_text(clarify_id: str) -> bool:
    """Flip an entry into text-capture mode (user picked 'Other'); False if unknown."""
    with _lock:
        entry = _entries.get(clarify_id)
        if entry is not None:
            entry.awaiting_text = True
        return entry is not None


def has_pending(session_key: str) -> bool:
    """True when this session has at least one pending clarify entry that a typed message may answer."""
    with _lock:
        return any((e := _entries.get(cid)) is not None and _captures_text(e, True)
                   for cid in _session_index.get(session_key) or [])


def clear_session(session_key: str, *, keep_subagent: bool = False) -> int:
    """Drop every pending clarify for a session (``/new``, shutdown, cached-agent eviction) so
    blocked agent threads don't outlive it; returns how many were cancelled. First-writer-wins: an already-set entry was answered for
    real, so it is dropped but its response preserved. The loop stays inside the lock so a button
    callback cannot slip between pop and check; entries go regardless of state so a cleared
    session is never resurrected by late callbacks. ``keep_subagent`` (a turn's end) leaves the questions
    of subagents waiting: a background subagent outlives the turn that started it."""
    with _lock:
        cancelled = 0
        kept: list[str] = []
        for cid in list(_session_index.pop(session_key, []) or []):
            entry = _entries.get(cid)
            if keep_subagent and entry is not None and entry.subagent and not entry.event.is_set():
                kept.append(cid)
                continue
            _entries.pop(cid, None)
            if entry is None or entry.event.is_set():
                continue
            entry.response = CANCELLED
            entry.event.set()
            cancelled += 1
        if kept:
            _session_index[session_key] = kept
    return cancelled


def has_subagent_pending(session_key: str) -> bool:
    """True when a subagent of this session waits on a question."""
    with _lock:
        return any((e := _entries.get(cid)) is not None and e.subagent and not e.event.is_set()
                   for cid in _session_index.get(session_key) or [])


def register_subagent_asker(session_key: str, asker: Callable[[list, str], dict]) -> None:
    """Let the subagents of ``session_key`` ask the user through ``asker(questions, goal)``."""
    with _lock:
        _subagent_askers[session_key] = asker


def unregister_subagent_asker(session_key: str) -> None:
    with _lock:
        _subagent_askers.pop(session_key, None)


def get_subagent_asker(session_key: str) -> Optional[Callable[[list, str], dict]]:
    with _lock:
        return _subagent_askers.get(session_key)


def resolve_clarify_timeout(config: dict) -> int:
    """Clarify timeout (seconds): legacy ``clarify.timeout`` if explicitly set, else
    ``agent.clarify_timeout``, else 90 — the single source of truth for every surface
    (gateway, CLI, TUI). ``<= 0`` is kept verbatim (unlimited); non-numeric -> 90."""
    raw = (config.get("clarify") or {}).get("timeout")
    if raw is None:
        raw = (config.get("agent") or {}).get("clarify_timeout", 90)
    try:
        return int(raw)
    except (TypeError, ValueError):
        return 90


def get_clarify_timeout() -> int:
    """Clarify timeout from config.yaml; 0/negative = unlimited. Default 90: an unanswered
    question frees the turn quickly; a reply typed instead of an answer cancels it at once."""
    try:
        from hermes_cli.config import load_config
        return resolve_clarify_timeout(load_config() or {})
    except Exception:
        return 90

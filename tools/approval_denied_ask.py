"""The user's yes in the chat to a deletion or process control the harness denied.

A deletion or process denial (``approvals.smart_destroy_policy: deny``) tells the agent to ask the user in the
chat. The user's yes there must count on the next try whatever the review model makes of it (a small local model
may deny again or time out). So the denial records, for the session, the exact command (its
``override_key``), the targets the harness could not prove own and the user's messages the chat held then. The
next try of that exact command runs, once, when:

* the user's newest message in the chat (the root chat for a subagent; a queued message too) was written after
  the denial,
* it is a short affirmative ("yes", "go ahead", "ok, do it") with no negation or hedge, and
* the agent's last message before it names every unproven target (a path as written, with ``~`` or ``$HOME``;
  a unit with or without ``.service``; a PID).

Nothing else clears it: another command, a second try, a yes that came before the denial, a reply to a message
that names nothing. A denial with no target the harness could name (the review model alone denied) records
nothing, so the review model decides as before. The record lives in this gateway's memory only.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass

logger = logging.getLogger("tools.approval")

TTL_SECONDS = 6 * 3600
MAX_REPLY_CHARS = 200
_MAX_RECORDS = 256
_NEGATION = re.compile(r"\b(?:no|nope|not|don'?t|do not|never|wait|stop|hold|cancel|later|but|unless|except)\b|\?",
                       re.IGNORECASE)


@dataclass
class _Denied:
    targets: tuple
    seen: Counter
    at: float


_lock = threading.Lock()
_denied: dict[tuple[str, str], _Denied] = {}


def clear() -> None:
    with _lock:
        _denied.clear()


def _key(command: str) -> str:
    from tools.approval import override_key
    return override_key(command)


def _chat(agent) -> tuple[list, list[str]] | None:
    """``(chat messages, the user's queued texts)`` of the chat whose user answers: the root chat for a subagent."""
    from tools import approval_automode as A
    root = A.root_messages_of(agent)
    if root is A._ROOT_UNREADABLE:
        return None
    msgs = root if root is not None else (A._messages_of(agent) or [])
    try:
        sid, db, owner = A.grant_chat(agent)
        pending = A.pending_user_texts(owner, db, sid)
    except Exception as exc:
        logger.debug("denied ask: queued messages unreadable: %s", exc)
        pending = []
    return [m for m in msgs if isinstance(m, dict)], list(pending)


def _user_texts(msgs: list, pending: list[str]) -> list[tuple[int, str]]:
    """``(row index, the user's own words)`` in order; a queued text sits after the last row."""
    from tools import approval_automode as A
    out = [(i, w.strip()) for i, m in enumerate(msgs) if m.get("role") == "user" for w in A._real_words(m) if w.strip()]
    return out + [(len(msgs), t.strip()) for t in pending if t.strip()]


def record(session_key: str, command: str, targets, agent) -> None:
    """Remember a deletion or process denial of ``command`` whose ``targets`` were not proven own."""
    targets = tuple(str(t) for t in (targets or ()) if str(t).strip())
    if not targets or not session_key or not command:
        return
    chat = _chat(agent)
    if chat is None:
        return
    seen = Counter(t for _i, t in _user_texts(*chat))
    with _lock:
        _denied[(session_key, _key(command))] = _Denied(targets, seen, time.time())
        while len(_denied) > _MAX_RECORDS:
            _denied.pop(next(iter(_denied)))


def _affirmative(words: str) -> bool:
    from tools import approval_automode as A
    _quoted, reply = A._quote_of(words)
    reply = reply.strip()
    return (bool(reply) and len(reply) <= MAX_REPLY_CHARS and bool(A._AFFIRM.search(reply))
            and not _NEGATION.search(reply))


def _forms(target: str, home: str) -> list[str]:
    if target.isdigit():
        return [target]
    forms = [target]
    if target.endswith(".service"):
        forms.append(target[:-len(".service")])
    if home and target.startswith(home.rstrip("/") + "/"):
        rest = target[len(home.rstrip("/")):]
        forms += ["~" + rest, "$HOME" + rest, "${HOME}" + rest]
    return forms


def _names(text: str, target: str, home: str) -> bool:
    for form in _forms(target, home):
        for m in re.finditer(re.escape(form), text):
            before = text[m.start() - 1] if m.start() else " "
            after = text[m.end()] if m.end() < len(text) else " "
            if not re.match(r"[\w.@/~$-]", before) and not re.match(r"[\w@-]", after) \
                    and not (after == "." and m.end() + 1 < len(text) and re.match(r"\w", text[m.end() + 1])) \
                    and not (after == "/" and m.end() + 1 < len(text) and re.match(r"[\w.]", text[m.end() + 1])):
                return True
    return False


def _home(agent) -> str:
    try:
        from tools import created_paths
        home = created_paths.device_home(agent)
        if home:
            return home
    except Exception:
        pass
    import os
    return os.environ.get("HOME", "")


def cleared(session_key: str, command: str, agent) -> str | None:
    """The reason the user's yes in the chat clears this exact denied ``command`` now (and the record is used up),
    or None."""
    if not session_key or not command:
        return None
    key = (session_key, _key(command))
    with _lock:
        rec = _denied.get(key)
    if rec is None:
        return None
    if time.time() - rec.at > TTL_SECONDS:
        with _lock:
            _denied.pop(key, None)
        return None
    chat = _chat(agent)
    if chat is None:
        return None
    msgs, pending = chat
    texts = _user_texts(msgs, pending)
    if not texts:
        return None
    at, words = texts[-1]
    if Counter(t for _i, t in texts)[words] <= rec.seen.get(words, 0) or not _affirmative(words):
        return None
    from tools import approval_automode as A
    asked = next((A._text_of(msgs[j]) for j in range(min(at, len(msgs)) - 1, -1, -1)
                  if msgs[j].get("role") == "assistant" and A.handoff_parts(msgs[j]) is None
                  and A._text_of(msgs[j]).strip()), "")
    home = _home(agent)
    if not asked or not all(_names(asked, t, home) for t in rec.targets):
        return None
    with _lock:
        if _denied.pop(key, None) is None:
            return None
    shown = ", ".join(rec.targets[:3])
    logger.info("Smart approval: the user's yes in the chat clears the denied action on %s", shown)
    return f"the user said yes in the chat to the agent's question naming {shown}"

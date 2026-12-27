"""Who wrote a stored ``role:user`` message: the person, or Hermes.

Hermes stores much more than the user's words under ``role="user"``: background results, notices, nudges,
compaction handoffs, skill text, other agents' messages, steer markers. Clients used to tell them apart by
reading the text, one pattern at a time, and every missed pattern showed Hermes' text as the user's own
message. Every user-role row now carries ``display_metadata.authorship``:

* ``{"by": "user"}``: the content is exactly what the person sent (hub, Telegram, CLI, any client).
* ``{"by": "user", "typed_text": "..."}``: the person sent ``typed_text``; Hermes added to it (a steer marker,
  notes, an expansion) or replaced it in ``content``. A client shows ``typed_text`` as the person's message
  and the rest as Hermes' notices.
* ``{"by": "hermes", "kind": "..."}``: Hermes (or a plugin, another agent, a scheduled job) wrote all of it.

The store refuses a fresh user-role row without it when ``HERMES_STRICT_AUTHORSHIP=1`` and otherwise stores
it as Hermes' (``unattributed``), so a missed path can never show as the user's words. Rows written before
this field existed keep none; clients read those as before.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Mapping, MutableMapping, Optional

logger = logging.getLogger(__name__)

AUTHORSHIP = "authorship"
BY_USER = "user"
BY_HERMES = "hermes"
TYPED_TEXT = "typed_text"
STRICT_ENV = "HERMES_STRICT_AUTHORSHIP"

PROCESS_NOTICE = "process_notice"
BATCH_HEADER = "batch_header"
SUBAGENT_RESULT = "subagent_result"
SUBAGENT_TASK = "subagent_task"
AGENT_MESSAGE = "agent_message"
ALERT_NOTICE = "alert_notice"
ALERT_QUEUE = "alert_queue"
CRON = "cron"
NOTE = "note"
SKILL = "skill"
NUDGE = "nudge"
COMPACTION = "compaction"
MODEL_SWITCH = "model_switch"
PERSONALITY_SWITCH = "personality_switch"
AUTO_CONTINUE = "auto_continue"
FAILED_TURN = "failed_turn"
HEARTBEAT = "heartbeat"
GOAL = "goal"
KANBAN = "kanban"
WAKE = "wake"
LEFTOVERS_REVIEW = "leftovers_review"
LEFTOVERS_GATE = "leftovers_gate"
PLUGIN = "plugin"
IMPORTED = "imported"
HIDDEN = "hidden"
TOOL_RESULT = "tool_result"
MIRROR = "mirror"
UNATTRIBUTED = "unattributed"
SLASH_COMMAND = "slash_command"
LIFECYCLE_NOTICE = "lifecycle_notice"

KINDS = frozenset({
    PROCESS_NOTICE, BATCH_HEADER, SUBAGENT_RESULT, SUBAGENT_TASK, AGENT_MESSAGE, CRON, NOTE, SKILL, NUDGE,
    COMPACTION, MODEL_SWITCH, PERSONALITY_SWITCH, AUTO_CONTINUE, FAILED_TURN, HEARTBEAT, GOAL, KANBAN, WAKE,
    PLUGIN, IMPORTED, HIDDEN, TOOL_RESULT, MIRROR, UNATTRIBUTED, LEFTOVERS_REVIEW,
    LEFTOVERS_GATE, SLASH_COMMAND, LIFECYCLE_NOTICE, ALERT_NOTICE, ALERT_QUEUE,
})

# Display kinds of rows whose words the user typed (Hermes wraps or expands them; the row keeps them).
TYPED_DISPLAY_KINDS = frozenset({"steer", "skill_invocation", "content_refused"})
_DISPLAY_KIND_TO_KIND = {
    "internal_notification": NOTE,
    "process_complete": PROCESS_NOTICE,
    "async_delegation_complete": SUBAGENT_RESULT,
    "model_switch": MODEL_SWITCH,
    "personality_switch": PERSONALITY_SWITCH,
    "auto_continue": AUTO_CONTINUE,
    "failed_turn": FAILED_TURN,
    "tool_result": TOOL_RESULT,
    "hidden": HIDDEN,
    "slash_command": SLASH_COMMAND,
    "lifecycle_notice": LIFECYCLE_NOTICE,
}


class AuthorshipMissing(RuntimeError):
    """A fresh user-role row reached the store without ``display_metadata.authorship`` (strict mode)."""


def strict() -> bool:
    """``HERMES_STRICT_AUTHORSHIP=1``: every fresh user-role row needs authorship. ``=product``: only rows
    Hermes' own code writes (a test that stores a raw row itself, as old data, is let through)."""
    mode = os.environ.get(STRICT_ENV)
    if mode == "product":
        return not _written_by_a_test()
    return mode == "1"


def _written_by_a_test() -> bool:
    import sys
    frame = sys._getframe(2)
    while frame is not None:
        name = frame.f_code.co_filename.replace("\\", "/")
        base = name.rsplit("/", 1)[-1]
        if not (base.startswith("hermes_state") or name.endswith("agent/authorship.py")):
            return "/tests/" in name
        frame = frame.f_back
    return False


def typed(text: Any = None) -> dict[str, Any]:
    """The person sent this. ``text``: what they sent, when the stored content may differ from it."""
    out: dict[str, Any] = {"by": BY_USER}
    if isinstance(text, str):
        out[TYPED_TEXT] = text
    return out


def injected(kind: str) -> dict[str, Any]:
    """Hermes wrote this row; ``kind`` names what it is."""
    return {"by": BY_HERMES, "kind": kind if kind in KINDS else NOTE}


def kind_for_display_kind(display_kind: Any) -> Optional[str]:
    """The injected kind of a non-typed display kind, or None for a typed one (or none)."""
    if not isinstance(display_kind, str) or not display_kind or display_kind in TYPED_DISPLAY_KINDS:
        return None
    return _DISPLAY_KIND_TO_KIND.get(display_kind, NOTE)


def for_display_kind(display_kind: Any, typed_text: Any = None) -> dict[str, Any]:
    """Authorship of a turn row from its display kind: typed when the kind is a typed one or none."""
    kind = kind_for_display_kind(display_kind)
    return injected(kind) if kind else typed(typed_text)


def normalize(value: Any) -> Optional[dict[str, Any]]:
    """A well-formed authorship dict, or None."""
    if not isinstance(value, Mapping):
        return None
    if value.get("by") == BY_USER:
        out: dict[str, Any] = {"by": BY_USER}
        if isinstance(value.get(TYPED_TEXT), str):
            out[TYPED_TEXT] = value[TYPED_TEXT]
        return out
    if value.get("by") == BY_HERMES:
        kind = value.get("kind")
        return {"by": BY_HERMES, "kind": kind if kind in KINDS else NOTE}
    return None


def authorship_of(message: Any) -> Optional[dict[str, Any]]:
    metadata = message.get("display_metadata") if isinstance(message, Mapping) else None
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except ValueError:
            return None
    return normalize(metadata.get(AUTHORSHIP)) if isinstance(metadata, Mapping) else None


def is_typed(message: Any) -> bool:
    found = authorship_of(message)
    return found is not None and found["by"] == BY_USER


def stamp(message: MutableMapping[str, Any], authorship: Mapping[str, Any]) -> MutableMapping[str, Any]:
    """Set *message*'s authorship (a new ``display_metadata`` dict; the old one is never mutated)."""
    value = normalize(authorship)
    if value is None:
        raise ValueError(f"not an authorship: {authorship!r}")
    metadata = message.get("display_metadata")
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except ValueError:
            metadata = None
    message["display_metadata"] = {**(metadata if isinstance(metadata, Mapping) else {}), AUTHORSHIP: value}
    return message


def stamp_missing(message: MutableMapping[str, Any], authorship: Mapping[str, Any]) -> MutableMapping[str, Any]:
    """Stamp only when *message* carries no authorship yet."""
    if authorship_of(message) is None:
        stamp(message, authorship)
    return message


def complete_typed_text(message: MutableMapping[str, Any], *candidates: Any) -> None:
    """A typed row with no ``typed_text`` yet records the first text candidate (what the person sent, before
    Hermes adds to the content). The store drops it again when the content stayed exactly that."""
    found = authorship_of(message)
    if found is None or found["by"] != BY_USER or TYPED_TEXT in found:
        return
    for candidate in candidates:
        text = _flat_text(candidate)
        if text is not None:
            stamp(message, typed(text))
            return


def call_turn(run: Any, *args: Any, user_authorship: Mapping[str, Any], **kwargs: Any) -> Any:
    """``run(*args, user_authorship=..., **kwargs)`` (an agent's ``run_conversation``); a runner that takes no
    ``user_authorship`` (an older agent, a test double) gets the call without it."""
    if _names(run, "user_authorship"):
        kwargs["user_authorship"] = dict(user_authorship)
    return run(*args, **kwargs)


def _names(fn: Any, param: str) -> bool:
    """Whether *fn* declares *param* by name (a ``**kwargs`` catch-all or a mock does not count)."""
    import inspect
    try:
        found = inspect.signature(fn).parameters.get(param)
    except (TypeError, ValueError):
        return False
    return found is not None and found.kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)


def call_steer(steer: Any, text: str, authorship: Mapping[str, Any], **kwargs: Any) -> Any:
    """``steer(text, authorship=..., **kwargs)``; a steer that takes no authorship (an older seam) gets the
    text alone, and the row it becomes is then stored as Hermes' (``unattributed``)."""
    if _names(steer, "authorship"):
        return steer(text, authorship=dict(authorship), **kwargs)
    return steer(text, **kwargs)


def user_row(content: Any, authorship: Mapping[str, Any], **fields: Any) -> dict[str, Any]:
    """A new ``role:user`` message dict carrying *authorship*."""
    row: dict[str, Any] = {"role": "user", "content": content, **fields}
    return stamp(row, authorship)  # type: ignore[return-value]


def metadata(authorship: Mapping[str, Any], base: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """``display_metadata`` (*base* plus *authorship*) for a store call that takes it as an argument."""
    value = normalize(authorship)
    if value is None:
        raise ValueError(f"not an authorship: {authorship!r}")
    return {**(base or {}), AUTHORSHIP: value}


def _flat_text(content: Any) -> Optional[str]:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [p.get("text") for p in content if isinstance(p, Mapping) and isinstance(p.get("text"), str)]
        return "\n".join(parts)
    return None


def merged(first: Optional[Mapping[str, Any]], first_text: Any, second: Optional[Mapping[str, Any]], second_text: Any) -> Optional[dict[str, Any]]:
    """Authorship of one row made of two joined rows (the alternation repair welds a user;user run, text one
    after the other). The person's words stay the person's and nothing Hermes wrote becomes theirs: any
    typed part makes the row typed, with ``typed_text`` the typed parts alone; machine parts alone make a
    machine row of their one kind (``note`` when they differ). None when either part has none (a row from
    before authorship: the client reads the row as it did)."""
    one, two = normalize(first), normalize(second)
    if one is None or two is None:
        return None
    typed_parts = []
    for found, text in ((one, first_text), (two, second_text)):
        if found["by"] == BY_USER:
            part = found.get(TYPED_TEXT, _flat_text(text))
            if part:
                typed_parts.append(part)
    if any(f["by"] == BY_USER for f in (one, two)):
        return typed("\n\n".join(typed_parts))
    kinds = {one["kind"], two["kind"]}
    return injected(kinds.pop() if len(kinds) == 1 else NOTE)


def settle(message: MutableMapping[str, Any], *, fresh: bool) -> Optional[dict[str, Any]]:
    """Called by the store for every user-role row it inserts. A ``typed_text`` equal to the content is
    dropped (the content says it). A fresh row without authorship raises in strict mode and is otherwise
    stored as Hermes' (``unattributed``): the return value is then the ``display_metadata`` the row is stored
    with, and the caller's dict is left as it was. A copy of a stored row written before authorship existed
    is left as it was: its clients read it as before."""
    found = authorship_of(message)
    if found is None:
        if not fresh:
            return None
        if strict():
            raise AuthorshipMissing(
                f"user-role row without display_metadata.authorship: {str(message.get('content'))[:120]!r}")
        logger.warning("Stored a user-role row without authorship as Hermes' own: %.120r", message.get("content"))
        return stamp({"display_metadata": message.get("display_metadata")}, injected(UNATTRIBUTED))["display_metadata"]
    if found["by"] == BY_USER and TYPED_TEXT in found and found[TYPED_TEXT] == _flat_text(message.get("content")):
        found = {"by": BY_USER}
    if authorship_of(message) != found or not isinstance(message.get("display_metadata"), Mapping):
        stamp(message, found)
    return None

"""A turn that has nothing to say may end with no text and no tool call.

Two shapes end this way without being a model failure:

* a wake: the turn's input is a message from another agent, a background process result or a
  background subagent result, and the model has not run a tool yet. Whether to act on it is the
  model's call; "nothing to do" is a valid answer.
* an ``agent_send`` round: the model sent its message and has nothing more to add. The send's own
  result ("delivered") is the whole outcome.
* a background ``delegate_task`` round: the result says "Results are delivered only after you END YOUR
  TURN", so a model with nothing else to do may end with no text instead of a one-line status.

A steer (``agent.steer``) never needs a tool call to be read: it is drained before every request, and one
that arrives after the last request comes back as ``pending_steer`` and starts the next turn. A quiet end
keeps that path (see tests/agent/test_quiet_end.py).

Both used to take the empty-response ladder (a "you returned an empty response, continue" nudge,
then retries, then a "no reply" error bubble), so models learned to end such turns with a harmless
tool call such as ``execute_code print("ok")``. ``quiet_end_allowed`` names the two shapes so the
ladder can accept an empty reply there.
"""

from __future__ import annotations

import re
from typing import Any

QUIET_END_EXIT_REASON = "quiet_end"

# What opens the input of a machinery wake (after an optional gateway timestamp line): an agent message,
# a background process result, heartbeat or watch match, an async delegation result or batch of them.
_WAKE_RE = re.compile(
    r"\[(?:Agent message am_|ASYNC DELEGATION|Background process |IMPORTANT: (?:Background process |\d+ background |"
    r"\d+ async))")
_QUIET_AFTER_TOOLS = frozenset({"agent_send"})
_BACKGROUND_LAUNCH_TOOLS = frozenset({"delegate_task"})


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(p.get("text") or "") for p in content
            if isinstance(p, dict) and p.get("type") in ("text", "input_text")
        )
    return ""


def is_wake_text(text: str) -> bool:
    head = text.lstrip()
    if _WAKE_RE.match(head):
        return True
    first, _, rest = head.partition("\n")
    # a gateway timestamp or note line in front of the wake header
    return first.startswith("[") and first.endswith("]") and bool(_WAKE_RE.match(rest.lstrip()))


def _calls(msg: dict) -> list[tuple[str, str]]:
    """``(tool call id, tool name)`` of an assistant row."""
    out = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") if isinstance(tc, dict) else getattr(tc, "function", None)
        name = fn.get("name") if isinstance(fn, dict) else getattr(fn, "name", None)
        cid = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
        out.append((str(cid or ""), str(name or "")))
    return out


def _is_background_launch(result: Any) -> bool:
    """A delegate_task result that dispatched or queued a background run."""
    text = _text(result)
    return '"mode": "background"' in text.replace('":"', '": "') and any(
        f'"status": "{s}"' in text.replace('":"', '": "') for s in ("dispatched", "queued"))


def quiet_end_allowed(messages: list[dict[str, Any]]) -> bool:
    """True when an empty reply may end the turn quietly (see the module docstring)."""
    # Only rows of this turn count: stop at its input, the last user row that is not recovery scaffolding.
    i = len(messages) - 1
    while i >= 0:
        m = messages[i]
        if m.get("role") == "user" and not m.get("_empty_recovery_synthetic") and m.get("display_kind") != "steer":
            break
        i -= 1
    if i < 0:
        return False
    rows = messages[i + 1:]
    last_round = next((k for k in range(len(rows) - 1, -1, -1)
                       if rows[k].get("role") == "assistant" and rows[k].get("tool_calls")), None)
    if last_round is None:
        return is_wake_text(_text(messages[i].get("content")))
    calls = _calls(rows[last_round])
    if not calls:
        return False
    results = {r.get("tool_call_id"): r.get("content") for r in rows[last_round + 1:] if r.get("role") == "tool"}
    for cid, name in calls:
        if name in _QUIET_AFTER_TOOLS:
            continue
        if name in _BACKGROUND_LAUNCH_TOOLS and _is_background_launch(results.get(cid)):
            continue
        return False
    return True

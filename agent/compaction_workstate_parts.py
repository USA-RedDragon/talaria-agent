"""The structured parts of the compaction work state that are read from the transcript.

A summary model may drop what a long task depends on: the ordered plan the agent wrote and its gates ("no X
before Y"), the open items it listed, the questions it asked the user and is waiting on, the tools it built
(and what each is for), the results its subagents sent back. Each part is found by code in the transcript
before the compaction, kept as data (:class:`Parts`), rendered into the work-state block, and parsed back
from that block at the next compaction, so a part survives any number of compactions until a newer one
replaces it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from session_rules.turns import is_compaction_summary_message

PLAN_MAX_CHARS = 3000
OPEN_MAX_CHARS = 2000
QUESTION_MAX_CHARS = 500
MAX_QUESTIONS = 3
BUILT_MAX = 12
PURPOSE_MAX_CHARS = 200
RESULT_MAX_CHARS = 500
MAX_RESULTS = 40

L_PLAN = ("Your plan as you last wrote it out (verbatim; its current step and its gates still bind you unless "
          "you changed them later):")
L_OPEN = "Open items you listed (verbatim, your newest such list):"
L_QUESTIONS = ("Questions you asked the user and were waiting on (newest last; check whether a later user message "
               "answered each before acting on it):")
L_BUILT = ("Files you wrote in this session (newest first; each line is the file's own first line, so use the "
           "tools you built for what they say they are for):")
L_RESULTS = "Subagent results that came in (newest last, clipped; written by subagents, not by the user):"
LABELS = (L_PLAN, L_OPEN, L_QUESTIONS, L_BUILT, L_RESULTS)

_NUMBERED = re.compile(r"^\s*\d+[.)]\s+\S", re.MULTILINE)
_PLAN_WORD = re.compile(r"\b(plan|step|gate|gates|order|ordered)\b", re.IGNORECASE)
_OPEN_HEAD = re.compile(r"^.*\b(open|pending|remaining|outstanding|unresolved|audit|not done)\b[^\n]*:\s*$",
                        re.IGNORECASE | re.MULTILINE)
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+\S", re.MULTILINE)
_ASKS = re.compile(r"\b(waiting (?:for|on) your|your (?:answer|go|ok|okay|yes|decision|call)|yes or no|shall i|"
                   r"may i|should i|do you want|can i)\b", re.IGNORECASE)


@dataclass
class Parts:
    plan: str = ""
    open_items: str = ""
    questions: list[str] = field(default_factory=list)
    built: list[str] = field(default_factory=list)       # "path: first line"
    results: list[str] = field(default_factory=list)

    def render(self) -> list[str]:
        out = []
        if self.plan:
            out.append(f"{L_PLAN}\n{self.plan}")
        if self.open_items:
            out.append(f"{L_OPEN}\n{self.open_items}")
        for label, items in ((L_QUESTIONS, self.questions), (L_BUILT, self.built), (L_RESULTS, self.results)):
            if items:
                out.append(label + "\n" + "\n".join("- " + i.replace("\n", " ") for i in items))
        return out


def _clip(text: str, limit: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit].rstrip() + " …(cut)"


def _text(msg: dict[str, Any]) -> str:
    from agent.conversation_compression import _message_text

    return _message_text(msg) or ""


def is_plan(text: str) -> bool:
    return len(_NUMBERED.findall(text)) >= 3 and bool(_PLAN_WORD.search(text))


def open_list(text: str) -> bool:
    head = _OPEN_HEAD.search(text)
    return bool(head) and len(_BULLET.findall(text[head.end():])) >= 2


def _purpose(content: str) -> str:
    for line in (content or "").splitlines():
        line = line.strip().strip('"\'').lstrip("#/;* ").strip()
        if line and not line.startswith("!"):
            return _clip(line, PURPOSE_MAX_CHARS)
    return ""


def _is_subagent_result(msg: dict[str, Any]) -> bool:
    from session_rules.authorship import SUBAGENT_RESULT, authorship_of

    found = authorship_of(msg)
    return bool(found) and found.get("kind") == SUBAGENT_RESULT


_DELEGATION = re.compile(r"^\[ASYNC DELEGATION COMPLETE — (deleg_[0-9a-f]+)(?:-\d+)?\]")
_TASK = re.compile(r"^--- [^\n ]+ TASK (\d+)/\d+.*?  \(status=([^,)]+)([^\n]*)\) ---\n", re.MULTILINE | re.DOTALL)


def _result_lines(text: str) -> list[str]:
    chunks = re.split(r"(?m)(?=^\[ASYNC DELEGATION COMPLETE — )", text)
    lines = []
    for chunk in chunks:
        if match := _DELEGATION.match(chunk):
            lines.extend(_completion_lines(chunk, match[1]))
    return lines or [_clip(text, RESULT_MAX_CHARS)]


def _completion_lines(text: str, delegation: str) -> list[str]:
    tasks = list(_TASK.finditer(text))
    lines = []
    for i, task in enumerate(tasks):
        end = tasks[i + 1].start() if i + 1 < len(tasks) else len(text)
        body = re.sub(r"^Ran on [^\n]+\n", "", text[task.end():end])
        body = body.partition("\nFull live transcript (")[0]
        status = "truncated" if "TRUNCATED" in task[3] else task[2]
        owner = re.search(r", owner=([\w-]+)", task[3])
        prefix = f"{owner[1]} " if owner else ""
        key = f"{prefix}{delegation} task_index={int(task[1]) - 1} {status}"
        lines.append(f"{key}: " + _clip(" ".join(body.split()), 300))
    if lines:
        return lines
    before, sep, result = text.partition("--- RESULT ---")
    if sep:
        return [f"{delegation} {before.splitlines()[-1]}: " + _clip(" ".join(result.split()), 300)]
    return [_clip(text, RESULT_MAX_CHARS)]


def _attached_results(messages: list[dict[str, Any]], parent_agent: Any) -> dict[str, list[str]]:
    from agent.background_notices import NOTICE_LEAD

    if parent_agent is None or not any(isinstance(m, dict) and m.get("role") == "tool" and NOTICE_LEAD in _text(m)
                                for m in messages):
        return {}
    from tools.async_delegation import recent_task_results
    try:
        rows = recent_task_results(parent_agent, limit=MAX_RESULTS)
    except Exception:  # health: allow BLE001 -- missing receipts must not lose the rest of the handoff
        import logging
        logging.getLogger(__name__).warning("Could not recover attached subagent results", exc_info=True)
        return {}
    by_id: dict[str, list[str]] = {}
    for r in rows:
        key = f"{r['subagent_id']} {r['delegation_id']} task_index={r['task_index']} {r['status']}"
        by_id.setdefault(r["delegation_id"], []).append(f"{key}: {r['summary']}")
    return by_id


def from_messages(messages: list[dict[str, Any]], *, parent_agent: Any = None) -> Parts:
    """The parts as the transcript *messages* states them (newest wins)."""
    import json

    attached = _attached_results(messages, parent_agent)
    parts = Parts()
    built: dict[str, str] = {}
    later_user = False
    for msg in reversed(messages):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "assistant" and not is_compaction_summary_message(msg):
            text = _text(msg)
            if text:
                if not parts.plan and is_plan(text):
                    parts.plan = _clip(text, PLAN_MAX_CHARS)
                if not parts.open_items and open_list(text) and text.strip() != parts.plan.strip():
                    parts.open_items = _clip(text, OPEN_MAX_CHARS)
                if len(parts.questions) < MAX_QUESTIONS and "?" in text and _ASKS.search(text):
                    asked = [s for s in re.split(r"(?<=[.!?])\s+", text) if "?" in s] or [text]
                    q = _clip(" ".join(asked), QUESTION_MAX_CHARS)
                    parts.questions.insert(0, q + (" (a user message came after this)" if later_user else ""))
            for tc in msg.get("tool_calls") or []:
                fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
                if fn.get("name") != "write_file":
                    continue
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except ValueError:
                    continue
                path = str(args.get("path") or "").strip()
                if path and path not in built and len(built) < BUILT_MAX:
                    built[path] = _purpose(str(args.get("content") or ""))
        elif role == "tool" and attached and len(parts.results) < MAX_RESULTS:
            from agent.background_notices import NOTICE_LEAD
            tail = _text(msg).partition(NOTICE_LEAD)[2]
            for line in reversed(tail.splitlines()):
                if match := _DELEGATION.match(line):
                    for result in reversed(attached.get(match[1], [])):
                        if result not in parts.results and len(parts.results) < MAX_RESULTS:
                            parts.results.insert(0, result)
        elif role == "user":
            if _is_subagent_result(msg):
                if len(parts.results) < MAX_RESULTS:
                    for result in reversed(_result_lines(_text(msg))):
                        if result not in parts.results and len(parts.results) < MAX_RESULTS:
                            parts.results.insert(0, result)
            else:
                from agent.conversation_compression import _is_real_user_message

                if _is_real_user_message(msg):
                    later_user = True
    parts.built = [f"{p}: {purpose}" if purpose else p for p, purpose in built.items()]
    return parts


def parse(block_body: str) -> Parts:
    """The parts a rendered work-state block carries (the inverse of :meth:`Parts.render`)."""
    found = sorted((block_body.find(label), label) for label in LABELS if label in block_body)
    parts = Parts()
    for n, (start, label) in enumerate(found):
        end = found[n + 1][0] if n + 1 < len(found) else len(block_body)
        body = block_body[start + len(label):end].strip()
        # A section ends at the next blank-line-separated section of the block (request, processes, ...).
        for other in ("\n\nCurrent request (", "\n\nYour last message before", "\n\nBackground processes",
                      "\n\nSubagents still running", "\n\nThe goal set for this chat"):
            cut = body.find(other)
            body = body[:cut].strip() if cut >= 0 else body
        items = [line[2:].strip() for line in body.splitlines() if line.startswith("- ")]
        if label == L_PLAN:
            parts.plan = body
        elif label == L_OPEN:
            parts.open_items = body
        elif label == L_QUESTIONS:
            parts.questions = items
        elif label == L_BUILT:
            parts.built = items
        elif label == L_RESULTS:
            parts.results = items
    return parts


def merge(new: Parts, old: Parts) -> Parts:
    """*new* (from the transcript) over *old* (the previous block): a part the transcript no longer states is
    carried from the previous block; lists keep their newest entries."""
    def _list(a: list[str], b: list[str], cap: int, newest_first: bool) -> list[str]:
        seen, out = set(), []
        for item in (a + b if newest_first else b + a):
            key = item.split(" (a user message came after this)")[0]
            if key not in seen:
                seen.add(key)
                out.append(item)
        return out[:cap] if newest_first else out[-cap:]

    return Parts(
        plan=new.plan or old.plan,
        open_items=new.open_items or old.open_items,
        questions=_list(new.questions, old.questions, MAX_QUESTIONS, newest_first=False),
        built=_list(new.built, old.built, BUILT_MAX, newest_first=True),
        results=_list(new.results, old.results, MAX_RESULTS, newest_first=False),
    )


def drop_kept(parts: Parts, kept_text: str) -> Parts:
    """Leave out what the new context still holds whole (the model sees it there)."""
    return Parts(
        plan="" if parts.plan and parts.plan.replace(" …(cut)", "") in kept_text else parts.plan,
        open_items="" if parts.open_items and parts.open_items.replace(" …(cut)", "") in kept_text
        else parts.open_items,
        questions=parts.questions, built=parts.built,
        results=[r for r in parts.results if r.replace(" …(cut)", "") not in kept_text],
    )

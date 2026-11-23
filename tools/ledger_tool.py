"""``ledger`` tool: read and amend the decision ledger (``compression.decision_ledger_chars``).

Hermes fills the ledger by rule at each compaction (agent/decision_ledger.py). The agent adds what a rule
cannot see (a decision it settled with the user in prose, a question it is waiting on, work it started
outside ``delegate_task``) and closes entries that are done. The tool result itself is the record: the next
compaction reads it back from the transcript, so the tool keeps no state of its own. Agent entries are
labeled ``AGENT`` and never count as the user's approval.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from agent import decision_ledger as dl

LEDGER_SCHEMA = {
    "name": "ledger",
    "description": (
        "Read or amend the decision ledger that survives compaction. Hermes keeps it outside the summary and "
        "re-attaches it verbatim after every compaction. It records the user's approvals and answers (with the question each answered), dispatched "
        "work with ids, tags and releases, and questions waiting on the user. Actions: list (current entries), "
        "add (record something no rule captures: a decision settled in prose, a question you are waiting on, "
        "work you started; kind and text), close (an entry that is done or answered, or a rule or fact of the "
        "user's that the user withdrew; id and optional note), "
        "search (entries moved to the archive file; query). Entries you add are marked as yours, not the "
        "user's: never record an approval the user did not give in their own words."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["list", "add", "close", "search"]},
            "kind": {"type": "string", "enum": list(dl.AGENT_KINDS), "description": "For add."},
            "text": {"type": "string", "description": "For add: one line, exact names, ids and values."},
            "id": {"type": "string", "description": "For close: the entry id, such as L1a2b3c."},
            "note": {"type": "string", "description": "For close: how it ended."},
            "query": {"type": "string", "description": "For search: words to find."},
        },
        "required": ["action"],
    },
}


def check_ledger_requirements() -> bool:
    """Offered only while ``compression.decision_ledger_chars`` is above 0."""
    try:
        from hermes_cli.config import load_config

        compression = (load_config() or {}).get("compression") or {}
        return int(compression.get("decision_ledger_chars") or 0) > 0
    except Exception:
        return False


def _search(ledger: dl.Ledger, query: str) -> list[str]:
    words = [w.lower() for w in query.split() if w.strip()]
    lines = [e.render() for e in ledger.entries]
    if ledger.archive_path:
        try:
            lines += Path(ledger.archive_path).read_text(encoding="utf-8").splitlines()
        except OSError:
            pass
    return [ln for ln in lines if all(w in ln.lower() for w in words)][:50]


def ledger_tool(
    action: str, kind: Optional[str] = None, text: Optional[str] = None, id: Optional[str] = None,  # noqa: A002
    note: Optional[str] = None, query: Optional[str] = None, messages: Optional[list] = None,
    tool_call_id: Optional[str] = None, agent: Any = None,
) -> str:
    ledger = dl.current(list(messages or []))
    if action == "list":
        return json.dumps({"ok": True, "ledger_text": dl.render(ledger) or "(the ledger is empty)"}, ensure_ascii=False)
    if action == "search":
        if not (query or "").strip():
            return json.dumps({"ok": False, "error": "search needs a query"})
        return json.dumps({"ok": True, "matches": _search(ledger, query or "")}, ensure_ascii=False)
    if action == "add":
        body = " ".join((text or "").split())
        if not body:
            return json.dumps({"ok": False, "error": "add needs text"})
        k = kind if kind in dl.AGENT_KINDS else "note"
        entry = {"id": dl.entry_id("agent", tool_call_id or body, body), "kind": k, "text": body[:600],
                 "status": "open" if k in ("question", "dispatch") else ""}
        return json.dumps({"ok": True, "ledger": {"op": "add", "entry": entry},
                           "note": f"recorded as {entry['id']} (an agent note, not the user's words)"},
                          ensure_ascii=False)
    if action == "close":
        op = {"op": "close", "id": (id or "").strip(), "note": (note or "").strip()}
        error = dl.apply_op(ledger, op)
        if error:
            return json.dumps({"ok": False, "error": error})
        result: dict[str, Any] = {"ok": True, "ledger": op}
        if agent is not None:
            from agent import pinned_rules

            try:
                if pinned_rules.refresh(agent, list(messages or []), op):
                    result["note"] = "it left the user's standing rules in the system prompt"
            except Exception:
                pass
        return json.dumps(result, ensure_ascii=False)
    return json.dumps({"ok": False, "error": f"unknown action {action!r}"})


from tools.registry import registry  # noqa: E402

registry.register(
    name="ledger", toolset="todo", schema=LEDGER_SCHEMA, check_fn=check_ledger_requirements,
    handler=lambda args, **kw: ledger_tool(
        action=args.get("action", "list"), kind=args.get("kind"), text=args.get("text"), id=args.get("id"),
        note=args.get("note"), query=args.get("query"), messages=kw.get("messages"),
        tool_call_id=kw.get("tool_call_id")),
    emoji="📒")

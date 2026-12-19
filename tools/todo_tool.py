"""Todo tool: revisioned task list for multi-step work. State lives on the AIAgent (one per
session), is stored in state.db on every write (tools/todo_durable.py), is re-injected after
context compression, and every write bumps a monotonic revision so UI clients can reject stale
updates. One ``todo_list`` tool: pass ``todos`` to write, omit to read; every call returns the
full list. Items nest to any depth (``parent``), carry ``notes`` and an optional ``owner`` (a
subagent id). No system-prompt mutation."""

import json
from typing import Any, Dict, List, Optional

VALID_STATUSES = {"pending", "in_progress", "blocked", "completed", "cancelled"}
# Status order of the summary counts.
STATUS_ORDER = ("pending", "in_progress", "blocked", "completed", "cancelled")
# The list is re-read after every compression (format_for_injection), so unbounded
# content/count would defeat the compression it rides through. Caps apply equally to
# model-authored items and caller-replayed API history.
MAX_TODO_CONTENT_CHARS = 4000
MAX_TODO_NOTES_CHARS = 4000
MAX_TODO_OWNER_CHARS = 128
MAX_TODO_ITEMS = 1000
# Notes shown per item in the post-compaction snapshot (the full notes stay in the list).
_INJECTED_NOTES_CHARS = 400
# Max single todo tool-result payload accepted during history hydration, so a forged
# oversized result is dropped before parsing (AIAgent._hydrate_todo_store).
MAX_TODO_RESULT_CHARS = 512_000
_TRUNCATION_MARKER = "… [truncated]"
# Persisted as ordinary message content; ContextCompressor keys on this stable header to
# tell the synthetic post-compaction row from a real user message.
TODO_INJECTION_HEADER = "[Your active task list was preserved across context compression]"
_STATUS_MARKERS = {"completed": "[x]", "in_progress": "[>]", "pending": "[ ]", "cancelled": "[~]",
                   "blocked": "[!]"}
_ACTIVE_STATUSES = {"pending", "in_progress", "blocked"}


class TodoStore:
    """In-memory todo list, one per AIAgent. List position is priority; items are
    ``{id, content, status, parent?, notes?, owner?}``: ``parent`` nests a subtask (any depth),
    ``owner`` names the subagent working the item."""

    def __init__(self):
        self._items: list[dict[str, str]] = []
        self._revision = 0

    def _fresh_items(self, todos: list[dict[str, Any]]) -> list[dict[str, str]]:
        """Validate, dedupe and order a whole new list (replace / restore)."""
        return self._normalize_order([self._validate(t) for t in self._dedupe_by_id(todos)])

    def write(self, todos: list[dict[str, Any]], merge: bool = False) -> list[dict[str, str]]:
        """Replace the list (default) or merge by id; returns the full list after writing.
        Raises ValueError (leaving the list untouched) if any item is invalid."""
        before = self.read()
        try:
            if merge:
                self._merge(todos)
            else:
                self._items = self._fresh_items(todos)
            self._check_one_in_progress_per_owner(self._items)
        except ValueError:
            self._items = before  # rejected write must not leave a partial list behind
            raise
        self._settle()
        if self._items != before:
            self._revision += 1
        return self.read()

    def _settle(self) -> None:
        """Trim and sanitize the list; shared by write() and restore() so a restored snapshot can't
        carry a dangling parent or cycle that hides its items from format_for_injection."""
        del self._items[MAX_TODO_ITEMS:]  # keep the priority head; replays can't grow unbounded
        self._sanitize_parents(self._items)

    def _merge(self, todos: list[dict[str, Any]]) -> None:
        """Update existing items only in the fields provided; append new ones (validated)."""
        existing = {item["id"]: item for item in self._items}
        for t in self._dedupe_by_id(todos):
            item_id = str(t.get("id", "")).strip()
            if not item_id:
                continue  # can't merge without an id
            cur = existing.get(item_id)
            if cur is None:
                validated = self._validate(t)
                existing[validated["id"]] = validated
                self._items.append(validated)
                continue
            if t.get("content"):
                cur["content"] = self._cap_content(str(t["content"]).strip())
            if t.get("status") and str(t["status"]).strip().lower() in VALID_STATUSES:
                cur["status"] = str(t["status"]).strip().lower()
            if "parent" in t:
                parent = str(t["parent"] or "").strip()
                if parent:
                    cur["parent"] = parent
                else:
                    cur.pop("parent", None)
            if "owner" in t and self._cap_owner(str(t["owner"] or "").strip()) != cur.get("owner", ""):
                cur.pop("ended", None)  # another lane (or the parent itself) took the item over
            for key, cap in (("notes", self._cap_notes), ("owner", self._cap_owner), ("ended", self._cap_notes)):
                if key in t:
                    value = cap(str(t[key] or "").strip())
                    if value:
                        cur[key] = value
                    else:
                        cur.pop(key, None)
        # Rebuild preserving original order for existing items (first occurrence wins).
        rebuilt = {item["id"]: existing.get(item["id"], item) for item in self._items}
        self._items = self._normalize_order(list(rebuilt.values()))

    def read(self) -> list[dict[str, str]]:
        return [item.copy() for item in self._items]

    def has_items(self) -> bool:
        return bool(self._items)

    def counts(self) -> dict[str, int]:
        """``{total, <status>: n}`` for every status."""
        counts = {"total": len(self._items)}
        for status in STATUS_ORDER:
            counts[status] = sum(1 for i in self._items if i["status"] == status)
        return counts

    def brief(self) -> Optional[dict[str, Any]]:
        """The current item(s) and the counts, for a parent's view of a child (None when empty)."""
        if not self._items:
            return None
        current = [{"id": i["id"], "content": i["content"][:200]} for i in self._items
                   if i["status"] == "in_progress"]
        return {"current": current, "counts": self.counts(), "revision": self._revision}

    def snapshot(self) -> dict[str, Any]:
        """Full state clients can reconcile atomically."""
        return {"todos": self.read(), "revision": self._revision}

    def restore(self, todos: list[dict[str, Any]], *, revision: Any = 0) -> list[dict[str, str]]:
        """Restore a trusted snapshot without manufacturing a new revision."""
        self._items = self._fresh_items(todos)
        self._settle()
        try:
            self._revision = max(0, int(revision or 0))
        except (TypeError, ValueError):
            self._revision = 0
        return self.read()

    def format_for_injection(self) -> Optional[str]:
        """Render the list for post-compression injection, or None if nothing active. Only
        pending/in_progress items are injected — finished ones make the model re-do work after
        compression. A parent is kept (with its real status marker) when any descendant is
        active so subtasks keep context."""
        if not self._items:
            return None
        children: dict[str, list[dict[str, str]]] = {}
        for item in self._items:
            if item.get("parent"):
                children.setdefault(item["parent"], []).append(item)

        def render(item: dict[str, str], depth: int, out: list[str]) -> bool:
            kid_lines: list[str] = []
            has_active_kid = False
            for kid in children.get(item["id"], []):
                has_active_kid |= render(kid, depth + 1, kid_lines)
            keep = item["status"] in _ACTIVE_STATUSES or has_active_kid
            if keep:
                marker = _STATUS_MARKERS.get(item["status"], "[?]")
                owner = f" [owner {item['owner']}]" if item.get("owner") else ""
                if item.get("owner") and item.get("ended"):
                    owner = f" [owner {item['owner']} ENDED: {item['ended']}]"
                    ended_lanes.append(item["id"])
                out.append(f"{'  ' * depth}- {marker} {item['id']}. "
                           f"{item['content']} ({item['status']}){owner}")
                if item.get("notes"):
                    notes = item["notes"].replace("\n", " ")
                    if len(notes) > _INJECTED_NOTES_CHARS:
                        notes = notes[:_INJECTED_NOTES_CHARS] + "…"
                    out.append(f"{'  ' * depth}  notes: {notes}")
                out.extend(kid_lines)
            return keep

        lines = [TODO_INJECTION_HEADER]
        ended_lanes: list[str] = []
        for item in self._items:
            if not item.get("parent"):
                render(item, 0, lines)
        if len(lines) == 1:
            return None
        if ended_lanes:
            lines.append(f"ENDED lanes ({', '.join(ended_lanes)}): no subagent is working these now, whatever an "
                         "earlier summary says. Continue each (delegate_task action='continue'), re-dispatch it, or "
                         "mark it completed or cancelled; never leave it as if a lane were on it.")
        counts = self.counts()
        done = [f"{counts[s]} {s}" for s in ("completed", "cancelled") if counts[s]]
        if done:
            lines.append(f"Not shown: {' and '.join(done)} item(s). The whole list, with full notes, is stored; "
                         "call todo_list with no arguments to read it.")
        return "\n".join(lines)

    @staticmethod
    def _cap_content(content: str) -> str:
        """Truncate to MAX_TODO_CONTENT_CHARS keeping the head (the actionable part) + marker."""
        if len(content) > MAX_TODO_CONTENT_CHARS:
            return content[:MAX_TODO_CONTENT_CHARS - len(_TRUNCATION_MARKER)] + _TRUNCATION_MARKER
        return content

    @staticmethod
    def _cap_notes(notes: str) -> str:
        if len(notes) > MAX_TODO_NOTES_CHARS:
            return notes[:MAX_TODO_NOTES_CHARS - len(_TRUNCATION_MARKER)] + _TRUNCATION_MARKER
        return notes

    @staticmethod
    def _cap_owner(owner: str) -> str:
        return owner[:MAX_TODO_OWNER_CHARS]

    @staticmethod
    def _check_one_in_progress_per_owner(items: list[dict[str, str]]) -> None:
        """One in_progress item per agent: unowned items are the list owner's own; items owned by
        different subagents may run in parallel."""
        seen: dict[str, str] = {}
        for item in items:
            if item["status"] != "in_progress":
                continue
            owner = item.get("owner", "")
            if owner in seen:
                who = f"owner {owner}" if owner else "you (no owner)"
                raise ValueError(
                    f"Items '{seen[owner]}' and '{item['id']}' are both in_progress for {who}. Keep one "
                    "in_progress item per agent: mark the other completed, pending or blocked, or give "
                    "each the subagent id that works it as owner.")
            seen[owner] = item["id"]

    @staticmethod
    def _validate(item: dict[str, Any]) -> dict[str, str]:
        """Normalize one item to ``{id, content, status, parent?}`` (placeholders when missing)."""
        if not isinstance(item, dict):
            return {"id": "?", "content": "(invalid item)", "status": "pending"}
        item_id = str(item.get("id", "")).strip() or "?"
        content = str(item.get("content", "")).strip()
        if not content:
            raise ValueError(
                f"Todo item '{item_id}' has empty or missing content. "
                "Each item must have a non-empty description."
            )
        status = str(item.get("status", "pending")).strip().lower()
        result = {"id": item_id,
                  "content": TodoStore._cap_content(content),
                  "status": status if status in VALID_STATUSES else "pending"}
        parent = str(item.get("parent") or "").strip()
        if parent and parent != item_id:
            result["parent"] = parent
        notes = TodoStore._cap_notes(str(item.get("notes") or "").strip())
        if notes:
            result["notes"] = notes
        owner = TodoStore._cap_owner(str(item.get("owner") or "").strip())
        if owner:
            result["owner"] = owner
            # Set by the harness when the owner's run ended (tools/todo_lane_ends.py); cleared when it runs again.
            ended = TodoStore._cap_notes(str(item.get("ended") or "").strip())
            if ended:
                result["ended"] = ended
        return result

    @staticmethod
    def _sanitize_parents(items: list[dict[str, str]]) -> None:
        """Drop dangling parent refs and break cycles in place (such items become roots)."""
        by_id = {item["id"]: item for item in items}
        for item in items:
            if item.get("parent") and item["parent"] not in by_id:
                item.pop("parent", None)
        for item in items:
            walked, node = {item["id"]: item}, item
            while node.get("parent"):
                if node["parent"] in walked:
                    # Cut at the node the loop returns to, taken from this walk: ``item``
                    # may hang below the cycle and keeps its link (#156671), and a by_id
                    # lookup can land on a same-id ``?`` placeholder outside the loop.
                    walked[node["parent"]].pop("parent", None)
                    break
                node = by_id[node["parent"]]
                walked[node["id"]] = node

    @staticmethod
    def _dedupe_by_id(todos: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Collapse duplicate ids, keeping the last occurrence in its position."""
        last_index: dict[str, int] = {}
        for i, item in enumerate(todos):  # non-dicts get a synthetic key; _validate handles them
            key = str(item.get("id", "")).strip() if isinstance(item, dict) else f"__invalid_{i}"
            last_index[key or "?"] = i
        return [todos[i] for i in sorted(last_index.values())]

    @staticmethod
    def _normalize_order(items: list[dict[str, str]]) -> list[dict[str, str]]:
        """Lift the in_progress step ahead of any earlier pending placeholder. Nested lists
        keep authored order — reordering would tear a subtask from its siblings."""
        statuses = [item["status"] for item in items]
        if any(item.get("parent") for item in items) or "in_progress" not in statuses:
            return items
        active_index = statuses.index("in_progress")
        if "pending" not in statuses[:active_index]:
            return items
        normalized = items.copy()
        normalized.insert(statuses.index("pending"), normalized.pop(active_index))
        return normalized


def todo_tool(todos: Optional[list[dict[str, Any]]] = None, merge: bool = False,
              store: Optional[TodoStore] = None, *, agent: Any = None, list_name: Optional[str] = None,
              subagent_id: Optional[str] = None) -> str:
    """Write ``todos`` (replace, or ``merge`` by id) or read when None -> list + summary JSON.

    With *agent* the list is durable (tools/todo_durable.py): read from and written to state.db.
    ``list_name='parent'`` reads the parent agent's list, or updates the items it assigned to this
    subagent; *subagent_id* reads a child's list."""
    from tools import todo_durable

    if subagent_id:
        if todos is not None:
            return tool_error("subagent_id reads a subagent's list; it cannot write it.")
        return todo_durable.read_subagent_list(agent, str(subagent_id).strip())
    if list_name not in (None, "", "own", "parent"):
        return tool_error(f"list must be 'own' or 'parent', got {list_name!r}")
    if todos is not None and not isinstance(todos, list):
        return tool_error(f"todos must be a list, got {type(todos).__name__}")
    if list_name == "parent":
        return todo_durable.parent_list(agent, todos)
    if store is None:
        return tool_error("TodoStore not initialized")
    durable = todo_durable.sync(agent, store) if agent is not None else False
    if todos is None:
        items = store.read()
    else:
        try:
            items, durable = todo_durable.write(agent, store, todos, merge)
        except ValueError as e:
            return tool_error(str(e))
    return result_json(items, store.snapshot()["revision"], durable=durable)


def result_json(items: list[dict[str, str]], revision: int, **extra: Any) -> str:
    """The todo tool result: ``{todos, revision, summary, ...}``."""
    summary = {"total": len(items)}
    for status in STATUS_ORDER:
        summary[status] = sum(1 for i in items if i["status"] == status)
    return json.dumps({"todos": items, "revision": revision, "summary": summary, **extra}, ensure_ascii=False)


def check_todo_requirements() -> bool:
    """Todo tool has no external requirements -- always available."""
    return True


# Behavioral guidance is baked into the (static, cached) description; item shape and merge
# semantics live ONLY in the parameter schema.
TODO_SCHEMA = {
    "name": "todo_list",
    "description": (
        # See #95681.
        "Your plan for any task with more than a few steps. Keep the plan here, not only in your "
        "replies: use it for every multi-step task, every delegation plan (one item per subagent lane, "
        "owner = its subagent id) and every 'all N items' job (one item per instance, so none is "
        "silently dropped). Hermes stores the list in the session database on every call, re-attaches "
        "the open items after each context compaction and reloads it after a restart or resume, so this "
        "is the one place a plan survives long work; read it (call with no todos) after a compaction or "
        "when you pick work back up.\n"
        "Items nest to any depth with parent; give each a stable id. Put findings, blockers, paths and "
        "commit ids in notes. List order is priority. One in_progress item per agent; items owned by "
        "different subagents may be in_progress together. Use blocked for an item that waits on "
        "something, and say on what in notes. Mark an item completed only after the work is verified "
        "done; if something fails, cancel it and add a revised item. merge=true updates items by id "
        "(only the fields you pass) and adds new ones; without it the whole list is replaced. "
        "list='parent' (in a subagent) reads your parent's list and, with todos, updates the items "
        "it assigned to you. subagent_id reads one of your subagents' lists, running or finished. "
        "Large saved updates return a receipt with counts and updated IDs. Read without todos for the full list."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "todos": {
                "type": "array",
                "description": "Task items to write.",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {
                            "type": "string"
                        },
                        "content": {
                            "type": "string",
                            "description": "Task description"
                        },
                        "status": {
                            "type": "string",
                            "enum": ["pending", "in_progress", "blocked", "completed", "cancelled"]
                        },
                        "parent": {
                            "type": "string",
                            "description": "Optional id of another item, making this a nested subtask (any depth). Omit for top-level."
                        },
                        "notes": {
                            "type": "string",
                            "description": "Free text kept with the item: findings, blockers, paths, commit ids. Empty clears."
                        },
                        "owner": {
                            "type": "string",
                            "description": "Optional subagent id (sa-...) working this item. Empty clears."
                        }
                    },
                    "required": ["id", "content", "status"]
                }
            },
            "merge": {
                "type": "boolean",
                "description": (
                    "true: update existing items by id, add new ones. "
                    "false (default): replace the entire list with a fresh plan."
                ),
                "default": False
            },
            "list": {
                "type": "string",
                "enum": ["own", "parent"],
                "description": (
                    "own (default): your list. parent: in a subagent, your parent's list; with todos "
                    "(merge only) update status and notes of items whose owner is your subagent id, or "
                    "add subtasks under them."
                )
            },
            "subagent_id": {
                "type": "string",
                "description": "Read the list of one of your subagents (running or finished). Read only."
            }
        },
        "required": []
    }
}

# Pre-rename names that replay as the Todo tool. model_tools._LEGACY_TOOL_ALIASES derives its todo
# entries from this, so the alias map and the transcript/TUI predicates below cannot drift.
TODO_LEGACY_ALIASES = ("todo",)
TODO_TOOL_NAMES = frozenset((TODO_SCHEMA["name"], *TODO_LEGACY_ALIASES))


def is_todo_tool_name(name: Any) -> bool:
    """True for the Todo tool's current name or a legacy alias (an already-unwrapped dispatch name)."""
    return isinstance(name, str) and name in TODO_TOOL_NAMES


def is_todo_tool_call(tool_call: Any) -> bool:
    """True when a transcript tool_call entry (dict or object) invoked the Todo tool.

    Covers the current name, legacy aliases, and the ``tool_call`` bridge (``todo_list`` was deferred by
    default before it became always loaded, and old transcripts keep the bridge name). The bridge is peeled from the recorded arguments
    only, never live tool-search config, and must wrap exactly one call. Keep this module free of model_tools / agent.tool_executor
    imports: TUI resume and run_agent call this without loading either.
    """
    from session_rules.turns import _tc_field

    fn = _tc_field(tool_call, "function")
    name, raw_args = _tc_field(fn, "name") or "", _tc_field(fn, "arguments")
    if is_todo_tool_name(name):
        return True
    # Cheap heuristic before the bridge modules load: skip args without a literal "todo". Only a
    # unicode-escaped name slips past, which json.dumps never writes for ASCII.
    if isinstance(raw_args, str) and "todo" not in raw_args:
        return False
    from tools.tool_search_catalog import TOOL_CALL_NAME

    if name != TOOL_CALL_NAME:
        return False
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except json.JSONDecodeError:
        return False
    if not isinstance(args, dict):
        return False
    from tools.tool_search_validation import normalize_tool_call_entries

    entries, error = normalize_tool_call_entries(args)
    return not error and len(entries) == 1 and is_todo_tool_name(entries[0]["name"])


from tools.registry import registry, tool_error

registry.register(
    name="todo_list", toolset="todo", schema=TODO_SCHEMA, check_fn=check_todo_requirements,
    handler=lambda args, **kw: todo_tool(
        todos=args.get("todos"), merge=args.get("merge", False), store=kw.get("store"),
        agent=kw.get("agent"), list_name=args.get("list"), subagent_id=args.get("subagent_id")),
    emoji="📋")

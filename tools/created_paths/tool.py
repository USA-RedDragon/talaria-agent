"""The ``leftovers`` tool: its schema and its registration. The record and the actions are in ``tools.created_paths``."""
from __future__ import annotations

from tools.created_paths import leftovers_tool
from tools.registry import registry

LEFTOVERS_SCHEMA = {
    "name": "leftovers",
    "description": (
        "List, decide and delete the files your lane created. That is yours and every subagent's below you, "
        "finished or not, never a sibling's, a parent's or another chat's. They come from write_file, patch, and the "
        "paths a terminal command named and made (mkdir, git worktree add, -o, >, mktemp) or that the device's "
        "talaria-fstrack helper traced it creating, under ~/.cache, ~/Projects, $HOME or the chat's folder. An "
        "item with sudo: true is root-owned: inside your home, delete it yourself with sudo rm -rf -- <path> (no "
        "approval card) or hand it over; anywhere else only hand it over. Before you "
        "report done, delete what you no longer need (action delete: no approval card, one step), and decide the "
        "rest: keep (the work product; give a one-line reason) or hand_over (kept for the user to look at on their "
        "Leftovers page when they want; nothing is shown in the chat; say what it is). keep, hand_over and delete "
        "also change a decision a subagent made. A directory path applies to the tracked items inside it. "
        "Bulk deletion removes only those items and attempts to remove the directory if empty. "
        "Actions: list, keep, hand_over, delete."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["list", "keep", "hand_over", "delete"]},
            "paths": {"type": "array", "items": {"type": "string"}, "description": "For keep, hand_over and delete."},
            "reason": {"type": "string", "description": "For keep and hand_over: one line."},
        },
        "required": ["action"],
    },
}


registry.register(
    name="leftovers", toolset="file", schema=LEFTOVERS_SCHEMA,
    handler=lambda args, **kw: leftovers_tool(action=args.get("action", "list"), paths=args.get("paths"),
                                              reason=args.get("reason") or ""),
    emoji="🧹")
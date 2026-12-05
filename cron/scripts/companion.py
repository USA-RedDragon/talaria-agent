#!/usr/bin/env python3
"""Entry point of the proactive companion's cron jobs (cron/companion.py).

``discover`` is the nightly ``no_agent`` job: it reads the user's recent chats read-only from
state.db, asks the discovery model (claude-pool Haiku unless the store's settings name another)
for discovered items and merges them into ``$HERMES_HOME/companion/store.json``. It prints nothing
on success, so the run is silent; a failure exits non-zero and alerts.

``gate`` is the pre-run script of the daytime check job: it prints ``{"wakeAgent": false}`` unless
a message may be sent now, else the open items to review. ``show`` prints the store summary.

A cron job's script must live in ``$HERMES_HOME/scripts/``; a one-line wrapper there runs
``main(["discover"])`` or ``main(["gate"])``.
"""

from __future__ import annotations

import json
import sys
from typing import Any, Callable

from cron import companion


def _home():
    from hermes_constants import get_hermes_home
    return get_hermes_home()


def _haiku(settings: dict[str, Any]) -> Callable[[str], str]:
    from agent.auxiliary_client import call_llm

    def ask(prompt: str) -> str:
        resp = call_llm(
            provider=settings.get("discovery_provider") or "claude-pool",
            model=settings.get("discovery_model") or "claude-haiku-5-5",
            messages=[{"role": "user", "content": prompt}], max_tokens=4000, temperature=0)
        content = resp.choices[0].message.content
        return content if isinstance(content, str) else str(content or "")
    return ask


def main(argv: list[str]) -> int:
    command = argv[0] if argv else "show"
    home = _home()
    store_dir = home / "companion"
    reader = companion.ChatReader(home / "state.db")
    if command == "discover":
        settings = companion.load_store(store_dir)["settings"]
        companion.discover(store_dir, reader, _haiku(settings))
        return 0
    if command == "gate":
        from cron.jobs import get_cron_output_dir
        sys.stdout.write(companion.gate(
            store_dir, output_dir=get_cron_output_dir(), last_user_at=reader.last_user_at,
            since_in_chat=reader.user_messages_since))
        return 0
    if command == "show":
        store = companion.load_store(store_dir)
        counts: dict[str, int] = {}
        for item in store["items"].values():
            counts[item["status"]] = counts.get(item["status"], 0) + 1
        print(json.dumps({"items": counts, "sends": len(store["sends"]),
                          "last_discovery": store.get("last_discovery"),
                          "settings": store["settings"]}, indent=1))
        return 0
    print(f"unknown command {command!r}; use discover, gate or show", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

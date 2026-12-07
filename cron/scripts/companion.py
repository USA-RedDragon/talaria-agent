#!/usr/bin/env python3
"""Entry point of the proactive companion's cron jobs (cron/companion.py).

``discover`` is the nightly ``no_agent`` job. It runs two passes over the user's chats, read-only
from state.db, with the discovery model (claude-pool Haiku unless the store's settings name
another): the 7-day open-loop scan into ``$HERMES_HOME/companion/store.json`` and the long-window
interests pass (cron/companion_interests.py) into ``interests.json``. Each run's token use is kept
in the store's ``last_discovery``. It prints nothing on success, so the run is silent; a failure
exits non-zero and alerts.

``gate`` is the pre-run script of the daytime check job: it prints ``{"wakeAgent": false}`` unless
a message may be sent now, else the open items, interests and world-feed items to review.
``digest`` is the pre-run script of the 7:30 digest job (cron/companion_world.py). ``feedback <ref>
<action> [until]`` records Done / Snooze / Not interested and the rest. ``feed`` prints the world feed;
``show`` prints the store summary.

A cron job's script must live in ``$HERMES_HOME/scripts/``; a one-line wrapper there runs
``main(["discover"])`` or ``main(["gate"])``.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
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
            messages=[{"role": "user", "content": prompt}], max_tokens=8000, temperature=0,
            reasoning_config={"enabled": False})  # JSON extraction: thinking only costs tokens
        usage = getattr(resp, "usage", None)
        ask.usage["calls"] += 1
        ask.usage["input_tokens"] += int(getattr(usage, "prompt_tokens", 0) or 0)
        ask.usage["output_tokens"] += int(getattr(usage, "completion_tokens", 0) or 0)
        content = resp.choices[0].message.content
        return content if isinstance(content, str) else str(content or "")
    ask.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}  # type: ignore[attr-defined]
    return ask


def _repos() -> list[dict[str, Any]]:
    """His code repositories with activity in the last year: the folders under ~/Projects (when
    this machine has them) and his own GitHub repos (when ``gh`` is signed in). Either may be
    missing; the interests pass then has fewer durable signals, never an error."""
    from cron import companion_interests as ci
    now = datetime.now().astimezone()
    projects = Path(os.environ.get("HERMES_COMPANION_PROJECTS") or Path.home() / "Projects")
    email = ci._run(["git", "config", "--global", "user.email"]).strip()
    local = (ci.scan_repos(projects, now, authors=[email] if email else None)
             if projects.is_dir() else [])
    return ci.merge_repos(local, ci.github_repos(now))


def _priors(home) -> dict[str, Any]:
    """The weak prior of the interests pass: skills the agents used for him and his memory notes."""
    skills = []
    categories = {p.parent.name: p.parent.parent.name
                  for p in (home / "skills").glob("*/*/SKILL.md")}
    try:
        usage = json.loads((home / "skills" / ".usage.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        usage = {}
    for name, row in usage.items() if isinstance(usage, dict) else ():
        uses = int((row or {}).get("use_count") or 0) if isinstance(row, dict) else 0
        if uses > 0 and row.get("state", "active") == "active":
            skills.append({"name": name, "uses": uses, "category": categories.get(name, ""),
                           "last_used": row.get("last_used_at") or ""})
    skills.sort(key=lambda s: -s["uses"])
    notes = []
    for name in ("USER.md", "MEMORY.md"):
        try:
            notes.append((home / "memories" / name).read_text(encoding="utf-8"))
        except OSError:
            continue
    return {"skills": skills[:60], "notes": "\n\n".join(notes), "repos": _repos()}


def _follow_active_hours(store_dir) -> None:
    from cron import companion_chat
    with companion.locked(store_dir):
        store = companion.load_store(store_dir)
    companion_chat._sync_job_schedules(store)


def main(argv: list[str]) -> int:
    command = argv[0] if argv else "show"
    home = _home()
    store_dir = home / "companion"
    reader = companion.ChatReader(home / "state.db")
    if command == "discover":
        from cron import companion_interests
        settings = companion.load_store(store_dir)["settings"]
        ask = _haiku(settings)
        stats = companion.discover(store_dir, reader, ask)
        found = companion_interests.discover_interests(
            store_dir, reader, home, ask, settings=settings, priors=_priors(home))
        with companion.locked(store_dir):
            store = companion.load_store(store_dir)
            store["last_discovery"] = {**(store.get("last_discovery") or {}), **stats,
                                       "interests": found, "tokens": dict(ask.usage)}
            companion.save_store(store_dir, store)
        return 0
    if command in ("gate", "digest"):
        _follow_active_hours(store_dir)  # jobs saved before the active hours moved their schedules
    if command == "gate":
        from cron.jobs import get_cron_output_dir
        sys.stdout.write(companion.gate(
            store_dir, output_dir=get_cron_output_dir(), last_user_at=reader.last_user_at,
            since_in_chat=reader.user_messages_since, forward_db=home / "state.db"))
        return 0
    if command == "digest":
        from cron.jobs import get_cron_output_dir
        sys.stdout.write(companion.digest(store_dir, output_dir=get_cron_output_dir()))
        return 0
    if command == "feedback":
        # feedback <ref> <done|snooze|not_interested|reply|less_like_this|renew> [until ISO]
        from datetime import datetime
        from cron import companion_world
        if len(argv) < 3:
            print("usage: feedback <ref> <action> [until]", file=sys.stderr)
            return 2
        with companion.locked(store_dir):
            store = companion.load_store(store_dir)
            now = datetime.now(companion._tz(store))
            row = companion_world.apply_feedback(store, argv[1], argv[2], now,
                                                 until=argv[3] if len(argv) > 3 else None, store_dir=store_dir)
            companion.save_store(store_dir, store)
        print(json.dumps(row))
        return 0
    if command == "forward-dry-run":
        # Which stored feed items would be forwarded to which chat; sends and records nothing.
        from cron import companion_forward
        out = companion_forward.dry_run(store_dir, home / "state.db", datetime.now().astimezone())
        print(json.dumps(out, indent=1, ensure_ascii=False))
        return 0
    if command in ("forward", "forward-optout"):
        # forward on|off ; forward-optout add|remove <chat id or title>
        from cron import companion_chat
        if command == "forward" and argv[1:2] in (["on"], ["off"]):
            params = {"forward": argv[1] == "on"}
        elif command == "forward-optout" and argv[1:2] in (["add"], ["remove"]) and len(argv) > 2:
            params = {f"forward_optout_{argv[1]}": [" ".join(argv[2:])]}
        else:
            print("usage: forward on|off | forward-optout add|remove <chat>", file=sys.stderr)
            return 2
        print(json.dumps(companion_chat.update_settings(home, params)["settings"]))
        return 0
    if command == "feed":
        from cron import companion_feed
        state = companion_feed.load_feed(store_dir)
        print(json.dumps({"items": state["items"][-30:], "runs": state["runs"], "errors": state["errors"]},
                         indent=1, ensure_ascii=False))
        return 0
    if command == "show":
        store = companion.load_store(store_dir)
        counts: dict[str, int] = {}
        for item in store["items"].values():
            counts[item["status"]] = counts.get(item["status"], 0) + 1
        from cron import companion_interests
        topics = sorted((i for i in companion_interests.load_interests(store_dir)["interests"]
                         .values() if i.get("status") != "merged"),
                        key=lambda i: -float(i.get("weight") or 0))
        print(json.dumps({"open_loops": counts,
                          "interests": [{k: i.get(k) for k in (
                              "id", "name", "status", "weight", "weeks", "chats",
                              "last_mentioned", "news")} for i in topics], "sends": len(store["sends"]),
                          "last_discovery": store.get("last_discovery"),
                          "settings": store["settings"]}, indent=1))
        return 0
    print(f"unknown command {command!r}; use discover, gate, digest, feedback, feed or show", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

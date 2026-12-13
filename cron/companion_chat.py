"""The Companion as a chat: the proactive companion's notes live in one persistent session
(``companion``, source ``gui``) that lists and resumes like any chat, and the gateway RPCs
``companion.*`` act on them.

A cron job whose ``deliver`` names ``companion`` appends ONE assistant row per delivered note
(:func:`deliver_note`); it starts no turn. ``[ref <id>]`` tags in the text name the store items the note is
about; they are stripped from the visible text and carried in ``display_metadata.companion`` instead,
with the "why" the hub shows under the note. Everything else (done / snooze / mute / reply) is state in
``store.json`` (``notes``, ``quiet`` and the item statuses) written under :func:`cron.companion.locked`.
"""

from __future__ import annotations

import logging
import re
import uuid
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterator, Optional

from cron import companion, companion_interests

logger = logging.getLogger(__name__)

SESSION_ID = "companion"
TITLE = "Companion"
FRESH_TITLE = "Companion: new chat"
REFUSAL = "companion_notes_only"
SOURCE = "gui"
COMPANION_PLATFORM = "companion"
OPEN_LOOP_KINDS = ("thread", "open_loop")
MAX_TITLE = 60

_WHY = re.compile(r"^\s*why:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
_ACTIONS = {"done": "handled", "snooze": "snoozed", "mute": "muted", "undo": "open"}
# A note's action on a world-feed ref (hn:…, arxiv:…, agent:…): the feed's own feedback.
_FEED_FEEDBACK = {"done": "done", "snooze": "snooze", "mute": "not_interested", "undo": "renew"}
_NOTE_STATES = {"done": "done", "snooze": "snoozed", "mute": "muted", "undo": "open"}


class CompanionError(ValueError):
    """A request the Companion cannot honour (unknown note, bad action, bad date)."""


# ── store plumbing ────────────────────────────────────────────────────────────────────────────


def _store_dir(home: Path) -> Path:
    return Path(home) / "companion"


@contextmanager
def _persistence(home: Path) -> Iterator[Any]:
    from persistence_assembly import open_persistence, profile_scope
    with open_persistence(profile_scope(home=Path(home))) as handle:
        yield handle


def _now(store: dict[str, Any], now: Optional[datetime]) -> datetime:
    tz = companion._tz(store)
    return (now or datetime.now(tz)).astimezone(tz)


def _is_loop(item: dict[str, Any]) -> bool:
    return item.get("kind") in OPEN_LOOP_KINDS


def _notes(store: dict[str, Any]) -> dict[str, Any]:
    return store.setdefault("notes", {})


# ── delivery ──────────────────────────────────────────────────────────────────────────────────


def is_companion_deliver_token(part: str) -> bool:
    """``companion``: the cron ``deliver`` target that appends the output to the Companion chat."""
    return (part or "").strip().lower() == COMPANION_PLATFORM


def deliver_to_companion(job: dict, text: str, *, for_failure: bool = False) -> list[str]:
    """Cron delivery: one note in the Companion chat. The errors, none on success; a failure notice
    is not a note from the Companion and is skipped."""
    from hermes_constants import get_hermes_home
    if for_failure:
        return []
    try:
        deliver_note(get_hermes_home(), text, job_id=str(job.get("id") or ""))
    except Exception as exc:  # health: allow BLE001 -- the delivery lane reports every failure as its error
        return [f"companion delivery failed: {exc}"]
    return []


def _visible(text: str) -> str:
    return companion.strip_ref_tags(text)


def _bullet_items(text: str, refs: list[str]) -> list[dict[str, Any]]:
    """The refs each visible line carries, so a digest bullet keeps its item once the tags are stripped."""
    out = []
    for raw in (text or "").strip().splitlines():
        found = [r for r in dict.fromkeys(companion._REF_RE.findall(raw)) if r in refs]
        if found:
            out.append({"text": companion.strip_ref_tags(raw), "items": found})
    return out


def _why(visible: str, refs: list[str], store: dict[str, Any], interests: dict[str, Any]) -> dict[str, str]:
    """Why the note was sent: the text's own ``Why:`` line, and the chat the first item came from."""
    found = _WHY.search(visible)
    why = {"reason": found.group(1) if found else "", "session_id": "", "title": "", "date": ""}
    for ref in refs:
        if ref in store["items"]:
            item = store["items"][ref]
            why.update(session_id=item.get("session_id") or "", title=item.get("title") or "",
                       date=str(item.get("last_seen") or item.get("first_seen") or "")[:10])
        elif ref in interests["interests"]:
            interest = interests["interests"][ref]
            why.update(title=interest.get("name") or "", date=str(interest.get("last_mentioned") or "")[:10])
        else:
            continue
        break
    return why


def _record_send(store: dict[str, Any], interests: dict[str, Any], ref: str, at: datetime, run: str,
                 text: str, via: str = "") -> bool:
    extra = {"via": via} if via else {}
    if ref in store["items"]:
        store["sends"].append({"item": ref, "at": at.isoformat(), "run": run, **extra})
        store["items"][ref]["last_sent"] = at.isoformat()
        return True
    if ref in interests["interests"]:
        store["sends"].append({"item": ref, "kind": "interest", "at": at.isoformat(), "run": run, **extra})
        companion_interests.note_sent(interests["interests"][ref], at, text)
        return True
    if ":" in ref:  # a world-feed item (cron/companion_feed.py)
        store["sends"].append({"item": ref, "kind": "feed", "at": at.isoformat(), "run": run, **extra})
        return True
    return False


def _ensure_session(persistence: Any, home: Path) -> None:
    from hermes_constants import profile_name_for_home
    from persistence.conversation.sessions import NewSession
    if persistence.sessions.get(SESSION_ID) is not None:
        return
    persistence.sessions.create(NewSession(session_id=SESSION_ID, source=SOURCE,
                                           profile_name=profile_name_for_home(home) or None))
    persistence.sessions.set_title(SESSION_ID, TITLE)


def _note_row(visible: str, metadata: dict[str, Any]) -> Any:
    from agent import authorship
    from persistence.conversation.messages import NewMessage
    return NewMessage(role="assistant", content=visible,
                      display_metadata={"companion": metadata, authorship.AUTHORSHIP: authorship.injected(authorship.CRON)})


def deliver_note(home: Path, text: str, *, now: Optional[datetime] = None, job_id: str = "") -> Optional[str]:
    """Append one note to the Companion chat and record it in the store; returns the note id, or None
    for blank text. Starts no turn: the row is written straight to the session store, and the chat is
    marked unread."""
    if not (text or "").strip():
        return None
    store_dir = _store_dir(home)
    with companion.locked(store_dir):
        store = companion.load_store(store_dir)
        interests = companion_interests.load_interests(store_dir)
        at = _now(store, now)
        feed_refs = companion._feed_refs(store_dir)
        via = "digest" if job_id and job_id == store["settings"].get("digest_job_id") else ""
        refs = [r for r in dict.fromkeys(companion._REF_RE.findall(text))
                if r in store["items"] or r in interests["interests"] or r in feed_refs
                or any(p.get("id") == r for p in store.get("proposals") or [])]
        visible = _visible(text)
        note_id = uuid.uuid4().hex
        metadata = {"note_id": note_id, "items": refs, "why": _why(visible, refs, store, interests)}
        bullets = _bullet_items(text, refs)
        if bullets:
            metadata["bullets"] = bullets
        with _persistence(home) as persistence:
            _ensure_session(persistence, home)
            persistence.messages.append(SESSION_ID, _note_row(visible, metadata))
            persistence.sessions.set_read(SESSION_ID, False)
        _notes(store)[note_id] = {"items": refs, "text": text.strip(), "at": at.isoformat(), "state": "open",
                                  "snooze_until": None, "chat_id": None}
        if via:
            _notes(store)[note_id]["via"] = via
        for ref in refs:
            _record_send(store, interests, ref, at, f"note:{note_id}", text, via)
        companion.save_store(store_dir, store)
        if any(r in interests["interests"] for r in refs):
            companion_interests.save_interests(store_dir, interests)
    return note_id


# ── state ─────────────────────────────────────────────────────────────────────────────────────


def _state_text(note: dict[str, Any]) -> str:
    state = note.get("state")
    if state == "done":
        return "Done"
    if state == "muted":
        return "Muted this topic"
    if state == "snoozed" and note.get("snooze_until"):
        until = date.fromisoformat(note["snooze_until"])
        return f"Snoozed until {until:%a %b} {until.day}"
    return ""


def _note_view(note: dict[str, Any]) -> dict[str, Any]:
    return {"state": note.get("state", "open"), "state_text": _state_text(note),
            "chat_id": note.get("chat_id"), "chat_title": note.get("chat_title")}


def _day(stamp: Any) -> str:
    try:
        day = date.fromisoformat(str(stamp)[:10])
    except ValueError:
        return ""
    return f"{day:%b} {day.day}"


def _threads(store: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for item in sorted(store["items"].values(), key=lambda i: i.get("first_seen") or ""):
        if not _is_loop(item) or item.get("status") not in (companion.OPEN, "snoozed", "muted"):
            continue
        sub = " \u00b7 ".join(p for p in (f"from {item['title']}" if item.get("title") else "",
                                          _day(item.get("last_seen"))) if p)
        out.append({"id": item["id"], "title": item.get("description") or item["id"], "sub": sub,
                    "muted": item.get("status") == "muted"})
    return out


def _interest_names(store: dict[str, Any], interests: dict[str, Any]) -> list[str]:
    if interests["interests"]:
        return [i["name"].strip() for i in interests["interests"].values()
                if str(i.get("name") or "").strip()
                and i.get("status", "active") == "active" and not i.get("muted_at")]
    return [i["description"] for i in store["items"].values()
            if i.get("kind") == "interest" and i.get("status") == companion.OPEN]


def _settings_view(settings: dict[str, Any]) -> dict[str, Any]:
    from cron.companion_sources import ADAPTERS
    return {**{k: settings[k] for k in ("daily_cap", "min_gap_hours", "active_start_hour", "active_end_hour",
                                        "timezone")},
            "enabled": bool(settings.get("enabled", True)),
            "digest_time": companion.digest_time(settings),
            "user_name": str(settings.get("user_name") or ""),
            "github_user": str(settings.get("github_user") or ""),
            "covered_topics": [str(t) for t in settings.get("covered_topics") or []],
            "sources": {cls.name: companion.source_enabled(settings, cls.name) for cls in ADAPTERS},
            "forward": bool(settings.get("forward", True)),
            "forward_optout": list(settings.get("forward_optout") or []),
            "writable": writable_settings()}


def writable_settings() -> list[str]:
    """The ``companion.settings`` keys this Hermes accepts: the hub shows the settings it can save
    from this list, not from the fields it can read."""
    from tui_gateway.contracts.companion import CompanionSettingsParams
    return [k for k in CompanionSettingsParams.model_fields if k != "profile"]


def _adopt(home: Path) -> None:
    """Mark the Companion's three jobs as managed (a no-op once they are). A failure is logged: the
    settings still work, and the jobs stay visible until the next call."""
    from cron import jobs
    store_dir = _store_dir(home)
    try:
        with companion.locked(store_dir):
            store = companion.load_store(store_dir)
            if companion.adopt_jobs(store, list_jobs=lambda: jobs.list_jobs(include_disabled=True),
                                    update_job=jobs.update_job):
                companion.save_store(store_dir, store)
    except Exception:  # health: allow BLE001 -- settings never fail on the job marker
        logger.warning("companion: could not mark the Companion's jobs as managed", exc_info=True)


def state(home: Path, *, now: Optional[datetime] = None) -> dict[str, Any]:
    """The ``companion.state`` result."""
    store_dir = _store_dir(home)
    _adopt(home)
    with companion.locked(store_dir):
        store = companion.load_store(store_dir)
        interests = companion_interests.load_interests(store_dir)
    now = _now(store, now)
    settings = store["settings"]
    threads, names = _threads(store), _interest_names(store, interests)
    # Interruptions today: one per daytime note (a note naming several items counts once; the digest not at all).
    sent_today = len({s.get("run") or s["at"] for s in store["sends"] if s.get("via") != "digest"
                      and companion._parse(s["at"]).astimezone(now.tzinfo).date() == now.date()})
    return {
        "notes": {nid: _note_view(note) for nid, note in _notes(store).items()},
        "threads": threads, "interests": names, "quiet": list(store.get("quiet") or []),
        "settings": _settings_view(settings),
        "sent_today": sent_today,
        "watching": sum(1 for t in threads if not t["muted"]) + len(names)}


# ── acting on a note ──────────────────────────────────────────────────────────────────────────


def _snooze_date(until: Optional[str], today: date) -> date:
    if until in (None, "", "tomorrow"):
        return today + timedelta(days=1)
    if until == "friday":
        return today + timedelta(days=(4 - today.weekday()) % 7 or 7)
    if until == "next_week":
        return today + timedelta(days=(0 - today.weekday()) % 7 or 7)
    try:
        return date.fromisoformat(until)
    except ValueError as exc:
        raise CompanionError(f"cannot snooze until {until!r}") from exc


def _topic(note: dict[str, Any], store: dict[str, Any], interests: dict[str, Any]) -> str:
    why = _why("", note["items"], store, interests)
    if why["title"]:
        return why["title"]
    ref = next(iter(note["items"]), "")
    return (store["items"].get(ref) or interests["interests"].get(ref) or {}).get("description", "") or ref


def _set_item(item: dict[str, Any], action: str, until: Optional[date], topic: str, stamp: str) -> None:
    status = _ACTIONS[action]
    if action == "done":
        item["handled_at"] = stamp
    if action == "mute":
        item["muted_reason"], item["muted_topic"] = "muted from the Companion chat", topic
    if action != "undo":
        item["status"] = status
    else:
        item["status"] = companion.OPEN
        for key in ("muted_reason", "muted_topic", "handled_at"):
            item.pop(key, None)
    if action == "snooze":
        item["snooze_until"] = until.isoformat()
    else:
        item.pop("snooze_until", None)


def _set_interest(interest: dict[str, Any], action: str, until: Optional[date], topic: str, stamp: str) -> None:
    """A mute is sticky (``muted_at``: the nightly regroup keeps the status); a snooze is a date the
    check skips the interest until; done changes nothing, the note is answered."""
    if action == "mute":
        interest.update(status="muted", muted_at=stamp, muted_topic=topic)
    elif action == "snooze":
        interest["snooze_until"] = until.isoformat()
    elif action == "undo":
        for key in ("muted_at", "muted_topic", "snooze_until"):
            interest.pop(key, None)
        if interest.get("status") == "muted":
            interest["status"] = "active"


def act(home: Path, note_id: str, action: str, *, until: Optional[str] = None,
        now: Optional[datetime] = None) -> dict[str, Any]:
    """The ``companion.act`` result: set the note's state and the status of the items it names."""
    if action not in _ACTIONS:
        raise CompanionError(f"unknown action {action!r}")
    store_dir = _store_dir(home)
    with companion.locked(store_dir):
        store = companion.load_store(store_dir)
        note = _notes(store).get(note_id)
        if note is None:
            raise CompanionError(f"no note {note_id!r}")
        interests = companion_interests.load_interests(store_dir)
        now = _now(store, now)
        until_day = _snooze_date(until, now.date()) if action == "snooze" else None
        topic = _topic(note, store, interests)
        for ref in note["items"]:
            if ref in store["items"]:
                _set_item(store["items"][ref], action, until_day, topic, now.isoformat())
            elif ref in interests["interests"]:
                _set_interest(interests["interests"][ref], action, until_day, topic, now.isoformat())
            elif ":" in ref and action in _FEED_FEEDBACK:
                from cron import companion_world
                companion_world.apply_feedback(
                    store, ref, _FEED_FEEDBACK[action], now,
                    until=until_day.isoformat() if until_day else None, store_dir=store_dir)
        quiet = store.setdefault("quiet", [])
        if action == "mute" and topic and topic not in quiet:
            quiet.append(topic)
            note["quiet_topic"] = topic
        if action == "undo" and note.pop("quiet_topic", None) in quiet:
            quiet.remove(topic)
        note["state"] = _NOTE_STATES[action]
        note["snooze_until"] = until_day.isoformat() if until_day else None
        companion.save_store(store_dir, store)
        if any(r in interests["interests"] for r in note["items"]):
            companion_interests.save_interests(store_dir, interests)
        return _note_view(note)


# ── chats forked from the Companion ───────────────────────────────────────────────────────────


def _chat_title(visible: str) -> str:
    first = re.split(r"(?<=[.!?])\s", visible.splitlines()[0].strip(), maxsplit=1)[0] if visible.strip() else ""
    first = first or TITLE
    return first if len(first) <= MAX_TITLE else first[: MAX_TITLE - 1].rstrip() + "\u2026"


def _seed_chat(persistence: Any, home: Path, title: str, row: Any, *, parent: Optional[str]) -> tuple[str, str]:
    """A new normal chat holding one seeded assistant message; no turn. Returns ``(id, title)``."""
    from hermes_constants import profile_name_for_home
    from persistence.conversation.sessions import NewSession
    from session_rules.session_ids import new_session_id
    session_id = new_session_id()
    persistence.sessions.create(NewSession(
        session_id=session_id, source=SOURCE, parent_session_id=parent,
        model_config={"_branched_from": parent} if parent else None,
        profile_name=profile_name_for_home(home) or None))
    title = persistence.sessions.next_title_in_lineage(title)
    persistence.messages.append(session_id, row)
    persistence.sessions.set_title(session_id, title)
    return session_id, title


def reply(home: Path, note_id: str) -> dict[str, Any]:
    """The ``companion.reply`` result: the chat forked from a note, made on the first call and the same
    chat afterwards."""
    store_dir = _store_dir(home)
    with companion.locked(store_dir):
        store = companion.load_store(store_dir)
        note = _notes(store).get(note_id)
        if note is None:
            raise CompanionError(f"no note {note_id!r}")
        with _persistence(home) as persistence:
            if note.get("chat_id") and persistence.sessions.get(note["chat_id"]) is not None:
                return {"session_id": note["chat_id"], "title": note["chat_title"], "created": False}
            interests = companion_interests.load_interests(store_dir)
            visible = _visible(note["text"])
            metadata = {"note_id": note_id, "items": note["items"],
                        "why": _why(visible, note["items"], store, interests), "origin_session": SESSION_ID}
            session_id, title = _seed_chat(persistence, home, _chat_title(visible), _note_row(visible, metadata),
                                           parent=SESSION_ID)
        note["chat_id"], note["chat_title"] = session_id, title
        companion.save_store(store_dir, store)
        return {"session_id": session_id, "title": title, "created": True}


def context_summary(store: dict[str, Any], interests: dict[str, Any]) -> str:
    """What the Companion knows, as plain text for a fresh chat's first message."""
    settings = store["settings"]
    threads = _threads(store)
    lines = ["This is my Companion's context, so you know what it is watching for me."]
    lines.append("Open threads:" if threads else "Open threads: none.")
    lines += [f"- {t['title']}" + (f" ({t['sub']})" if t["sub"] else "") + (" [muted]" if t["muted"] else "")
              for t in threads]
    names = _interest_names(store, interests)
    lines.append("Interests: " + (", ".join(names) if names else "none."))
    lines.append("Quiet topics (never mention): " + (", ".join(store.get("quiet") or []) or "none."))
    lines.append(f"Settings: daily cap {settings['daily_cap']} messages, active "
                 f"{settings['active_start_hour']}:00 to {settings['active_end_hour']}:00 {settings['timezone']}.")
    return "\n".join(lines)


def fresh(home: Path) -> dict[str, Any]:
    """The ``companion.fresh`` result: a new normal chat seeded with the Companion's context."""
    store_dir = _store_dir(home)
    with companion.locked(store_dir):
        store = companion.load_store(store_dir)
        interests = companion_interests.load_interests(store_dir)
    from agent import authorship
    from persistence.conversation.messages import NewMessage
    row = NewMessage(role="assistant", content=context_summary(store, interests),
                     display_metadata={authorship.AUTHORSHIP: authorship.injected(authorship.NOTE)})
    with _persistence(home) as persistence:
        session_id, title = _seed_chat(persistence, home, FRESH_TITLE, row, parent=None)
    return {"session_id": session_id, "title": title}


# ── settings ──────────────────────────────────────────────────────────────────────────────────

_INT_SETTINGS = ("daily_cap", "active_start_hour", "active_end_hour", "min_gap_hours")
_TEXT_SETTINGS = {"user_name": 80, "github_user": 80}


def _int_setting(key: str, value: Any) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise CompanionError(f"{key} must be a whole number") from exc
    top = {"daily_cap": 50, "active_start_hour": 23, "active_end_hour": 24, "min_gap_hours": 24}[key]
    if not 0 <= number <= top:
        raise CompanionError(f"{key} must be between 0 and {top}")
    return number


def _flag(key: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise CompanionError(f"{key} must be true or false")
    return value


def _mute_thread(store: dict[str, Any], interests: dict[str, Any], ref: str, muted: bool, stamp: str) -> None:
    if ref in store["items"]:
        item = store["items"][ref]
        if muted:
            item["status"], item["muted_reason"] = "muted", "muted from the Companion chat"
        elif item.get("status") in ("muted", "snoozed"):
            item["status"] = companion.OPEN
            for key in ("muted_reason", "muted_topic", "snooze_until"):
                item.pop(key, None)
    elif ref in interests["interests"]:
        _set_interest(interests["interests"][ref], "mute" if muted else "undo", None, "", stamp)
    else:
        raise CompanionError(f"no thread {ref!r}")


def _remove_quiet(store: dict[str, Any], interests: dict[str, Any], topic: str) -> None:
    """Take a topic off the quiet list and reopen what was muted under it."""
    if topic in store.get("quiet", []):
        store["quiet"].remove(topic)
    for item in store["items"].values():
        if item.get("status") == "muted" and item.get("muted_topic") == topic:
            _set_item(item, "undo", None, "", "")
    for interest in interests["interests"].values():
        if interest.get("muted_topic") == topic:
            _set_interest(interest, "undo", None, "", "")


def _remove_interest(store: dict[str, Any], interests: dict[str, Any], name: str, stamp: str) -> None:
    for interest in interests["interests"].values():
        if name in (interest.get("name"), interest.get("id")):
            _set_interest(interest, "mute", None, interest.get("name") or "", stamp)
            return
    for item in store["items"].values():
        if item.get("kind") == "interest" and name in (item.get("description"), item["id"]):
            _set_item(item, "mute", None, name, stamp)
            return
    raise CompanionError(f"no interest {name!r}")


def update_settings(home: Path, params: dict[str, Any], *, now: Optional[datetime] = None) -> dict[str, Any]:
    """The ``companion.settings`` result: apply the given changes, answer the new :func:`state`."""
    store_dir = _store_dir(home)
    _adopt(home)
    with companion.locked(store_dir):
        store = companion.load_store(store_dir)
        interests = companion_interests.load_interests(store_dir)
        stamp = _now(store, now).isoformat()
        settings = store["settings"]
        for key in _INT_SETTINGS:
            if params.get(key) is not None:
                settings[key] = _int_setting(key, params[key])
        for key, limit in _TEXT_SETTINGS.items():
            if params.get(key) is not None:
                if not isinstance(params[key], str):
                    raise CompanionError(f"{key} must be text")
                settings[key] = str(params[key]).strip()[:limit]
        if params.get("digest_time") is not None:
            settings["digest_time"] = _digest_time(settings, params["digest_time"])
        if params.get("sources") is not None:
            _set_sources(settings, params["sources"])
        for key in ("covered_add", "covered_remove"):
            if params.get(key) is not None and not (
                    isinstance(params[key], list) and all(isinstance(t, str) for t in params[key])):
                raise CompanionError(f"{key} must be a list of topics")
        covered = list(settings.get("covered_topics") or [])
        covered += [t for t in dict.fromkeys(_clean_topics(params.get("covered_add"))) if t not in covered]
        drop = set(_clean_topics(params.get("covered_remove")))
        settings["covered_topics"] = [t for t in covered if t not in drop]
        if params.get("enabled") is not None:
            settings["enabled"] = _flag("enabled", params["enabled"])
        if params.get("forward") is not None:
            store["settings"]["forward"] = bool(params["forward"])
        optout = list(store["settings"].get("forward_optout") or [])
        optout += [c for c in _as_list(params.get("forward_optout_add")) if c and c not in optout]
        drop = set(_as_list(params.get("forward_optout_remove")))
        store["settings"]["forward_optout"] = [c for c in optout if c not in drop]
        quiet = store.setdefault("quiet", [])
        for topic in _as_list(params.get("quiet_add")):
            if topic and topic not in quiet:
                quiet.append(topic)
        for topic in _as_list(params.get("quiet_remove")):
            _remove_quiet(store, interests, topic)
        for name in _as_list(params.get("interest_remove")):
            _remove_interest(store, interests, name, stamp)
        if params.get("thread_mute"):
            _mute_thread(store, interests, params["thread_mute"]["id"], bool(params["thread_mute"]["muted"]), stamp)
        companion.save_store(store_dir, store)
        if interests["interests"]:
            companion_interests.save_interests(store_dir, interests)
    if any(params.get(k) is not None for k in ("active_start_hour", "active_end_hour", "digest_time")):
        _sync_job_schedules(store)
    if params.get("enabled") is not None:
        _apply_enabled(store, store["settings"]["enabled"])
    return state(home, now=now)


def _clean_topics(value: Any) -> list[str]:
    return [t.strip() for t in _as_list(value) if isinstance(t, str) and t.strip()]


def _digest_time(settings: dict[str, Any], value: Any) -> str:
    """The digest's saved ``HH:MM``; it must fall inside the active hours being saved with it."""
    try:
        hour, minute = companion.parse_clock(value)
    except ValueError as exc:
        raise CompanionError(str(exc)) from exc
    if not companion.in_active_hours(settings, hour):
        raise CompanionError(f"the digest time {hour:02d}:{minute:02d} is outside the active hours "
                             f"({companion.active_hours_label(settings)})")
    return f"{hour:02d}:{minute:02d}"


def _set_sources(settings: dict[str, Any], changes: Any) -> None:
    from cron.companion_sources import ADAPTERS
    known = {cls.name for cls in ADAPTERS}
    if not isinstance(changes, dict):
        raise CompanionError("sources must be a map of source name to on or off")
    unknown = sorted(set(changes) - known)
    if unknown:
        raise CompanionError(f"unknown source {unknown[0]!r}")
    settings["sources"] = {**(settings.get("sources") or {}), **{k: bool(v) for k, v in changes.items()}}


def _apply_enabled(store: dict[str, Any], enabled: bool) -> None:
    """The switch: pause the check, digest and discovery jobs, or resume them (``jobs.resume_job``
    recomputes ``next_run_at`` from now, so a slot missed during the pause is skipped). A job already
    in the wanted state is left alone. A failure is raised: a half-applied switch must not look saved."""
    from cron import jobs
    settings = store["settings"]
    for key in ("check_job_id", "digest_job_id", "discovery_job_id"):
        job = jobs.get_job(settings[key]) if settings.get(key) else None
        if job is None:
            continue
        paused = job.get("state") == "paused" or job.get("enabled") is False
        if enabled and paused:
            jobs.resume_job(job["id"])
        elif not enabled and not paused:
            jobs.pause_job(job["id"], reason="Companion is off in settings")


def _sync_job_schedules(store: dict[str, Any]) -> None:
    """Move the check and digest jobs to the schedules the saved active hours imply; a job that
    cannot be rewritten is logged, never silently left on the old hours."""
    from cron import jobs
    try:
        companion.sync_schedules(store, get_job=jobs.get_job, update_job=jobs.update_job)
    except Exception:  # health: allow BLE001 -- the settings are saved; the gate and digest still honor them
        logger.warning("companion: could not move the check/digest schedules to the new active hours",
                       exc_info=True)


def _as_list(value: Any) -> list[str]:
    if not value:
        return []
    return [value] if isinstance(value, str) else list(value)


def strip_for_job(job: dict, text: str) -> str:
    """``text`` for a non-companion target (Telegram, a room): a Companion job's ``[ref <id>]`` tags are
    removed, since only the Companion chat's metadata needs them."""
    from hermes_constants import get_hermes_home
    if "[ref " not in (text or ""):
        return text
    jid = str(job.get("id") or "")
    try:
        settings = companion.load_store(_store_dir(get_hermes_home()))["settings"]
    except Exception:  # health: allow BLE001 -- unreadable store: fall back on the job's own deliver list
        settings = {}
    ours = jid and jid in (settings.get("check_job_id"), settings.get("digest_job_id"))
    if ours or any(is_companion_deliver_token(p) for p in str(job.get("deliver") or "").split(",")):
        return companion.strip_ref_tags(text)
    return text

"""Proactive companion, interests: the topics the user keeps coming back to over weeks, found from
a long window of his own chat messages (a sample per chat per week), the folders his chats are
bound to, the skills his agents use and his memory notes (a weak prior).

They live in ``interests.json`` next to the open loops' ``store.json``; they decay slowly (weeks
without a mention) instead of expiring after 14 days. The daytime check gets the strongest ones
that are due for a news check (see :func:`due_for_check`).
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import os
import re
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from cron.companion import ChatReader, _clip, locked

MIN_SAMPLE_CHARS = 12

DEFAULT_SETTINGS: dict[str, Any] = {
    "interest_window_days": 90,
    "interest_sample_per_week": 2,
    "interest_sample_chars": 160,
    "interest_batch_chars": 30000,
    "interest_min_weeks": 2,
    "interest_span_weeks": 3,  # one chat counts as recurring only over this many weeks
    # A chat he keeps open this many days is a span on its own, for the topics that make up at
    # least this share of its messages (a chore asked once in a long chat does not borrow it).
    "interest_chat_span_share": 0.25,
    # A repo owns an interest only with sustained work of his: commits on this many distinct days,
    # spread over at least interest_min_weeks weeks (two commits in one sitting is a one-off script).
    "interest_repo_min_days": 3,
    # A chat in which agents loaded a skill this many times is tied to that skill's topic.
    "interest_skill_chat_loads": 2,
    "interest_half_life_days": 30,
    "interest_stale_days": 45,
    "interest_regroup_days": 7,
    "interest_check_hours": 72,
    "interest_check_max": 3,
    "interest_seen_urls": 40,
    # Work interests (his job, not his hobbies) weigh this much of their evidence, so his
    # personal interests lead; the daytime check looks them up only for major news.
    "interest_work_weight": 0.25,
    "interest_work_folders": ["/work/"],  # a chat bound under a folder containing one is work
    "interest_work_titles": ["ticket", "askswsupport", "ibm account", "sev-1", "sev1", "ts0"],
    "interest_work_skills": ["ticket-handling", "sev1-tracker", "askswsupport-*",
                             "time-entry-review"],
    "interest_work_skill_categories": ["tfe-support"],
    # Durable signals (a skill he uses, a repo he commits to, a project folder) give an interest a
    # floor weight that decays slowly; chat mentions add on top. Labels are looked up this far back
    # (sparsely, one sample a week) for interests that have a durable signal.
    "interest_floor_weight": 6.0,
    "interest_floor_half_life_days": 180,
    "interest_durable_window_days": 365,
    "interest_repo_days": 365,
}


def _week(at: datetime) -> str:
    year, week, _ = at.isocalendar()
    return f"{year}-W{week:02d}"


def _bindings(home: Path) -> dict[str, str]:
    """Session id -> the device folder the chat is bound to."""
    try:
        data = json.loads((Path(home) / "device" / "bindings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    rows = data.get("bindings") if isinstance(data, dict) else None
    return {sid: b["dir"] for sid, b in (rows or {}).items()
            if isinstance(b, dict) and isinstance(b.get("dir"), str)}


def _merge_corpus(recent: list[dict[str, Any]], older: list[dict[str, Any]],
                  recent_since_week: str) -> list[dict[str, Any]]:
    """The recent corpus plus the weeks before it from the sparse long-window read."""
    chats = {c["session_id"]: c for c in recent}
    for chat in older:
        weeks = [w for w in chat["weeks"] if w["week"] < recent_since_week]
        if not weeks:
            continue
        if chat["session_id"] in chats:
            have = chats[chat["session_id"]]
            have["weeks"] = sorted(weeks + have["weeks"], key=lambda w: w["week"])
        else:
            chats[chat["session_id"]] = {**chat, "weeks": weeks}
    return list(chats.values())


def _spread(texts: list[str], count: int) -> list[str]:
    if len(texts) <= count:
        return texts
    step = (len(texts) - 1) / max(count - 1, 1)
    return [texts[round(i * step)] for i in range(count)]


def read_corpus(reader: ChatReader, home: Path, since: datetime, *, per_week: int = 2,
                clip: int = 160) -> list[dict[str, Any]]:
    """His chats since ``since``: title, bound folder and, per ISO week, how many messages he
    wrote, the newest message id and a sample of at most ``per_week`` of them (clipped, spread
    over the week, skipping one-word replies)."""
    bound = _bindings(home)
    chats: dict[str, dict[str, Any]] = {}
    for msg in reader.user_history(since):
        chat = chats.setdefault(msg["session_id"], {
            "session_id": msg["session_id"], "title": msg["title"],
            "folder": bound.get(msg["session_id"]) or msg["folder"], "weeks": {}})
        week = chat["weeks"].setdefault(_week(msg["at"]), {
            "week": _week(msg["at"]), "messages": 0, "last_id": 0, "texts": []})
        week["messages"] += 1
        week["last_id"] = msg["id"]
        week["last_at"] = msg["at"].isoformat(timespec="minutes")
        week.setdefault("first_at", week["last_at"])
        text = _clip(msg["text"] or "", clip)
        if len(text) >= MIN_SAMPLE_CHARS:
            week["texts"].append(text)
    out = []
    for chat in chats.values():
        weeks = []
        for week in sorted(chat["weeks"].values(), key=lambda w: w["week"]):
            texts = week.pop("texts")
            weeks.append({**week, "sample": _spread(texts, per_week)})
        out.append({**chat, "weeks": weeks})
    return out


INTERESTS_NAME = "interests.json"


def _empty() -> dict[str, Any]:
    return {"version": 1, "interests": {}, "tags": {}}


def load_interests(store_dir: Path) -> dict[str, Any]:
    path = Path(store_dir) / INTERESTS_NAME
    state = _empty()
    if path.is_file():
        state.update(json.loads(path.read_text(encoding="utf-8-sig")))
    return state


def save_interests(store_dir: Path, state: dict[str, Any]) -> None:
    store_dir = Path(store_dir)
    store_dir.mkdir(parents=True, exist_ok=True)
    tmp = store_dir / (INTERESTS_NAME + ".tmp")
    tmp.write_text(json.dumps(state, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, store_dir / INTERESTS_NAME)


TAG_INSTRUCTIONS = """You label what one person's chats with his AI agents are about, so an \
assistant can learn his lasting interests. Each entry is one chat in one week: its key, the chat \
title, the folder the chat works in (if any) and a few of his own messages from that week.

For each key give 0 to 3 short topic labels (2 to 5 words, lowercase) naming the lasting SUBJECT \
behind the messages: the hobby, field, product, project, game, book series or technology. Name the \
subject, not the chore: "amateur radio software", not "fix bridge bug"; "home kubernetes cluster", not \
"restart a pod". A one-off errand (an order, a bill, a support call, an appointment) gets a label \
for that errand, like "video game order". Reuse a label from the known labels list whenever it fits, \
so the same subject always gets the same words. Skip his health, other people's private lives, \
credentials and complaints about the agent itself; give an empty list when nothing fits.

Answer with JSON only: {"tags": {"<key>": ["label", ...]}}"""


def _json_reply(reply: str, key: str) -> Any:
    text = reply or ""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"interests reply is not JSON: {text[:200]!r}")
    data = json.loads(text[start:end + 1])
    if not isinstance(data, dict) or key not in data:
        raise ValueError(f"interests reply has no {key!r}")
    return data[key]


def _label(text: Any) -> str:
    return " ".join(str(text or "").lower().split())[:60]


def _known_labels(state: dict[str, Any]) -> list[str]:
    counts: dict[str, int] = {}
    for weeks in state["tags"].values():
        for row in weeks.values():
            for lab in row.get("labels") or []:
                counts[lab] = counts.get(lab, 0) + 1
    return sorted(counts, key=lambda lab: (-counts[lab], lab))[:200]


def _untagged(state: dict[str, Any], corpus: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for chat in corpus:
        cached = state["tags"].get(chat["session_id"], {})
        for week in chat["weeks"]:
            if not week["sample"] or cached.get(week["week"], {}).get("last_id") == week["last_id"]:
                continue
            rows.append({"key": "", "title": chat["title"],
                         "folder": chat["folder"], "his_messages": week["sample"],
                         "_chat": chat, "_week": week})
    return rows


def _note_weeks(state: dict[str, Any], corpus: list[dict[str, Any]]) -> None:
    """Keep the shape of every chat (when each week began and ended, how many messages) even for
    weeks with nothing to label, so a chat's span and its topics' share of it can be measured."""
    for chat in corpus:
        rows = state["tags"].setdefault(chat["session_id"], {})
        for week in chat["weeks"]:
            row = rows.get(week["week"])
            if row is None and not week["sample"]:
                rows[week["week"]] = {
                    "labels": [], "last_id": week["last_id"], "messages": week["messages"],
                    "last_at": week["last_at"], "first_at": week.get("first_at") or week["last_at"],
                    "title": chat["title"], "folder": chat["folder"]}
            elif row is not None and row.get("last_id") == week["last_id"]:
                row.setdefault("first_at", week.get("first_at") or week["last_at"])


def _note_skill_loads(state: dict[str, Any], loads: list[dict[str, Any]]) -> None:
    """Per chat and ISO week, how often each skill was loaded: the chats that back a skill."""
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    for load in loads:
        row = seen.setdefault((load["session_id"], _week(load["at"])), {"skills": {}, "last_at": ""})
        row["skills"][load["skill"]] = row["skills"].get(load["skill"], 0) + 1
        row["last_at"] = max(row["last_at"], load["at"].isoformat(timespec="minutes"))
    uses = state.setdefault("skill_uses", {})
    for (sid, week), row in seen.items():
        uses.setdefault(sid, {})[week] = row


def _skill_chats(state: dict[str, Any], since_week: str, settings: dict[str, Any]
                 ) -> dict[str, dict[str, dict[str, Any]]]:
    """skill -> chat -> {weeks, loads, last_at} for chats that loaded it often enough."""
    totals: dict[str, dict[str, dict[str, Any]]] = {}
    for sid, weeks in (state.get("skill_uses") or {}).items():
        for week, row in weeks.items():
            if week < since_week:
                continue
            for skill, n in (row.get("skills") or {}).items():
                t = totals.setdefault(skill, {}).setdefault(sid, {"weeks": set(), "loads": 0,
                                                                  "last_at": ""})
                t["weeks"].add(week)
                t["loads"] += int(n)
                t["last_at"] = max(t["last_at"], row.get("last_at") or "")
    need = int(settings["interest_skill_chat_loads"])
    return {skill: {sid: t for sid, t in chats.items() if t["loads"] >= need}
            for skill, chats in totals.items()}


def _tag(state: dict[str, Any], corpus: list[dict[str, Any]], llm: Callable[[str], str],
         budget: int) -> int:
    """Label every chat-week whose newest message changed since it was last labeled."""
    _note_weeks(state, corpus)
    rows = _untagged(state, corpus)
    calls = 0
    for batch in _chunks(rows, budget):
        for n, row in enumerate(batch, 1):
            row["key"] = f"k{n}"  # short keys: session ids would cost output tokens per row
        public = [{k: v for k, v in r.items() if not k.startswith("_")} for r in batch]
        prompt = (f"{TAG_INSTRUCTIONS}\n\nKnown labels: {json.dumps(_known_labels(state))}"
                  f"\n\nChat-weeks:\n{json.dumps(public, ensure_ascii=False, indent=1)}")
        found = _json_reply(llm(prompt), "tags")
        calls += 1
        for row in batch:
            labels = found.get(row["key"]) if isinstance(found, dict) else None
            labels = [_label(lab) for lab in (labels or []) if _label(lab)][:3]
            week = row["_week"]
            state["tags"].setdefault(row["_chat"]["session_id"], {})[week["week"]] = {
                "labels": labels, "last_id": week["last_id"], "messages": week["messages"],
                "last_at": week["last_at"], "first_at": week.get("first_at") or week["last_at"],
                "title": row["_chat"]["title"],
                "folder": row["_chat"]["folder"]}
    return calls


GROUP_INSTRUCTIONS = """You keep the list of one person's lasting interests, so a quiet assistant \
can tell him concrete news about them (a release, a new paper, firmware, an event, a new chapter). \
You get:
- labels: topic labels from his chats over the last months, each with how many different weeks \
and chats it came up in, how many messages he wrote, and when he last mentioned it;
- folders: the project folders his chats work in, with how many chats;
- chat_titles: what his chats are called, with their folder;
- skills: the procedures his agents use most for him;\
- repos: his own code repositories with recent commits (a repo may hold a family of crates or packages; \
such a family is one project, so name it for the project, not for one crate);
- notes: his saved profile and memory notes. They are a weak hint only: never make an interest \
from the notes alone;
- known: the interests already on the list, with their ids.

A skill his agents loaded again and again inside a chat (chat_skills) ties that chat to the skill's \
subject: one chat can back several interests (a chat about a radio project that also does the \
board design and RF work backs both), so give an interest its skills even when its chat labels went \
to another interest.

Group labels that are the same subject into one interest (a hobby, field, product, project he \
builds or uses, game, book series or technology). Prefer subjects that recur over several weeks or \
chats; a one-off errand (an order, a bill, an appointment, a single support case) is still \
reported, with its labels, so its low weight shows, but never merge it into a real interest. For \
each interest give: "ref" (the known id when it is the same subject, else empty), "name" (at most \
6 words), "labels" (the exact labels it covers, from the list), "folders" and "skills" (the exact \
entries from those lists that belong to it, may be empty), "in_notes" (true when the notes mention \
it) and "news": one line saying what kind of news would matter to him, concrete enough to search \
for (for example "new firmware releases for a radio project" or "new chapters of a web \
novel"). Leave "news" empty for an errand or private work with no outside news to look for (an \
order, a case, an internal review). Keep every known interest that still fits, with its ref. Skip his health, other \
people's private lives and credentials.

Name and describe a project from its whole description: all of its labels, the chat titles and \
the folder it lives in, not from one sample or the most frequent label. A project that spans \
many platforms or targets is named for the whole project, never for one target. A known interest \
with a "pinned" entry has been corrected by the user: keep its ref, and do not rename it or \
rewrite its news or kind; its pinned name, news and kind win.

Give each interest a "kind": "work" when it is his job (his employer's product support, \
tickets, customer cases, account reviews, internal tooling for them) and "personal" otherwise \
(hobbies, his own projects, games, books). Chat titles and folders under a work directory are \
the strongest hint; the code also checks them.

Answer with JSON only: {"interests": [{"ref": "", "name": "", "labels": [], "folders": [], \
"skills": [], "repos": [], "in_notes": false, "news": "", "kind": "personal"}]}"""


def _label_stats(state: dict[str, Any], since_week: str) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    for sid, weeks in state["tags"].items():
        for week, row in weeks.items():
            if week < since_week:
                continue
            for lab in row.get("labels") or []:
                s = stats.setdefault(lab, {"weeks": set(), "chats": set(), "messages": 0,
                                           "last_at": "", "rows": {}})
                # a week that carried several labels splits its messages among them
                s["rows"][(sid, week)] = int(row.get("messages") or 0) / max(len(row["labels"]), 1)
                s["weeks"].add(week)
                s["chats"].add(sid)
                s["messages"] += int(row.get("messages") or 0)
                s["last_at"] = max(s["last_at"], row.get("last_at") or "")
    return stats


def _week_start(week: str) -> datetime:
    year, number = week.split("-W")
    return datetime.fromisocalendar(int(year), int(number), 1).astimezone()


def _chat_shapes(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per chat: the days between its first and last message and its total messages, from the
    chat-weeks seen (a row without exact times counts as its whole ISO week)."""
    shapes: dict[str, dict[str, Any]] = {}
    for sid, weeks in state["tags"].items():
        firsts, lasts, total = [], [], 0
        for week, row in weeks.items():
            try:
                start = row.get("first_at") or row.get("last_at")
                firsts.append(datetime.fromisoformat(start) if start else _week_start(week))
                lasts.append(datetime.fromisoformat(row["last_at"]) if row.get("last_at")
                             else _week_start(week) + timedelta(days=6))
            except ValueError:
                continue
            total += int(row.get("messages") or 0)
        if firsts and lasts:
            shapes[sid] = {"days": max((max(lasts) - min(firsts)).days, 0), "messages": total}
    return shapes


def _folders(state: dict[str, Any], since_week: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for weeks in state["tags"].values():
        folders = {row.get("folder") for week, row in weeks.items() if week >= since_week}
        for folder in folders:
            if folder and not folder.startswith("/opt/data/"):
                counts[folder] = counts.get(folder, 0) + 1
    return counts


def _titles(state: dict[str, Any], since_week: str) -> list[dict[str, Any]]:
    """Chat titles (with their folder) of the window, most active first, so a project is named
    from what its chats are called and not from one message."""
    seen: dict[tuple[str, str], int] = {}
    for weeks in state["tags"].values():
        for week, row in weeks.items():
            if week >= since_week and row.get("title"):
                key = (str(row["title"]), str(row.get("folder") or ""))
                seen[key] = seen.get(key, 0) + int(row.get("messages") or 0)
    top = sorted(seen.items(), key=lambda kv: (-kv[1], kv[0]))[:150]
    return [{"title": t, "folder": f, "messages": n} for (t, f), n in top]


def _group_prompt(state: dict[str, Any], stats: dict[str, dict[str, Any]],
                  folders: dict[str, int], priors: dict[str, Any],
                  since_week: str = "") -> str:
    labels = sorted(({"label": lab, "weeks": len(s["weeks"]), "chats": len(s["chats"]),
                      "messages": s["messages"], "last": s["last_at"][:10]}
                     for lab, s in stats.items()),
                    key=lambda r: (-r["weeks"], -r["chats"], r["label"]))
    known = [{"id": i["id"], "name": i["name"], "labels": i.get("labels") or [],
              "news": i.get("news") or "", "kind": i.get("kind") or "personal",
              **({"pinned": i["pinned"]} if i.get("pinned") else {})}
             for i in state["interests"].values() if i.get("status") != "merged"]
    parts = {"labels": labels,
             "folders": [{"folder": f, "chats": n} for f, n in
                         sorted(folders.items(), key=lambda kv: -kv[1])],
             "chat_titles": _titles(state, since_week),
             "skills": priors.get("skills") or [],
             "chat_skills": [{"skill": skill, "chats": len(chats),
                              "weeks": len(set().union(*(c["weeks"] for c in chats.values())))}
                             for skill, chats in sorted(_skill_chats(
                                 state, since_week, DEFAULT_SETTINGS).items()) if chats],
             "repos": [{k: r.get(k) for k in ("name", "commits_1y", "crates") if r.get(k)}
                       for r in priors.get("repos") or []],
             "notes": _clip(str(priors.get("notes") or ""), 6000),
             "known": known}
    return f"{GROUP_INSTRUCTIONS}\n\n" + "\n\n".join(
        f"{name}:\n{json.dumps(value, ensure_ascii=False)}" for name, value in parts.items())


def _iso_week_start(now: datetime, days: int) -> str:
    return _week(now - timedelta(days=days))


def _durable(item: dict[str, Any], priors: dict[str, Any], now: datetime,
             settings: dict[str, Any]) -> float:
    """The floor weight from signals that do not need a chat: skills he uses and repos he commits
    to for this interest (his notes alone never count). Decays with ``interest_floor_half_life_days``
    from the newest of those. Keeps its last known evidence when ``priors`` is empty."""
    skills = {s["name"]: s for s in priors.get("skills") or [] if isinstance(s, dict)}
    repos = {r["name"]: r for r in priors.get("repos") or [] if isinstance(r, dict)}
    used = [skills[n] for n in item.get("skills") or [] if n in skills]
    commits = [repos[n] for n in item.get("repos") or [] if n in repos]
    if used or commits:
        stamps = [x.get("last_used") for x in used] + [x.get("last_commit") for x in commits]
        stamps = [t for t in stamps if t]
        item["durable_at"] = max(stamps) if stamps else now.isoformat()
        item["durable_kinds"] = bool(used) + bool(commits) + bool(item.get("folders"))
        item["durable_commits"] = sum(int(x.get("commits_1y") or 0) for x in commits)
    if not item.get("durable_at"):
        return 0.0
    last = datetime.fromisoformat(item["durable_at"])
    idle = max((now - last).days, 0)
    base = float(settings["interest_floor_weight"]) + 0.5 * max(item.get("durable_kinds", 1) - 1, 0) \
        + min(int(item.get("durable_commits") or 0), 100) / 100
    return round(base * 0.5 ** (idle / float(settings["interest_floor_half_life_days"])), 2)


def _recurs(weeks: int, chats: int, settings: dict[str, Any]) -> bool:
    """He comes back to it: in at least ``interest_min_weeks`` weeks, and either in separate chats
    or across ``interest_span_weeks`` weeks (one chat open a fortnight is still one errand)."""
    return weeks >= int(settings["interest_min_weeks"]) and (
        chats >= 2 or weeks >= int(settings["interest_span_weeks"]))


def _sustained(repo: Optional[dict[str, Any]], settings: dict[str, Any]) -> bool:
    """A repo shows sustained work of his: commits on several distinct days spread over weeks.
    A row with no commit detail (a GitHub listing alone) cannot be judged and counts."""
    if not repo or repo.get("commit_days") is None:
        return True
    return (int(repo["commit_days"]) >= int(settings["interest_repo_min_days"])
            and int(repo.get("commit_span_days") or 0) >= 7 * int(settings["interest_min_weeks"]))


def _owned(item: dict[str, Any], repos: Optional[dict[str, dict[str, Any]]] = None,
           settings: Optional[dict[str, Any]] = None) -> bool:
    """Strong ownership: a repository he works on over time for it, or two or more of his skills.
    One skill, a project folder, a note or a burst of commits in one sitting is not enough: any
    chat can run in a folder or use a skill."""
    settings = settings or DEFAULT_SETTINGS
    repos = repos or {}
    return (any(_sustained(repos.get(name), settings) for name in item.get("repos") or [])
            or len(item.get("skills") or []) >= 2)


def _skills_label(item: dict[str, Any]) -> str:
    """The stable label of an interest with no chat label: its skills, named by themselves."""
    return _label(" + ".join(sorted(item.get("skills") or [])))


def listed(state: dict[str, Any]) -> list[dict[str, Any]]:
    """The interests to show: not merged away and not a one-off task."""
    return [i for i in state["interests"].values()
            if i.get("status") not in ("merged", "task") and _clip(str(i.get("name") or ""), 80)]


def _spans_weeks(item: dict[str, Any], stats: dict[str, dict[str, Any]],
                 shapes: Optional[dict[str, dict[str, Any]]], settings: dict[str, Any]) -> bool:
    """One chat he kept open for ``interest_span_weeks`` weeks is a span on its own, when the
    item's labels cover enough of what he wrote in it (weather chat checked every few days, not a
    chore asked once inside a long chat)."""
    labelled: dict[str, dict[tuple[str, str], int]] = {}
    for lab in item.get("labels") or []:
        for (sid, week), n in (stats.get(lab) or {}).get("rows", {}).items():
            labelled.setdefault(sid, {})[(sid, week)] = n
    need = 7 * int(settings["interest_span_weeks"])
    for sid, rows in labelled.items():
        shape = (shapes or {}).get(sid)
        if shape and shape["days"] >= need and shape["messages"] and \
                sum(rows.values()) / shape["messages"] >= float(settings["interest_chat_span_share"]):
            return True
    return False


def _weigh(item: dict[str, Any], stats: dict[str, dict[str, Any]], now: datetime,
           settings: dict[str, Any], floor: float = 0.0,
           shapes: Optional[dict[str, dict[str, Any]]] = None,
           repos: Optional[dict[str, dict[str, Any]]] = None,
           skill_chats: Optional[dict[str, dict[str, dict[str, Any]]]] = None) -> None:
    """Weight from the chat evidence of its labels: distinct weeks count most, then chats, then
    (log) messages; a project folder, skill or note adds a little; the sum halves for every
    ``interest_half_life_days`` without a mention. An item that recurs in fewer than
    ``interest_min_weeks`` weeks and is not owned (:func:`_owned`) is a ``task``, not an interest:
    one burst of chats is a chore however many messages it took, and it gets no durable floor."""
    weeks: set[str] = set()
    chats: set[str] = set()
    messages, last_at = 0, ""
    for lab in item.get("labels") or []:
        s = stats.get(lab)
        if s:
            weeks |= s["weeks"]
            chats |= s["chats"]
            messages += s["messages"]
            last_at = max(last_at, s["last_at"])
    # A chat in which agents keep loading one of its skills backs it too, whatever the chat's own
    # labels were (one chat can back several interests).
    for skill in item.get("skills") or []:
        for sid, t in (skill_chats or {}).get(skill, {}).items():
            weeks |= t["weeks"]
            chats.add(sid)
            last_at = max(last_at, t["last_at"])
    base = len(weeks) + 0.5 * min(len(chats), 10) + 0.5 * math.log2(1 + messages)
    if weeks:
        base += (1.0 if item.get("folders") else 0) + (0.5 if item.get("skills") else 0) \
            + (0.5 if item.get("in_notes") else 0)
    recurs = _recurs(len(weeks), len(chats), settings) or _spans_weeks(item, stats, shapes, settings)
    owned = _owned(item, repos, settings)
    if floor and not (recurs or owned):
        floor = 0.0  # a skill used once is a chore, not a hobby
    idle = (now - datetime.fromisoformat(last_at)).days if last_at else 999
    decay = 0.5 ** (max(idle, 0) / float(settings["interest_half_life_days"]))
    raw = round(base * decay, 2)
    item["floor"] = floor
    raw = max(raw, floor)
    factor = float(settings["interest_work_weight"]) if item.get("kind") == "work" else 1.0
    item.update(weeks=len(weeks), chats=len(chats), messages=messages,
                last_mentioned=last_at[:10], raw_weight=raw, weight=round(raw * factor, 2))
    if floor and not item.get("muted_at"):
        item["status"] = "active"  # a durable signal keeps it listed even with no chat lately
        return
    if item.get("muted_at"):
        item["status"] = "muted"  # the user's mute is sticky; only he lifts it
    elif not (recurs or owned):
        item["status"] = "task"
    elif idle > int(settings["interest_stale_days"]):
        item["status"] = "dormant"
    else:
        item["status"] = "active"


def _work_chat(row: dict[str, Any], settings: dict[str, Any]) -> bool:
    folder = str(row.get("folder") or "").lower()
    title = str(row.get("title") or "").lower()
    return (any(m.lower() in folder + "/" for m in settings["interest_work_folders"])
            or any(t.lower() in title for t in settings["interest_work_titles"]))


def _work_skills(priors: dict[str, Any], settings: dict[str, Any]) -> set[str]:
    out = set()
    for skill in priors.get("skills") or []:
        name = skill.get("name") if isinstance(skill, dict) else None
        if name and (any(fnmatch.fnmatch(name, pat) for pat in settings["interest_work_skills"])
                     or skill.get("category") in settings["interest_work_skill_categories"]):
            out.add(name)
    return out


def classify(item: dict[str, Any], state: dict[str, Any], stats: dict[str, dict[str, Any]],
             priors: dict[str, Any], settings: dict[str, Any]) -> str:
    """``work`` or ``personal``. The user's pin wins; then a work signal: half or more of the
    item's chats are bound under a work folder or titled like a ticket or account review, or one of
    its skills is a work skill; then the model's own ``model_kind``."""
    pinned = (item.get("pinned") or {}).get("kind")
    if pinned in ("work", "personal"):
        return pinned
    chats: set[str] = set()
    for lab in item.get("labels") or []:
        chats |= (stats.get(lab) or {}).get("chats") or set()
    work = sum(1 for sid in chats
               if any(_work_chat(row, settings) for row in state["tags"].get(sid, {}).values()))
    if chats and work * 2 >= len(chats):
        return "work"
    if set(item.get("skills") or []) & _work_skills(priors, settings):
        return "work"
    return "work" if item.get("model_kind") == "work" else "personal"


def _reweigh(state: dict[str, Any], stats: dict[str, dict[str, Any]],
             recent: dict[str, dict[str, Any]], now: datetime, settings: dict[str, Any],
             priors: Optional[dict[str, Any]] = None) -> None:
    """Weigh every interest. One with a durable signal looks back over the long window of labels;
    the others over the recent one."""
    shapes = _chat_shapes(state)
    chats_recent = _skill_chats(state, _iso_week_start(now, int(settings["interest_window_days"])),
                                settings)
    chats_long = _skill_chats(state, _iso_week_start(now, max(
        int(settings["interest_durable_window_days"]), int(settings["interest_window_days"]))),
        settings)
    repos = {r["name"]: r for r in (priors or {}).get("repos") or [] if isinstance(r, dict)}
    for item in state["interests"].values():
        if item.get("status") != "merged":
            floor = _durable(item, priors or {}, now, settings)
            item["kind"] = classify(item, state, recent, priors or {}, settings)
            _weigh(item, stats if floor else recent, now, settings, floor, shapes, repos,
                   chats_long if floor else chats_recent)


def _group(state: dict[str, Any], llm: Callable[[str], str], now: datetime,
           settings: dict[str, Any], priors: dict[str, Any]) -> int:
    """Group the labels into interests with one model call, then weigh them. With no new label
    since the last grouping (and one within ``interest_regroup_days``) only re-weigh: weights,
    decay and status are pure arithmetic. Returns the number of model calls."""
    since_week = _iso_week_start(now, int(settings["interest_window_days"]))
    long_week = _iso_week_start(now, max(int(settings["interest_durable_window_days"]),
                                         int(settings["interest_window_days"])))
    stats = _label_stats(state, long_week)
    recent = _label_stats(state, since_week)
    # Labels the model already saw (grouped or left out on purpose), so an unplaced label does
    # not force a regroup every night.
    grouped = set(state.get("grouped_labels") or [])
    last = state.get("grouped_at")
    fresh = bool(last) and now - datetime.fromisoformat(last) < timedelta(
        days=float(settings["interest_regroup_days"]))
    if fresh and set(stats) <= grouped:
        _reweigh(state, stats, recent, now, settings, priors)
        return 0
    folders = _folders(state, since_week)
    repos = {r.get("name") for r in priors.get("repos") or [] if isinstance(r, dict)}
    found = _json_reply(llm(_group_prompt(state, stats, folders, priors, since_week)), "interests")
    skills = {s.get("name") for s in priors.get("skills") or [] if isinstance(s, dict)}
    claimed: set[str] = set()
    returned: set[str] = set()
    for raw in found if isinstance(found, list) else []:
        if not isinstance(raw, dict) or not _clip(str(raw.get("name") or ""), 80):
            continue
        name = _clip(str(raw["name"]), 80)
        item = state["interests"].get(str(raw.get("ref") or ""))
        if item is None:
            # A pinned interest keeps its place when the model forgets the ref and re-invents
            # it under a new name: fold in a new interest whose labels it already covers.
            asked = {lab for lab in (_label(x) for x in raw.get("labels") or []) if lab}
            item = next((i for i in state["interests"].values()
                         if i.get("pinned") and i.get("status") != "merged" and asked
                         and asked <= set(i.get("labels") or [])), None)
        if item is None:
            item_id = hashlib.sha1(_label(name).encode()).hexdigest()[:10]
            item = state["interests"].setdefault(item_id, {"id": item_id,
                                                           "first_found": now.isoformat()})
        labels = [lab for lab in dict.fromkeys(_label(x) for x in raw.get("labels") or []) if lab]
        item.update(
            name=name, labels=labels,
            news=_clip(str(raw.get("news") or ""), 200),
            folders=[f for f in raw.get("folders") or [] if f in folders],
            skills=[s for s in raw.get("skills") or [] if s in skills]
            or (raw.get("skills") and not skills and item.get("skills")) or [],
            repos=[r for r in raw.get("repos") or [] if r in repos]
            or ((item.get("repos") or []) if not repos else []),
            in_notes=bool(raw.get("in_notes")), grouped_at=now.isoformat(),
            model_kind="work" if raw.get("kind") == "work" else "personal")
        _apply_pin(item)
        claimed |= set(labels)
        returned.add(item["id"])
    by_repo = {r["name"]: r for r in priors.get("repos") or [] if isinstance(r, dict)}
    for item in state["interests"].values():
        if item["id"] in returned:
            continue
        own = {_skills_label(item), _label(item.get("name"))}
        item["labels"] = [lab for lab in item.get("labels") or [] if lab not in claimed and lab not in own]
        # Skills or a repo he works on are evidence the model cannot take away by forgetting it.
        if not item["labels"] and item.get("status") != "merged" \
                and not (_owned(item, by_repo, settings) or item.get("pinned")):
            item["status"] = "merged"
    for item in state["interests"].values():
        if item.get("status") != "merged" and not item.get("labels"):
            item["labels"] = [_skills_label(item) if item.get("skills") else _label(item.get("name"))]
            item["labels"] = [lab for lab in item["labels"] if lab]  # never stored with no label
    state["grouped_at"] = now.isoformat()
    state["grouped_labels"] = sorted(stats)
    _reweigh(state, stats, recent, now, settings, priors)
    return 1


def _apply_pin(item: dict[str, Any]) -> None:
    """The user's correction (``pinned``: name, news, kind) wins over what the model said."""
    pin = item.get("pinned") or {}
    if pin.get("name"):
        item["name"] = _clip(str(pin["name"]), 80)
    if "news" in pin:
        item["news"] = _clip(str(pin["news"] or ""), 200)
    if pin.get("kind") in ("work", "personal"):
        item["kind"] = pin["kind"]


def pin_interest(store_dir: Path, item_id: str, *, name: Optional[str] = None,
                 news: Optional[str] = None, kind: Optional[str] = None) -> dict[str, Any]:
    """Record the user's correction of an interest under the store lock. It is kept across every
    regrouping (the model sees it and may not rewrite it)."""
    with locked(store_dir):
        state = load_interests(store_dir)
        item = state["interests"][item_id]
        pin = dict(item.get("pinned") or {})
        for key, value in (("name", name), ("news", news), ("kind", kind)):
            if value is not None:
                pin[key] = value
        item["pinned"] = pin
        _apply_pin(item)
        save_interests(store_dir, state)
    return item


def _chunks(rows: list[dict[str, Any]], budget: int) -> Iterator[list[dict[str, Any]]]:
    batch: list[dict[str, Any]] = []
    size = 0
    for row in rows:
        cost = len(json.dumps(row["his_messages"], ensure_ascii=False)) + 120
        if batch and size + cost > budget:
            yield batch
            batch, size = [], 0
        batch.append(row)
        size += cost
    if batch:
        yield batch


def discover_interests(store_dir: Path, reader: ChatReader, home: Path,
                       llm: Callable[[str], str], now: Optional[datetime] = None,
                       settings: Optional[dict[str, Any]] = None,
                       priors: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """The long-window pass: label new chat-weeks, then group the labels into interests."""
    settings = {**DEFAULT_SETTINGS, **(settings or {})}
    now = now or datetime.now().astimezone()
    since = now - timedelta(days=int(settings["interest_window_days"]))
    corpus = read_corpus(reader, home, since, per_week=int(settings["interest_sample_per_week"]),
                         clip=int(settings["interest_sample_chars"]))
    long_days = int(settings["interest_durable_window_days"])
    if long_days > int(settings["interest_window_days"]):
        older = read_corpus(reader, home, now - timedelta(days=long_days), per_week=1,
                            clip=int(settings["interest_sample_chars"]))
        corpus = _merge_corpus(corpus, older, _iso_week_start(now, int(settings["interest_window_days"])))
    with locked(store_dir):
        state = load_interests(store_dir)
    stats = {"chats": len(corpus), "tag_calls": 0, "group_calls": 0}
    if hasattr(reader, "skill_loads"):
        _note_skill_loads(state, reader.skill_loads(
            now - timedelta(days=max(long_days, int(settings["interest_window_days"])))))
    stats["tag_calls"] = _tag(state, corpus, llm, int(settings["interest_batch_chars"]))
    stats["group_calls"] = _group(state, llm, now, settings, priors or {})
    with locked(store_dir):
        save_interests(store_dir, state)
    return stats


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def scan_repos(projects: Path, now: datetime, days: int = 365,
               run: Optional[Callable[[list[str]], str]] = None,
               authors: Optional[list[str]] = None) -> list[dict[str, Any]]:
    """His code repositories under ``projects`` with commits in the last ``days``: name, commit
    count, newest commit and, for a repo that holds a family of crates, the crate names. Worktree
    folders (their ``.git`` is a file) are skipped; the repo they belong to is already counted."""
    out = []
    since = (now - timedelta(days=days)).isoformat()
    for repo in sorted(Path(projects).glob("*")):
        if not (repo / ".git").is_dir():
            continue
        stamps = (run or _run)(
            ["git", "-C", str(repo), "log", f"--since={since}", "--format=%cI",
             *(f"--author={a}" for a in authors or [])]).split()
        if not stamps:
            continue
        crates = sorted({p.parent.name for pat in ("*/Cargo.toml", "crates/*/Cargo.toml")
                         for p in repo.glob(pat)})
        days = sorted({t[:10] for t in stamps})
        span = (datetime.fromisoformat(days[-1]) - datetime.fromisoformat(days[0])).days
        row: dict[str, Any] = {"name": repo.name, "commits_1y": len(stamps),
                               "last_commit": max(stamps), "commit_days": len(days),
                               "commit_span_days": span}
        if crates:
            row["crates"] = crates[:20]
        out.append(row)
    return out


def github_repos(now: datetime, days: int = 365,
                 run: Optional[Callable[[list[str]], str]] = None) -> list[dict[str, Any]]:
    """His own (non-fork, non-archived) GitHub repos pushed to in the last ``days``, public and
    the private ones the token sees; metadata only."""
    text = (run or _run)(["gh", "api", "--paginate", "user/repos?affiliation=owner&per_page=100"])
    rows: list[dict[str, Any]] = []
    decoder, pos = json.JSONDecoder(), 0
    while pos < len(text):
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos >= len(text):
            break
        try:
            page, pos = decoder.raw_decode(text, pos)
        except ValueError:
            break
        rows += [r for r in page if isinstance(r, dict)] if isinstance(page, list) else []
    cutoff = (now - timedelta(days=days)).isoformat()
    return [{"name": r["name"], "last_commit": r["pushed_at"], "private": bool(r.get("private")),
             "source": "github"}
            for r in rows if r.get("name") and (r.get("pushed_at") or "") >= cutoff[:19]
            and not r.get("fork") and not r.get("archived")]


def merge_repos(*lists: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for rows in lists:
        for row in rows:
            have = merged.setdefault(row["name"], {})
            have.update({k: v for k, v in row.items() if v not in (None, "", [])
                         and not (k == "last_commit" and have.get(k, "") > v)})
    return sorted(merged.values(), key=lambda r: r["name"])


_URL_RE = re.compile(r"https?://[^\s<>()\[\]\"']+")


def _urls(text: str) -> list[str]:
    return list(dict.fromkeys(u.rstrip(".,;:!?") for u in _URL_RE.findall(text or "")))


def take_due_for_check(store_dir: Path, store: dict[str, Any],
                       now: datetime) -> list[dict[str, Any]]:
    """The strongest active interests not checked for news within ``interest_check_hours``, at most
    ``interest_check_max``; marks them checked now. The caller holds the store lock."""
    settings = {**DEFAULT_SETTINGS, **store["settings"]}
    state = load_interests(store_dir)
    wait = timedelta(hours=float(settings["interest_check_hours"]))
    today = now.date().isoformat()
    due = [i for i in state["interests"].values() if i.get("status") == "active" and i.get("news")
           and str(i.get("name") or "").strip()
           and (i.get("snooze_until") or "") <= today
           and not (i.get("checked_at") and now - datetime.fromisoformat(i["checked_at"]) < wait)]
    due.sort(key=lambda i: -float(i.get("weight") or 0))
    rows = []
    for item in due[: int(settings["interest_check_max"])]:
        row = {"id": item["id"], "interest": item["name"], "news_that_matters": item.get("news"),
               "weight": item.get("weight"), "weeks_mentioned": item.get("weeks"),
               "last_mentioned": item.get("last_mentioned"),
               "last_checked": (item.get("checked_at") or "")[:10] or None,
               "last_sent": (item.get("last_sent") or "")[:10] or None,
               "already_sent_urls": item.get("seen_urls") or []}
        if item.get("kind") == "work":
            row["work"] = True
            row["news_that_matters"] = (
                f"WORK topic: only a major release or a security advisory for it ({item.get('news')}). "
                "Never routine news, minor releases, docs changes or blog posts; if there is "
                "nothing major, stay silent about it.")
        rows.append({k: v for k, v in row.items() if v not in (None, "", [])})
        item["checked_at"] = now.isoformat()
    if rows:
        save_interests(store_dir, state)
    return rows


def note_sent(item: dict[str, Any], at: datetime, answer: str) -> None:
    """Record a message about ``item``: when, and its links so the check never repeats them."""
    item["last_sent"] = at.isoformat()
    seen = [u for u in item.get("seen_urls") or []]
    for url in _urls(answer):
        if url not in seen:
            seen.append(url)
    item["seen_urls"] = seen[-int(DEFAULT_SETTINGS["interest_seen_urls"]):]

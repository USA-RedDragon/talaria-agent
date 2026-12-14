"""Files and folders the agents of a chat created, kept per chat so nothing an agent leaves behind is lost.

A path is recorded for a chat only with evidence that one of its own agents made it, and only when it did not
exist before:

* the file tools (``write_file``, ``patch``): the top-most folder or file a write created, probed before it ran;
* a trace (source ``trace``, the strongest): a Talaria device with the talaria-fstrack helper traces the files
  the command's own processes created and puts the top-most ones in the result (``result["trace"]`` and the
  ``created_paths`` items with source ``trace``). A traced path is recorded when its parent is $HOME, ~/.cache,
  ~/Projects or the chat's folder, or when the command's words name it or a path inside it; deeper ones are
  tools' caches. It keeps its ``uid`` and ``sudo`` (root-owned: the ``leftovers`` tool never deletes it, the
  agent runs ``sudo rm -rf -- <path>`` itself, with no approval card);
* known command patterns (``mkdir``, ``git worktree add``, ``-o``/``--output``, ``>`` redirects, ``mktemp``,
  ``docker volume create``), only for a command that was not traced (or whose trace lost events): a path the
  command's own words name, absent before it ran and present after it succeeded. Only ``mkdir -p`` and ``git
  worktree add`` make parent folders, so only they record a new parent, and only while it holds nothing but the
  way to the target.

Timing is never evidence: a Talaria device's report of the paths that appeared while a command ran (inotify,
devices v0.32.18 to v0.32.23) is ignored, because inotify names no process and the report held other chats',
the user's and builds' files. Records from it are dropped when read (``purge_unproven``).

Each entry keeps the path, which chat or subagent created it, the tool or command, the time, the size and
whether it still exists. Before an agent reports done it is shown what it created that still exists
(``agent/turn_stop_gates.py``) and deletes each item, keeps it with a reason or hands it to the user
(the ``leftovers`` tool). Nothing is ever deleted automatically. Deleting a recorded path needs no approval
card (``tools/approval_own_jobs.py``), for the chat's own agents only.

An agent manages its own lane: the paths it created and those of every subagent below it (a parent owns its
subagents), live or finished; ``leftovers(action="list" | "keep" | "hand_over" | "delete")`` never reaches a
sibling's, a parent's or another chat's. What a subagent decided passes to its parent's gate when the subagent
finishes, and a keep that is a day old is asked about again at the next real final answer.
"""

from __future__ import annotations

import json
import logging
import os
import posixpath
import re
import shlex
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

logger = logging.getLogger(__name__)

MAX_ENTRIES = 2000
MAX_NOTICE_ITEMS = 40
STALE_KEEP_S = 24 * 3600
_DECISIONS = ("keep", "hand_over")
VOLUME_PREFIX = "docker-volume:"
_LOCK = threading.RLock()
_SAFE_KEY = re.compile(r"[^A-Za-z0-9_.-]")
# Kernel filesystems: nothing on them is a file anyone made or can remove. The mount points below exist on every
# Linux; the rest is told from the machine's mount table by file system type, never by path text alone.
_KERNEL_MOUNTS = ("/proc", "/sys", "/dev")
_PSEUDO_TYPES = frozenset({
    "proc", "sysfs", "devtmpfs", "devpts", "cgroup", "cgroup2", "securityfs", "debugfs", "tracefs", "mqueue",
    "pstore", "bpf", "configfs", "fusectl", "binfmt_misc", "autofs", "hugetlbfs", "selinuxfs", "efivarfs",
    "rpc_pipefs", "nsfs", "overlay-proc", "fuse.portal", "fuse.gvfsd-fuse"})
_RAM_TYPES = frozenset({"tmpfs", "ramfs"})
_PROTECTED = frozenset({"/", "/home", "/root", "/tmp", "/var", "/usr", "/etc", "/opt", "/srv", "/mnt", "/media"})

Run = Callable[[str], tuple[int, str]]


# --- identity ---------------------------------------------------------------------------------------------

def chat_key(agent: Any) -> str:
    """The chat the agent works for: the compression-lineage root of the root chat, shared by its subagents."""
    if agent is None:
        return ""
    try:
        from agent.prompt_cache_scope import conversation_id
        key = conversation_id(agent)
        if isinstance(key, str) and key:
            return key
    except Exception:
        logger.debug("created paths: no conversation id", exc_info=True)
    for attr in ("_approval_review_root_session", "session_id"):
        value = getattr(agent, attr, None)
        if isinstance(value, str) and value:
            return value
    return ""


def creator_id(agent: Any) -> str:
    """The subagent id of a subagent, the chat key of a chat's own agent."""
    sid = getattr(agent, "_subagent_id", None)
    if isinstance(sid, str) and sid:
        return sid
    return chat_key(agent)


def task_name(agent: Any) -> str:
    """A subagent's task, the first line of its goal, for people to read instead of its id."""
    goal = getattr(agent, "_delegate_goal", None)
    if not isinstance(goal, str):
        return ""
    line = " ".join(goal.strip().split("\n", 1)[0].split())
    return line[:120]


def _parent_id(agent: Any) -> str:
    parent = getattr(agent, "_parent_subagent_id", None)
    return parent if isinstance(parent, str) and parent else ""


def current_agent() -> Any:
    try:
        from agent.subagent_lifecycle import get_active_subagent_parent
        return get_active_subagent_parent()
    except Exception:
        return None


# --- the store --------------------------------------------------------------------------------------------

def store_dir() -> Path:
    from hermes_constants import get_hermes_home
    return Path(get_hermes_home()) / "created_paths"


def _file(key: str) -> Path:
    return store_dir() / (_SAFE_KEY.sub("_", key)[:200] + ".json")


def load(key: str) -> dict:
    """The chat's record: ``{"chat", "entries": [...], "tree": {subagent id: parent id}, "names": {subagent id:
    task name}}``."""
    empty = {"chat": key, "entries": [], "tree": {}, "names": {}}
    if not key:
        return empty
    try:
        data = json.loads(_file(key).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return empty
    except Exception:
        logger.warning("created paths: unreadable record for %s", key, exc_info=True)
        return empty
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        return empty
    data.setdefault("tree", {})
    data.setdefault("names", {})
    data["chat"] = key
    data["entries"], _ = _proven_entries(data["entries"])
    for e in data["entries"]:
        if isinstance(e, dict) and isinstance(e.get("decision"), dict) and \
                e["decision"].get("reason") == "the agent finished without deciding":
            del e["decision"]
    return data


def _mount_table() -> str:
    try:
        return Path("/proc/self/mounts").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _mounts(table: str) -> list[tuple[str, str]]:
    out = []
    for line in table.splitlines():
        parts = line.split()
        if len(parts) >= 3:
            out.append((parts[1].replace("\\040", " "), parts[2]))
    return out


def is_pseudo_path(path: str, table: Optional[str] = None) -> bool:
    """The path is, or is inside, a kernel filesystem mount (procfs, sysfs, devtmpfs, cgroups, ...; a tmpfs only
    under /run, /dev, /sys, /proc): never a leftover and never deletable. Told from the mount table's file system
    types (this machine's by default); the kernel's own mount points count even when the table is unknown."""
    if not isinstance(path, str) or not posixpath.isabs(path):
        return False
    path = posixpath.normpath(path)
    if any(_within(path, m) for m in _KERNEL_MOUNTS):
        return True
    for point, fstype in _mounts(_mount_table() if table is None else table):
        if not _within(path, point):
            continue
        if fstype in _PSEUDO_TYPES or fstype in _RAM_TYPES and any(_within(point, k) for k in (*_KERNEL_MOUNTS, "/run")):
            return True
    return False


def _sudo_ok(path: Any, roots: Iterable[str]) -> bool:
    """``sudo rm -rf`` is offered only for a path strictly inside the user's home or the chat's folder, never
    for a mount point, a system path or anything outside those."""
    if not isinstance(path, str) or not posixpath.isabs(path) or is_pseudo_path(path):
        return False
    path = posixpath.normpath(path)
    return any(isinstance(r, str) and posixpath.isabs(r) and path != posixpath.normpath(r)
               and _within(path, posixpath.normpath(r)) and posixpath.normpath(r) not in _PROTECTED for r in roots)


def _ancestors(path: str) -> list[str]:
    out = []
    while True:
        parent = posixpath.dirname(path)
        if parent == path:
            return out
        out.append(parent)
        path = parent


def _legacy_source(e: dict) -> str:
    """The evidence behind an entry written before entries named their source, or "" when it has none. A file
    tool's entry is proven by the tool. A terminal entry is proven only when its command's own words name the
    path (or, for ``mkdir -p`` and ``git worktree add``, a path inside it); every other one came from a
    device's report of what appeared while the command ran, which is no evidence."""
    path, tool, command = e.get("path"), e.get("tool"), e.get("command")
    if tool in _FILE_TOOLS:
        return "file_tool"
    if tool != "terminal" or not isinstance(path, str) or not isinstance(command, str) or not command:
        return ""
    if e.get("exact", True) is False:
        return ""
    if path.startswith(VOLUME_PREFIX):
        return "command" if path[len(VOLUME_PREFIX):] in command_candidates(command, None)["volumes"] else ""
    if not _valid_path(path):
        return ""
    if command_candidates(command, None)["mktemp"]:
        return "command"
    ancestors = _ancestors(path)
    for cwd in [None, *ancestors]:
        cands = command_candidates(command, cwd)
        parents = set(cands["parents"])
        for kind, q in cands["paths"]:
            fulls = [q] if kind == "abs" else [posixpath.join(h, q) for h in ancestors]
            for full in fulls:
                if full == path or ((kind, q) in parents and _within(full, path)):
                    return "command"
    return ""


def _proven_entries(entries: list) -> tuple[list[dict], int]:
    """The entries with evidence (each with its ``source``), and how many were dropped."""
    out, dropped = [], 0
    table = _mount_table()
    for e in entries:
        if not isinstance(e, dict):
            dropped += 1
            continue
        if is_pseudo_path(e.get("path"), table):  # a kernel mount a sandbox's own root made: never a leftover
            dropped += 1
            continue
        if e.get("source") not in SOURCES:
            source = _legacy_source(e)
            if not source:
                dropped += 1
                continue
            e["source"] = source
        out.append(e)
    return out, dropped


def purge_unproven() -> dict:
    """Drop, from every chat's record, the entries without evidence that the chat's agents made them (the
    device watcher's reports), and stamp the source on the rest. Records only: no file is touched."""
    counts = {"chats": 0, "changed": 0, "kept": 0, "dropped": 0}
    with _LOCK:
        for f in sorted(store_dir().glob("*.json")) if store_dir().is_dir() else ():
            try:
                raw = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                logger.warning("created paths: unreadable record %s", f.name)
                continue
            if not isinstance(raw, dict) or not isinstance(raw.get("entries"), list):
                continue
            counts["chats"] += 1
            before = json.dumps(raw["entries"], sort_keys=True)
            raw["entries"], dropped = _proven_entries(raw["entries"])
            counts["kept"] += len(raw["entries"])
            counts["dropped"] += dropped
            if json.dumps(raw["entries"], sort_keys=True) != before:
                counts["changed"] += 1
                _save(f.stem, raw)
    return counts


def _save(key: str, data: dict) -> None:
    path = _file(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _valid_path(path: Any) -> bool:
    return (isinstance(path, str) and posixpath.isabs(path) and not any(c in path for c in "\n\t\x00")
            and posixpath.normpath(path) not in _PROTECTED)


_FILE_TOOLS = ("write_file", "patch")
SOURCES = ("file_tool", "command", "trace")


def record(agent: Any, items: Iterable[dict], tool: str, command: str = "", source: str = "") -> list[dict]:
    """Add the paths in ``items`` (``{"path", "dir", "size", "exact"}``, and ``uid`` and ``sudo`` for a trace) as
    created by ``agent``. A path the chat already holds keeps its first creator; one recorded as gone is recorded
    again. Returns the new entries. Only the file tools and ``record_command`` call it, each with its own
    evidence; ``source`` is ``trace`` for a traced path."""
    key = chat_key(agent)
    if not key:
        return []
    by = creator_id(agent)
    now = time.time()
    added: list[dict] = []
    with _LOCK:
        data = load(key)
        index = {e.get("path"): e for e in data["entries"] if isinstance(e, dict)}
        for item in items:
            path = item.get("path") if isinstance(item, dict) else None
            if not _valid_path(path):
                continue
            path = posixpath.normpath(path)
            if is_pseudo_path(path):
                continue
            if any(_within(path, p) for p, e in index.items() if p != path and e.get("exists", True)):
                continue
            gone = isinstance(item, dict) and item.get("gone") is True
            if gone and path in index:  # made and removed again: a record of the path, live or gone, stands
                continue
            size = item.get("size")
            entry = {
                "path": path, "by": by, "tool": tool, "command": (command or "")[:300], "time": now,
                "size": size if isinstance(size, int) and not isinstance(size, bool) and size >= 0 else 0,
                "dir": item.get("dir") is True, "exists": True, "checked": now,
                "exact": item.get("exact", True) is not False,
                "source": source or ("file_tool" if tool in _FILE_TOOLS else "command"),
            }
            if entry["source"] == "trace":
                entry["uid"], entry["sudo"] = _trace_uid(item.get("uid")), item.get("sudo") is True
            if gone:
                entry.update(exists=False, size=0, dir=False, vanished=True, sudo=False)
                index[path] = entry
                added.append(entry)
                continue
            old = index.get(path)
            if old is not None and old.get("exists", True):
                if entry["exact"] and not old.get("exact", True):
                    old["exact"] = True
                old["size"] = max(int(old.get("size") or 0), entry["size"])
                if entry["source"] == "trace":
                    old.update(source="trace", uid=entry["uid"], sudo=entry["sudo"] or old.get("sudo") is True)
                continue
            for p in [p for p in index if _within(p, path) and p != path]:
                del index[p]
            index[path] = entry
            added.append(entry)
        if not added:
            return []
        if by != key:
            data["tree"][by] = _parent_id(agent) or key
            name = task_name(agent)
            if name:
                data.setdefault("names", {})[by] = name
        entries = list(index.values())
        if len(entries) > MAX_ENTRIES:
            entries.sort(key=lambda e: (not e.get("exists", True), -float(e.get("time") or 0)))
            entries = entries[:MAX_ENTRIES]
        data["entries"] = entries
        _save(key, data)
    return added


def _trace_uid(uid: Any) -> int:
    return uid if isinstance(uid, int) and not isinstance(uid, bool) and uid >= 0 else -1


def _within(path: str, parent: str) -> bool:
    return path == parent or path.startswith(parent.rstrip("/") + "/")


def lineage(data: dict, by: str) -> list[str]:
    """``by`` and its ancestors up to the chat."""
    chain, seen = [], set()
    tree = data.get("tree") or {}
    while by and by not in seen:
        chain.append(by)
        seen.add(by)
        by = tree.get(by, "")
    return chain


def own_paths(agent: Any) -> dict[str, bool]:
    """Path -> is a folder, for every path an agent of this chat created exactly (not a device report shared
    with another command): the chat's own paths for the approval review. A path that is gone stays on the list:
    the chat made it, and a later delete of the same name, made again by it or since, is still its own."""
    data = load(chat_key(agent))
    return {e["path"]: bool(e.get("dir")) for e in data["entries"]
            if isinstance(e, dict) and _valid_path(e.get("path")) and e.get("exact", True)
            and e.get("source") in SOURCES}


def remember_home(key: str, home: str) -> None:
    """Keep the backend's home folder with the chat's record: the approval review expands ``~`` with it. Every
    probe refreshes it, so a chat moved to another device follows."""
    if not key or not isinstance(home, str) or not posixpath.isabs(home):
        return
    with _LOCK:
        data = load(key)
        if data.get("home") != home:
            data["home"] = home
            _save(key, data)


def device_home(agent: Any) -> str:
    """The home folder of the backend the chat's agents run commands on, as the chat's last command probe or
    leftovers call recorded it; \"\" when none did. The review never runs a command to find it."""
    key = chat_key(agent)
    home = load(key).get("home") if key else None
    return home if isinstance(home, str) and posixpath.isabs(home) else ""


def own_traced(agent: Any) -> set[str]:
    """The chat's own paths that a device's trace proved its agents created (and may be root-owned)."""
    data = load(chat_key(agent))
    return {e["path"] for e in data["entries"] if isinstance(e, dict) and e.get("source") == "trace"
            and _valid_path(e.get("path")) and e.get("exists", True)}


def _running_subagents() -> set[str]:
    try:
        from tools.delegate_tool_registry import _active_subagents, _active_subagents_lock
        with _active_subagents_lock:
            return {str(r.get("subagent_id")) for r in _active_subagents.values() if r.get("subagent_id")}
    except Exception:
        return set()


def _live_below(agent: Any, data: dict, finished: set) -> set[str]:
    """Subagents of the chat that really run: those in the live registry, plus the ones a restart handed off (not
    finished, to be resumed) while the chat still has a live background delegation to resume them. A tree entry
    that is neither running nor handed off is a child that ended with no final result (stopped, crashed, or ended
    by a restart): it is not running, whatever its siblings do, so one live delegation never makes every
    unfinished child of the tree count as live."""
    live = set(_running_subagents())
    carried = (set(data.get("handed_off") or []) & set(data.get("tree") or {})) - finished - live
    if carried:
        try:
            from tools.async_delegation import has_live_for_session
            from tools.delegate_tool_dispatch import _resolve_async_session_key
            session_key, _ = _resolve_async_session_key(agent, "")
            if has_live_for_session(session_key=session_key,
                                    parent_session_id=str(getattr(agent, "session_id", "") or "")):
                live |= carried
        except Exception:
            live |= carried
    return live


def pending_work(agent: Any) -> list[str]:
    """What ``agent`` still waits on: its own or its live subagents' running background processes, completions
    of theirs not yet delivered, and live subagents below it. Empty when its turn end is its real finish."""
    out: list[str] = []
    try:
        from tools.approval_own_jobs import _descendant_owners, owner_ids
        owners = owner_ids(agent)
        kids_owners, kids = _descendant_owners(agent)
        owners |= kids_owners
        out += [f"subagent {k}" for k in sorted(kids)]
    except Exception:
        logger.debug("created paths: no subagent registry", exc_info=True)
        return out
    try:
        # A top-level chat's background delegations live in the async registry (queued, running, finalizing, or
        # carried over a restart before the next gateway has registered the child again).
        if not getattr(agent, "_subagent_id", None):
            from tools.async_delegation import has_live_for_session
            from tools.delegate_tool_dispatch import _resolve_async_session_key
            session_key, _ = _resolve_async_session_key(agent, "")
            if has_live_for_session(session_key=session_key,
                                    parent_session_id=str(getattr(agent, "session_id", "") or "")):
                out.append("a background delegation")
    except Exception:
        logger.debug("created paths: no async delegation registry", exc_info=True)
    try:
        from tools.delegate_tool_wait import waits_of
        out += [f"waiting for {w.get('command')}" if w.get("kind") == "agent" else f"watched process {w.get('session_id')}"
                for w in waits_of(agent)]
    except Exception:
        pass
    try:
        from tools.delegate_tool_subunits import units_of
        out += ["a subagent result not yet delivered" for u in units_of(agent)
                if not u.done.is_set() or (not u.delivered and not u.handed_off)]
    except Exception:
        pass
    try:
        from tools.process_registry import process_registry as reg
        with reg._lock:
            running = list(reg._running.values())
        out += [f"process {s.id}" for s in running
                if str(getattr(s, "owner_task_id", "") or "") in owners and not getattr(s, "exited", False)]
        queued = list(getattr(reg.completion_queue, "queue", ()) or ())
        out += [f"undelivered event of {e.get('session_id')}" for e in queued
                if isinstance(e, dict) and str(e.get("owner_task_id") or "") in owners]
    except Exception:
        logger.debug("created paths: no process registry", exc_info=True)
    return out


_TEMPORARY = re.compile(r"\b(until|till|after|once|for now|temporar\w*|in the meantime|meanwhile|will be "
                        r"(?:removed|deleted|cleaned)|remove (?:it )?later|delete (?:it )?later|clean(?:ed)? up later|"
                        r"still (?:running|in use|needed)|in progress)\b", re.IGNORECASE)


def temporary_reason(reason: Any) -> bool:
    """A keep that only defers the cleanup ("until the rollout finishes"): not a decision at a real finish."""
    return isinstance(reason, str) and bool(_TEMPORARY.search(reason))


_WORK_PRODUCT = re.compile(r"\b(work product|deliverable|the (?:requested|asked[- ]for) (?:output|result|file)s?)\b",
                           re.IGNORECASE)


def _work_product(reason: Any) -> bool:
    """A keep whose reason names the item as the work product: for good, whatever else the reason says."""
    return isinstance(reason, str) and bool(_WORK_PRODUCT.search(reason))


def settled(e: dict) -> bool:
    """The agent decided on the entry: deleted it, kept it for good with a reason, or handed it to the user."""
    d = e.get("decision")
    if not isinstance(d, dict):
        return False
    if d.get("handed_over"):
        return True  # a hand-over is final, whatever its reason says
    return not (d.get("action") == "keep" and temporary_reason(d.get("reason"))
                and not _work_product(d.get("reason")))


def _covered(e: dict, data: dict) -> bool:
    """Inside another existing entry of the chat: that one stands for it."""
    p = e.get("path")
    return isinstance(p, str) and any(o is not e and o.get("exists", True) and isinstance(o.get("path"), str)
                                      and o["path"] != p and _within(p, o["path"]) for o in data["entries"])


def mark_finished(agent: Any) -> None:
    """A subagent gave its final result: what it created now waits on its parent's gate."""
    by = creator_id(agent)
    key = chat_key(agent)
    if not key or by == key:
        return
    with _LOCK:
        data = load(key)
        changed = by in (data.get("handed_off") or [])
        if changed:
            data["handed_off"] = [h for h in data["handed_off"] if h != by]
        if by in data["tree"] and by not in data.setdefault("finished", []):
            data["finished"].append(by)
            changed = True
        if changed:
            _save(key, data)


def mark_handed_off(agent: Any) -> None:
    """A subagent was stopped at a step boundary for a restart: it is not finished, and the next gateway resumes it.
    Until then it is the only kind of unfinished child that counts as live without being in the registry."""
    by = creator_id(agent)
    key = chat_key(agent)
    if not key or by == key:
        return
    with _LOCK:
        data = load(key)
        if by in data["tree"] and by not in data.setdefault("handed_off", []):
            data["handed_off"].append(by)
            _save(key, data)


def mark_running(agent: Any) -> None:
    """A subagent runs (again): a finish or hand-off recorded for it earlier is withdrawn, so a child resumed after
    a restart or a resume of its context is not taken for a finished one while it works."""
    by = creator_id(agent)
    key = chat_key(agent)
    if not key or by == key:
        return
    with _LOCK:
        data = load(key)
        if by in (data.get("finished") or []) or by in (data.get("handed_off") or []):
            data["finished"] = [f for f in (data.get("finished") or []) if f != by]
            data["handed_off"] = [f for f in (data.get("handed_off") or []) if f != by]
            _save(key, data)


def in_lane(data: dict, e: dict, me: str) -> bool:
    """The entry was created by ``me`` or by a subagent below it (live or finished)."""
    return me in _chain(data, e, me)


def _chain(data: dict, e: dict, me: str) -> list[str]:
    """The creator of ``e`` and its ancestors. A parent subagent that made nothing itself is not in the tree, so
    the walk can end short of the chat: whatever hangs below it still belongs to the chat, whose own agent is
    the root of every lane."""
    chain = lineage(data, str(e.get("by") or ""))
    if chain and me == str(data.get("chat") or "") and me not in chain:
        chain.append(me)
    return chain


def lane_entries(agent: Any, data: Optional[dict] = None) -> list[dict]:
    data = data if data is not None else load(chat_key(agent))
    me = creator_id(agent)
    return [e for e in data["entries"] if isinstance(e, dict) and in_lane(data, e, me)]


def _revisit(e: dict, data: dict, me: str, finished: set, session: str = "") -> bool:
    """A decision that is asked about again at ``me``'s gate: one a finished subagent below ``me`` made (it passes
    to its parent when it finishes), or a keep that is a day old. The user's own keep and a hand-over to the user
    are left alone."""
    d = e.get("decision")
    if not isinstance(d, dict) or e.get("user") == "keep" or d.get("handed_over"):
        return False
    by = str(d.get("by") or "")
    if by and by != me and by in finished and me in lineage(data, by):
        return True
    if d.get("action") != "keep":
        return False
    if session and d.get("by") == me and d.get("session") == session:
        return False  # made in this session by this agent: a decision, however long the session runs
    try:
        return time.time() - float(d.get("time") or 0) >= STALE_KEEP_S
    except (TypeError, ValueError):
        return False


def pending(agent: Any, data: Optional[dict] = None) -> list[dict]:
    """Existing entries that ``agent`` or a finished subagent below it created and that need its decision:
    undecided ones, ones a finished subagent below it only kept, and keeps a day old. A subagent counts as
    finished only once its final result was given; until then its paths are its own gate's."""
    key = chat_key(agent)
    data = data if data is not None else load(key)
    me = creator_id(agent)
    session = str(getattr(agent, "session_id", "") or "")
    finished = set(data.get("finished") or [])
    running = (_running_subagents() | (set(data.get("tree") or {}) - finished)) - {me}
    out = []
    for e in data["entries"]:
        if not isinstance(e, dict) or not e.get("exists", True) or _covered(e, data):
            continue
        if settled(e) and not _revisit(e, data, me, finished, session):
            continue
        chain = lineage(data, str(e.get("by") or ""))
        if me in chain and not running.intersection(chain[:chain.index(me)]):
            out.append(e)
    return out


def refresh(agent: Any, run: Optional[Run], entries: list[dict]) -> list[dict]:
    """Re-check ``entries`` on the backend: gone ones are marked so, sizes updated. Returns those that exist."""
    if not entries or run is None:
        return entries
    found = stat_paths(run, [e["path"] for e in entries])
    if found is None:
        return entries
    key = chat_key(agent)
    now = time.time()
    with _LOCK:
        data = load(key)
        for e in data["entries"]:
            if e.get("path") in {x["path"] for x in entries}:
                hit = found.get(e["path"])
                e["exists"], e["checked"] = hit is not None, now
                if hit is not None:
                    e["size"], e["dir"] = hit["size"], hit["dir"]
        _save(key, data)
        fresh = {e["path"]: e for e in data["entries"]}
    return [fresh[e["path"]] for e in entries if e["path"] in found and e["path"] in fresh]


def settle_gone(agent: Any, run: Optional[Run] = None) -> list[str]:
    """Record as gone every existing entry of the agent's lane whose path the backend says is absent. Only an
    answered probe settles anything: no backend, a failed or unfinished probe (device offline) changes nothing."""
    run = run if run is not None else agent_run(agent)
    if run is None:
        return []
    key, me = chat_key(agent), creator_id(agent)
    entries = [e for e in lane_entries(agent) if e.get("exists", True) and _valid_path(e.get("path"))
               and not str(e["path"]).startswith(VOLUME_PREFIX)]
    if not entries:
        return []
    found = stat_paths(run, [e["path"] for e in entries])
    if found is None:
        return []
    missing = {e["path"] for e in entries if e["path"] not in found}
    if not missing:
        return []
    now, settled_paths = time.time(), []
    with _LOCK:
        data = load(key)
        for e in data["entries"]:
            if isinstance(e, dict) and e.get("path") in missing and e.get("exists", True) and in_lane(data, e, me):
                e["exists"], e["checked"] = False, now
                e.setdefault("deleted_by", me)
                settled_paths.append(e["path"])
        if settled_paths:
            _save(key, data)
    return settled_paths


def decide(agent: Any, paths: list[str], action: str, reason: str) -> dict:
    """Mark the chat's entries for ``paths`` kept or handed to the user, with ``reason``."""
    if action not in _DECISIONS:
        return {"ok": False, "error": f"unknown decision {action!r}"}
    if action == "keep" and temporary_reason(reason) and not _work_product(reason):
        return {"ok": False, "error": "a keep must be for good: if you still need the path, keep working and delete it "
                                      "when you are done; otherwise hand it to the user with a reason"}
    key = chat_key(agent)
    me = creator_id(agent)
    home = ""
    if _wants_home(paths):
        run = agent_run(agent)
        home = _home(run) if run is not None else ""
    wanted = {posixpath.normpath(expand_home(p, home)) for p in paths if isinstance(p, str) and p}
    done, unknown = [], []
    with _LOCK:
        data = load(key)
        for e in data["entries"]:
            if e.get("path") in wanted and e.get("exists", True) and in_lane(data, e, me):
                # The same decision again renews it: its time and session are what say it is current.
                e["decision"] = {"action": "keep", "reason": (reason or "").strip()[:300], "by": me,
                                 "time": time.time(), "session": str(getattr(agent, "session_id", "") or "")}
                if action == "hand_over":
                    e["decision"]["handed_over"] = True
                done.append(e["path"])
        unknown = sorted(wanted - set(done))
        if done:
            _remember_lane(agent, data)
            _save(key, data)
    return {"ok": bool(done), "decided": done, "unknown": unknown}


def _remember_lane(agent: Any, data: dict) -> None:
    """A subagent that decides on its children's items is part of the tree even if it made nothing itself, so
    its own finish passes its decisions to its parent."""
    by, key = creator_id(agent), chat_key(agent)
    if by != key and by not in data["tree"]:
        data["tree"][by] = _parent_id(agent) or key
        name = task_name(agent)
        if name:
            data.setdefault("names", {})[by] = name


def expand_home(path: str, home: str) -> str:
    """``~``, ``~/x``, ``$HOME`` and ``${HOME}/x`` as the backend's home folder; the records hold absolute paths."""
    for head in ("~", "$HOME", "${HOME}"):
        if home and (path == head or path.startswith(head + "/")):
            return posixpath.normpath(home + path[len(head):])
    return path


def _wants_home(paths: Iterable[Any]) -> bool:
    return any(isinstance(p, str) and p.startswith(("~", "$HOME", "${HOME}")) for p in paths)


def _home_probe(run: Run) -> tuple[str, str]:
    """``(home, "")`` or ``("", why)``: the backend's home folder, or what the backend said when it could not tell
    (a full disk, a dead connection), so a failed probe is never taken for a path."""
    try:
        code, out = run('printf %s "$HOME"')
    except Exception as exc:
        return "", f"{type(exc).__name__}: {exc}"[:200]
    if code == 0 and out.strip().startswith("/"):
        return out.strip(), ""
    detail = " ".join((out or "").split())[:160]
    return "", f"exit code {code}" + (f": {detail}" if detail else ", no home folder reported")


def _home(run: Run) -> str:
    return _home_probe(run)[0]


_DELETE_SCRIPT = ('p=$1; if [ -f "$p/.git" ]; then git -C "$p" worktree remove --force "$p" >/dev/null 2>&1; fi; '
                  'if [ -L "$p" ] || [ -e "$p" ]; then rm -rf -- "$p"; fi; '
                  'if [ -L "$p" ] || [ -e "$p" ]; then echo STILL; else echo GONE; fi')


NOT_PROVEN = "not proven created by this chat: no record that one of its agents made it, so it is not deleted"


def _keep_refused(e: dict, why: str, me: str, data: dict, now: float) -> None:
    """A path the delete refused stays on the Leftovers page with the reason, unless someone already decided it
    (the user's keep) or a subagent that made it still runs (that wait ends by itself)."""
    if e.get("user") == "keep" or why.startswith("a subagent that made it still runs"):
        return
    if isinstance(e.get("decision"), dict) and e["decision"].get("handed_over"):
        return
    e["decision"] = {"action": "keep", "reason": f"the delete was refused: {why}"[:300], "by": me, "time": now,
                     "handed_over": True}


def delete(agent: Any, paths: list[str]) -> dict:
    """Delete ``paths`` of the agent's own lane (its chat's own and its subagents', recorded as made by an agent
    of the chat) and record them as gone, in one step and without an approval card. Never a path of another
    lane or chat, one the user kept, one a live subagent still works in, one that was only reported along with
    other paths, a path that holds another lane's item, nor $HOME and the folders above it. A root-owned traced
    path (``sudo``, or uid 0 on a backend that is not root) is refused without a decision: the tool never runs
    sudo; the agent runs ``sudo rm -rf -- <path>`` itself or hands it over."""
    key, me = chat_key(agent), creator_id(agent)
    run = agent_run(agent)
    if run is None:
        return {"ok": False, "error": "no backend to delete on", "deleted": [], "refused": {}, "unknown": []}
    home, home_error = _home_probe(run)
    if home:
        remember_home(key, home)
    wanted = list(dict.fromkeys(posixpath.normpath(expand_home(p, home)) if p.startswith(("/", "~", "$HOME", "${HOME}"))
                                else p for p in paths if isinstance(p, str) and p))
    uid: list = []

    def backend_uid() -> Optional[int]:
        if not uid:
            try:
                code, out = run("id -u")
                uid.append(int(out.strip()) if code == 0 else None)
            except Exception:
                uid.append(None)
        return uid[0]

    settle_gone(agent, run)
    deleted: list[str] = []
    already_gone: list[str] = []
    refused: dict[str, str] = {}
    unknown: list[str] = []
    changed = False
    with _LOCK:
        data = load(key)
        finished = set(data.get("finished") or [])
        live = _live_below(agent, data, finished) - {me}
        index = {e.get("path"): e for e in data["entries"] if isinstance(e, dict) and e.get("exists", True)}
        gone = {e.get("path"): e for e in data["entries"] if isinstance(e, dict) and e.get("exists", True) is False
                and in_lane(data, e, me)}
        owned: Optional[dict] = None
        for p in wanted:
            if p not in index and p in gone and _absent(run, p):
                # Deleted by an earlier call of this lane and still gone: say so, do not call it unproven.
                already_gone.append(p)
                continue
            e = index.get(p)
            inside = False
            if e is None and _valid_path(p):
                # Ownership flows down: a path inside a folder of the lane is the lane's, the same rule
                # ``record`` uses when it skips a new path inside an existing entry as covered.
                above = [o for q, o in index.items() if isinstance(q, str) and q != p and _within(p, q)
                         and in_lane(data, o, me)]
                if above:
                    e, inside = max(above, key=lambda o: len(o["path"])), True
                elif owned is None:
                    owned = _owned_roots(agent, home)
                if e is None and owned:
                    from tools.approval_standing import owned_root_of
                    hit = owned_root_of(p, owned)
                    if hit:  # a folder the user's own words gave this lane
                        e, inside = {"path": hit[0], "by": me, "exists": True, "owned_by_user": hit[1]}, True
            if e is None or not (inside and e.get("owned_by_user")) and not in_lane(data, e, me):
                unknown.append(p)
                refused[p] = NOT_PROVEN
                continue
            chain = _chain(data, e, me)
            why = ""
            if e.get("user") == "keep":
                why = "the user kept it on the Leftovers page"
            elif live.intersection(chain[:chain.index(me)]):
                why = "a subagent that made it still runs"
            elif e.get("exact", True) is False:
                why = "it was reported together with other paths, so it may hold more than the agents made"
            elif p.startswith(VOLUME_PREFIX):
                why = ""
            elif not _valid_path(p):
                why = "it is, or holds, the home folder"
            elif not home:
                # The device could not say where home is (a full disk, say): report that, decide nothing.
                refused[p] = f"the device could not report its home folder ({home_error}), so nothing was deleted"
                continue
            elif p == home or _within(home, p):
                why = "it is, or holds, the home folder"
            else:
                held = [o for o in index.values() if o is not e and _within(str(o.get("path")), p)
                        and not in_lane(data, o, me)]
                if held:
                    why = f"it holds {held[0]['path']}, which is not in your lane"
                elif e.get("sudo") is True or (e.get("uid") == 0 and backend_uid() != 0):
                    # Never sudo here, and no keep: it stays undecided until the agent deletes or hands it over.
                    refused[p] = (f"root-owned, needs sudo: run `sudo rm -rf -- {_q(p)}` yourself (your own path, "
                                  "no approval card), or hand it over" if _sudo_ok(p, [home])
                                  else "root-owned and outside your home: hand it over, never sudo it")
                    continue
            if why:
                refused[p] = why
                None if inside else _keep_refused(e, why, me, data, now=time.time())
                changed = True
                continue
            try:
                if p.startswith(VOLUME_PREFIX):
                    code, out = run(f"docker volume rm -- {_q(p[len(VOLUME_PREFIX):])} >/dev/null 2>&1 "
                                    f"|| ! docker volume inspect -- {_q(p[len(VOLUME_PREFIX):])} >/dev/null 2>&1; "
                                    "echo GONE")
                else:
                    code, out = run(f"set -- {_q(p)}; " + _DELETE_SCRIPT)
            except Exception as exc:
                refused[p] = f"the delete failed: {exc}"
                None if inside else _keep_refused(e, refused[p], me, data, now=time.time())
                changed = True
                continue
            if code != 0 or "GONE" not in out:
                refused[p] = "it is still there after the delete"
                None if inside else _keep_refused(e, refused[p], me, data, now=time.time())
                changed = True
                continue
            if not inside:  # the folder above stays recorded; it may hold more of the lane's work
                e["exists"], e["checked"], e["deleted_by"] = False, time.time(), me
            _forget_inner(data, p)
            changed = True
            deleted.append(p)
        if deleted or changed:
            _save(key, data)
    out = {"ok": bool(deleted or already_gone) and not refused and not unknown, "deleted": deleted,
           "refused": refused, "unknown": unknown}
    if already_gone:
        out["already_gone"] = already_gone
    return out


def _owned_roots(agent: Any, home: str) -> dict:
    """Folder -> ledger id, for each folder the user's own decision-ledger words gave this lane."""
    try:
        from tools import approval_standing
        stmts = approval_standing.chat_statements(approval_standing.chat_messages_of(agent))
        return approval_standing.owned_roots(stmts, home) if stmts else {}
    except Exception:
        logger.debug("created paths: owned roots unreadable", exc_info=True)
        return {}


def _absent(run: Run, path: str) -> bool:
    try:
        code, out = run(f"set -- {_q(path)}; " + 'if [ -L "$1" ] || [ -e "$1" ]; then echo THERE; else echo GONE; fi')
    except Exception:
        return False
    return code == 0 and "GONE" in out


def chats() -> list[str]:
    """The chat keys that have a record."""
    try:
        return sorted(p.stem for p in store_dir().glob("*.json"))
    except OSError:
        return []


def user_mark(key: str, paths: list[str], *, kept: bool = False, deleted: bool = False) -> list[str]:
    """The user's own choice on the chat's entries for ``paths``: kept, or deleted (the entry is gone)."""
    wanted = {posixpath.normpath(p) for p in paths if isinstance(p, str) and p}
    done: list[str] = []
    with _LOCK:
        data = load(key)
        for e in data["entries"]:
            if e.get("path") in wanted and e.get("exists", True):
                if kept:
                    e["user"] = "keep"
                if deleted:
                    e["exists"], e["checked"], e["user"] = False, time.time(), "deleted"
                done.append(e["path"])
        if done:
            _save(key, data)
    return done


# --- probes on the backend ----------------------------------------------------------------------------------

def _q(s: str) -> str:
    return shlex.quote(s)


def missing_tops(run: Run, paths: list[str]) -> Optional[dict[str, str]]:
    """Path -> its top-most ancestor (or itself) that does not exist yet, for each of ``paths`` that does not
    exist. ``None`` when the probe failed."""
    paths = [p for p in dict.fromkeys(paths) if _valid_path(p)]
    if not paths:
        return {}
    script = ("for p in " + " ".join(_q(p) for p in paths) + "; do "
              "if [ ! -e \"$p\" ] && [ ! -L \"$p\" ]; then q=$p; "
              "while d=$(dirname -- \"$q\"); [ \"$d\" != \"$q\" ] && [ ! -e \"$d\" ]; do q=$d; done; "
              "printf 'N\\t%s\\t%s\\n' \"$p\" \"$q\"; fi; done; echo DONE")
    try:
        code, out = run(script)
    except Exception:
        logger.debug("created paths: probe failed", exc_info=True)
        return None
    if code != 0 or "DONE" not in out:
        return None
    found: dict[str, str] = {}
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) == 3 and parts[0] == "N" and parts[1] in paths:
            found[parts[1]] = parts[2]
    return found


def stat_paths(run: Run, paths: list[str]) -> Optional[dict[str, dict]]:
    """Path -> ``{"dir", "size"}`` for each of ``paths`` that exists; ``None`` when the probe failed."""
    paths = [p for p in dict.fromkeys(paths) if _valid_path(p)]
    if not paths:
        return {}
    script = ("for p in " + " ".join(_q(p) for p in paths) + "; do "
              "if [ -d \"$p\" ] && [ ! -L \"$p\" ]; then "
              "s=$(timeout 20 du -sk -- \"$p\" 2>/dev/null | cut -f1); printf 'd\\t%s\\t%s\\n' \"${s:-0}\" \"$p\"; "
              "elif [ -e \"$p\" ] || [ -L \"$p\" ]; then "
              "s=$(wc -c < \"$p\" 2>/dev/null | tr -d ' '); printf 'f\\t%s\\t%s\\n' \"${s:-0}\" \"$p\"; fi; "
              "done; echo DONE")
    try:
        code, out = run(script)
    except Exception:
        logger.debug("created paths: stat failed", exc_info=True)
        return None
    if code != 0 or "DONE" not in out:
        return None
    found: dict[str, dict] = {}
    for line in out.splitlines():
        parts = line.split("\t", 2)
        if len(parts) == 3 and parts[0] in ("d", "f") and parts[2] in paths:
            try:
                size = int(parts[1] or 0)
            except ValueError:
                size = 0
            found[parts[2]] = {"dir": parts[0] == "d", "size": size * 1024 if parts[0] == "d" else size}
    return found


def file_ops_run(file_ops: Any) -> Run:
    def run(script: str) -> tuple[int, str]:
        res = file_ops._exec(script, timeout=60)
        return int(getattr(res, "exit_code", 1) or 0), str(getattr(res, "stdout", "") or "")
    return run


def env_run(env: Any, cwd: Optional[str] = None) -> Run:
    def run(script: str) -> tuple[int, str]:
        res = env.execute(script, cwd=cwd or "", timeout=60)
        return int(res.get("returncode", 1) or 0), str(res.get("output", "") or "")
    return run


def agent_run(agent: Any) -> Optional[Run]:
    try:
        from tools.file_tools import _get_file_ops
        return file_ops_run(_get_file_ops(getattr(agent, "_current_task_id", None) or "default"))
    except Exception:
        logger.debug("created paths: no backend for the agent", exc_info=True)
        return None


# --- command patterns ---------------------------------------------------------------------------------------

_REDIRECT = re.compile(r"^(?:\d*|&)>>?$")
_WORD_OK = re.compile(r"^[^`*?\[\]{}|;&<>()]+$")


def _words(command: str) -> Optional[list[list[str]]]:
    """The simple commands of ``command`` as word lists, redirect operators kept as their own words."""
    try:
        lex = shlex.shlex(command, posix=True, punctuation_chars=";&|<>()")
        lex.whitespace_split = True
        tokens = list(lex)
    except ValueError:
        return None
    segs: list[list[str]] = [[]]
    for i, tok in enumerate(tokens):
        if tok in (";", "&&", "||", "|", "&", "(", ")", ";;", "|&"):
            segs.append([])
            continue
        if tok in (">", ">>", "&>", ">|") and segs[-1] and segs[-1][-1].isdigit() and i and tokens[i - 1].isdigit():
            segs[-1][-1] = segs[-1][-1] + tok
            continue
        segs[-1].append(tok)
    return [s for s in segs if s]


_REDIRECT_OP = re.compile(r"^(?:\d*|&)(?:>>?|>\|)$")
_REDIRECT_GLUED = re.compile(r"^(?:\d*|&)(?:>>?|>\|)([^&].*)$")


def _split_redirects(words: list[str]) -> tuple[list[str], list[str]]:
    """``words`` without their output redirects, and the files those redirects name (``>``, ``>>``, ``>|``,
    ``2>``, ``&>``, ``&>>``, written apart from the file or glued to it). ``>&2`` and ``2>&1`` name no file."""
    rest: list[str] = []
    targets: list[str] = []
    i = 0
    while i < len(words):
        w = words[i]
        if _REDIRECT_OP.match(w):
            if i + 1 < len(words):
                targets.append(words[i + 1])
            i += 2
            continue
        m = _REDIRECT_GLUED.match(w)
        if m:
            targets.append(m.group(1))
            i += 1
            continue
        rest.append(w)
        i += 1
    return rest, targets


def _resolve(word: str, cwd: Optional[str]) -> Optional[tuple[str, str]]:
    """``("home", rest)`` for a path under $HOME, ``("abs", path)`` otherwise; None when it is not a plain path."""
    if not word or word in ("-", "/dev/null") or word.startswith("/dev/") or word.startswith("/proc/"):
        return None
    for prefix in ("~/", "$HOME/", "${HOME}/"):
        if word.startswith(prefix):
            rest = word[len(prefix):]
            return ("home", posixpath.normpath(rest)) if rest and "$" not in rest and _WORD_OK.match(rest) else None
    if "$" in word or not _WORD_OK.match(word):
        return None
    if posixpath.isabs(word):
        return "abs", posixpath.normpath(word)
    if cwd and posixpath.isabs(cwd):
        return "abs", posixpath.normpath(posixpath.join(cwd, word))
    if cwd and cwd.startswith("~/"):  # a folder under $HOME, as ``cd ~/x`` leaves it
        rest = posixpath.normpath(posixpath.join(cwd[2:], word))
        return ("home", rest) if rest and rest != "." and not rest.startswith("..") else None
    return None


_OPTS_WITH_VALUE = {"git": {"-b", "-B", "--reason", "--orphan"}, "mkdir": {"-m", "--mode"}}


_CLONE_VALUE_OPTS = {
    "git": {"-b", "--branch", "--depth", "-o", "--origin", "--reference", "--reference-if-able",
            "--separate-git-dir", "-c", "--config", "-j", "--jobs", "--filter", "--template", "-u",
            "--upload-pack", "--server-option", "--shallow-since", "--shallow-exclude", "--revision",
            "--bundle-uri", "--ref-format"},
    "gh": {"-u", "--upstream-remote-name"},
}


def _positionals(words: list[str], with_value: set) -> list[str]:
    """The words that are not options (nor an option's value); everything after ``--`` is not read."""
    out, skip = [], False
    for w in words:
        if w == "--":
            break
        if skip:
            skip = False
        elif w in with_value:
            skip = True
        elif not w.startswith("-"):
            out.append(w)
    return out


def _clone_target(prog: str, rest: list[str], cwd: Optional[str], out: dict) -> bool:
    """``git clone`` and ``gh repo clone``: the folder they make is the one named, else the repository's name.
    True when the command is a clone (the generic ``-o`` rule then does not apply: ``git clone -o`` names the remote)."""
    if prog == "git" and rest[:1] == ["clone"]:
        pos = _positionals(rest[1:], _CLONE_VALUE_OPTS["git"])
    elif prog == "gh" and rest[:2] == ["repo", "clone"]:
        pos = _positionals(rest[2:], _CLONE_VALUE_OPTS["gh"])
    else:
        return False
    dest = pos[1] if len(pos) >= 2 else ""
    if not dest and pos:
        dest = re.split(r"[/:]", pos[0].rstrip("/"))[-1]
        dest = dest.removesuffix(".git")
    r = _resolve(dest, cwd) if dest and dest not in (".", "..") else None
    if r:
        out["paths"].append(r)
    return True


_ASSIGN = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", re.DOTALL)
_VAR_REF = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")
_PATHY_VALUE = re.compile(r"^(?:/|~/|\$HOME/|\$\{HOME\}/)")
_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ash", "ksh"})
# Programs that run the rest of their command line, and the options of each that take a value.
_WRAPPERS: dict[str, set] = {
    "env": {"-u", "--unset", "-C", "--chdir", "-S", "--split-string"},
    "nice": {"-n", "--adjustment"}, "nohup": set(), "setsid": set(), "time": {"-f", "-o", "--format", "--output"},
    "command": set(), "exec": {"-a"}, "stdbuf": {"-i", "-o", "-e"}, "ionice": {"-c", "-n", "-p", "-P", "-u"},
    "timeout": {"-s", "--signal", "-k", "--kill-after"}, "flock": {"-w", "--timeout", "-E", "--conflict-exit-code"},
    "sudo": {"-u", "--user", "-g", "--group", "-C", "-D", "--chdir", "-h", "-p", "-r", "-t", "-T"},
    "systemd-run": {"-u", "--unit", "-p", "--property", "-E", "--setenv", "--description", "--slice", "--uid",
                    "--gid", "-M", "--machine", "-H", "--host", "--working-directory", "--service-type",
                    "--nice", "--job-mode", "-C", "--root"},
}
_WRAPPER_POSITIONAL = {"timeout": 1, "flock": 1}  # words that follow the options before the command
_GIT_BARE_OPTS = frozenset({"--no-pager", "-p", "--paginate", "-P", "--bare", "--no-optional-locks",
                            "--literal-pathspecs", "--no-replace-objects", "--no-lazy-fetch"})


def _subst_vars(word: str, env: dict) -> str:
    if "$" not in word or not env:
        return word
    return _VAR_REF.sub(lambda m: env.get(m.group(1) or m.group(2), m.group(0)), word)


def _expand(segs: list[list[str]], out: dict, depth: int = 0) -> list[list[str]]:
    """``segs`` with what the command's own words say plainly spelled out: shell variables the command sets
    (``wt=$HOME/x; git worktree add "$wt"``) put in their uses, assignments in front of a program (``env
    CARGO_TARGET_DIR=~/x cargo test``) named as paths, and programs that run another (``bash -c``, ``env``,
    ``timeout``, ``flock``, ``systemd-run``, ``sudo``, ``nice``...) replaced by the program they run."""
    env: dict[str, str] = {}
    res: list[list[str]] = []
    queue = [list(w) for w in segs]
    while queue:
        words = queue.pop(0)
        base, redirected = _split_redirects(words)
        paths: list[str] = [_subst_vars(t, env) for t in redirected]  # ``> $B.log`` after ``B=~/x``
        changed = False
        base = [_subst_vars(w, env) for w in base]
        while base:
            m = _ASSIGN.match(base[0])
            exported = base[0] in ("export", "declare", "typeset", "local", "readonly") or \
                (base[0] == "declare" and len(base) > 1)
            if m is None and exported:
                base = [w for w in base[1:] if not w.startswith("-")]
                changed = True
                if base and not _ASSIGN.match(base[0]):
                    break
                continue
            if m is None:
                break
            env[m.group(1)] = m.group(2)
            if _PATHY_VALUE.match(m.group(2)):
                paths.append(m.group(2))
            base = base[1:]
            changed = True
        if base and depth < 4:
            prog = posixpath.basename(base[0])
            inner: Optional[list[str]] = None
            if prog in _SHELLS:
                for i, w in enumerate(base[1:], 1):
                    if w == "-c" or (w.startswith("-") and not w.startswith("--") and w.endswith("c")):
                        sub = _words(base[i + 1]) if i + 1 < len(base) else None
                        if sub:
                            queue = _flat(sub) + queue
                            changed = True
                            base = []
                        break
                    if not w.startswith("-"):
                        break
            elif prog in _WRAPPERS:
                inner, assigned = _unwrap(prog, base[1:])
                for a in assigned:
                    am = _ASSIGN.match(a)
                    if am:
                        env[am.group(1)] = am.group(2)
                        if _PATHY_VALUE.match(am.group(2)):
                            paths.append(am.group(2))
                if inner is not None:
                    queue.insert(0, inner + [])
                    changed = True
                    base = []
        if not changed and not paths:
            res.append(words)
            continue
        if paths:
            res.append(["tee", *paths])
        if base:
            res.append(base)
    return res


def _flat(segs: list[list[str]]) -> list[list[str]]:
    return [list(w) for w in segs]


def _unwrap(prog: str, args: list[str]) -> tuple[Optional[list[str]], list[str]]:
    """The command ``prog`` (a wrapper) runs, and the assignments it passes."""
    valued = _WRAPPERS[prog]
    skip_positional = _WRAPPER_POSITIONAL.get(prog, 0)
    assigned: list[str] = []
    i = 0
    while i < len(args):
        w = args[i]
        if w == "--":
            i += 1
            break
        if w.startswith("-") and len(w) > 1:
            i += 2 if (w in valued) else 1
            continue
        if prog == "env" and _ASSIGN.match(w):
            assigned.append(w)
            i += 1
            continue
        if skip_positional:
            skip_positional -= 1
            i += 1
            continue
        break
    rest = args[i:]
    return (rest if rest else None), assigned


def command_candidates(command: str, cwd: Optional[str]) -> dict:
    """What ``command`` may create: ``{"paths": [(kind, path)], "mktemp": bool, "volumes": [name]}``."""
    out: dict = {"paths": [], "mktemp": False, "volumes": [], "parents": []}
    segs = _words(command or "")
    if segs is None and "\n" in (command or ""):
        # A heredoc's body (or a command cut at 300 characters inside one) does not split; its first line is
        # the command itself.
        segs = _words(command.split("\n", 1)[0])
    if not segs:
        return out
    segs = _expand(segs, out)
    for words in segs:
        # Redirects can stand anywhere in a simple command, before its program too (``2>log cmd``), and alone
        # after a subshell or a group (``( cmd ) 2> log``): take them out first, then read the program.
        words, redirected = _split_redirects(words)
        for t in redirected:
            r = _resolve(t, cwd)
            if r:
                out["paths"].append(r)
        while words and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", words[0]):
            words = words[1:]
        if words and posixpath.basename(words[0]) == "sudo" and len(words) > 1 and \
                posixpath.basename(words[1]) == "tee":
            words = words[1:]
        if not words:
            continue
        prog = posixpath.basename(words[0])
        args = words[1:]
        gcwd = cwd
        if prog == "tee":
            for t in _positionals(args, set()):
                r = _resolve(t, cwd)
                if r:
                    out["paths"].append(r)
            continue
        if prog == "git":
            while args and args[0] in _GIT_BARE_OPTS:
                args = args[1:]
            while len(args) >= 2 and args[0] in ("-C", "-c", "--git-dir", "--work-tree"):
                if args[0] == "-C":
                    r = _resolve(args[1], gcwd)
                    gcwd = r[1] if r and r[0] == "abs" else (posixpath.join("~", r[1]) if r else None)
                args = args[2:]
            if len(args) >= 2 and args[:2] == ["worktree", "add"]:
                skip = False
                for w in args[2:]:
                    if skip:
                        skip = False
                    elif w in _OPTS_WITH_VALUE["git"]:
                        skip = True
                    elif not w.startswith("-"):
                        r = _resolve(w, gcwd or cwd)
                        if r:
                            out["paths"].append(r)
                            out["parents"].append(r)
                        break
                continue
        targets: list[str] = []
        makes_parents: list[str] = []
        rest: list[str] = []
        i = 0
        while i < len(args):
            w = args[i]
            if _REDIRECT.match(w) and i + 1 < len(args):
                targets.append(args[i + 1])
                i += 2
                continue
            m = re.match(r"^(?:\d*|&)>>?(.+)$", w)
            if m and not w.startswith(">&") and not re.match(r"^\d*>&", w):
                targets.append(m.group(1))
                i += 1
                continue
            rest.append(w)
            i += 1
        if prog == "cd" and len(rest) == 1:
            r = _resolve(rest[0], cwd)
            cwd = (r[1] if r[0] == "abs" else "~/" + r[1]) if r else None
            continue
        if prog == "mkdir":
            skip = False
            parents = any(w == "--parents" or (w.startswith("-") and not w.startswith("--") and "p" in w)
                          for w in rest)
            for w in rest:
                if skip:
                    skip = False
                elif w in _OPTS_WITH_VALUE["mkdir"]:
                    skip = True
                elif not w.startswith("-"):
                    targets.append(w)
                    if parents:
                        makes_parents.append(w)
        elif prog == "git" and len(rest) >= 3 and rest[0] == "worktree" and rest[1] == "add":
            skip = False
            for w in rest[2:]:
                if skip:
                    skip = False
                elif w in _OPTS_WITH_VALUE["git"]:
                    skip = True
                elif not w.startswith("-"):
                    targets.append(w)
                    makes_parents.append(w)
                    break
        elif prog == "mktemp" and len(segs) == 1:
            out["mktemp"] = True
        elif prog == "docker" and len(rest) >= 3 and rest[:2] == ["volume", "create"]:
            names = [w for w in rest[2:] if not w.startswith("-")]
            if names and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", names[0]):
                out["volumes"].append(names[0])
        elif _clone_target(prog, rest, gcwd, out):
            pass
        else:
            for j, w in enumerate(rest):
                if w in ("-o", "--output") and j + 1 < len(rest):
                    targets.append(rest[j + 1])
                elif w.startswith("--output="):
                    targets.append(w.split("=", 1)[1])
                elif w in ("--target-dir", "--out-dir") and j + 1 < len(rest):
                    targets.append(rest[j + 1])
                elif w.startswith(("--target-dir=", "--out-dir=")):
                    targets.append(w.split("=", 1)[1])
        for t in targets:
            r = _resolve(t, cwd)
            if r:
                out["paths"].append(r)
                if t in makes_parents:
                    out["parents"].append(r)
    return out


def watched(path: str, home: str, bound: Optional[str]) -> bool:
    """Under ~/.cache, ~/Projects, the bound folder, or directly in $HOME."""
    if not _valid_path(path):
        return False
    home = posixpath.normpath(home) if home and posixpath.isabs(home) else ""
    bound = posixpath.normpath(bound) if bound and posixpath.isabs(bound) else ""
    if bound in _PROTECTED or bound == home or (home and _within(home, bound)):
        bound = ""
    if bound and _within(path, posixpath.normpath(bound)) and path != posixpath.normpath(bound):
        return True
    if not home or path in (home, posixpath.join(home, ".cache"), posixpath.join(home, "Projects")):
        return False
    if posixpath.dirname(path) == home:
        return True
    return any(_within(path, posixpath.join(home, d)) and path != posixpath.join(home, d) for d in (".cache", "Projects"))


class CommandProbe:
    """Created paths of one terminal command from its own words: probed before the command runs, checked after.
    A path counts only when the command names it, it was absent before and it exists after the command
    succeeded. A new parent folder counts only for ``mkdir -p`` and ``git worktree add`` (the commands that make
    parents) and only while it holds nothing but the way to the target; otherwise only the target counts."""

    def __init__(self, command: str, cwd: Optional[str], run: Run, bound: Optional[str]):
        self.cands = command_candidates(command, cwd)
        self.command = command
        self.cwd = cwd
        self.run = run
        self.bound = bound
        self.home = ""
        self.missing: dict[str, str] = {}
        self.volumes: list[str] = []
        self.active = bool(self.cands["paths"] or self.cands["mktemp"] or self.cands["volumes"])

    def _full(self, kind: str, p: str) -> str:
        return p if kind == "abs" else (posixpath.join(self.home, p) if self.home else "")

    def before(self) -> None:
        if not self.active:
            return
        script = "printf 'H\\t%s\\n' \"$HOME\"; "
        if self.cands["volumes"]:
            script += ("for v in " + " ".join(_q(v) for v in self.cands["volumes"]) + "; do "
                       "docker volume inspect -- \"$v\" >/dev/null 2>&1 || printf 'V\\t%s\\n' \"$v\"; done; ")
        script += "echo DONE"
        try:
            _code, out = self.run(script)
        except Exception:
            self.active = False
            return
        for line in out.splitlines():
            if line.startswith("H\t"):
                self.home = line[2:].strip()
            elif line.startswith("V\t"):
                self.volumes.append(line[2:].strip())
        parents = {self._full(k, p) for k, p in self.cands["parents"]}
        paths = [self._full(k, p) for k, p in self.cands["paths"]]
        paths = [p for p in paths if p and watched(p, self.home, self.bound)]
        found = missing_tops(self.run, paths) if paths else {}
        for p, top in (found or {}).items():
            if p in parents and watched(top, self.home, self.bound):
                self.missing[p] = top
            else:
                self.missing[p] = p

    def _only_the_way(self, path: str, top: str) -> bool:
        """``top`` holds nothing but the folders on the way to ``path``: nobody else put anything in it."""
        rel = posixpath.relpath(path, top).split("/")
        checks, cur = [], top
        for part in rel:
            checks.append(f"[ \"$(ls -A -- {_q(cur)} 2>/dev/null)\" = {_q(part)} ] || echo NO; ")
            cur = posixpath.join(cur, part)
        try:
            code, out = self.run("".join(checks) + "echo DONE")
        except Exception:
            return False
        return code == 0 and "DONE" in out and "NO" not in out

    def after(self, result: dict) -> list[dict]:
        """The entries this command proved it created (``result`` is the backend's result dict)."""
        if not self.active or result.get("returncode", result.get("exit_code")) != 0:
            return []
        tops = []
        for p, top in self.missing.items():
            tops.append(top if top == p or self._only_the_way(p, top) else p)
        if self.cands["mktemp"]:
            lines = [ln.strip() for ln in str(result.get("output") or "").splitlines() if ln.strip()]
            if len(lines) == 1 and watched(lines[0], self.home, self.bound):
                tops.append(lines[0])
        tops = list(dict.fromkeys(tops))
        items = []
        if tops:
            found = stat_paths(self.run, tops) or {}
            items = [{"path": p, **found[p], "exact": True} for p in tops if p in found]
        items += [{"path": f"docker-volume:{v}", "exact": True} for v in self.volumes]
        return items


MAX_TRACE_ITEMS = 500


def _trace_roots(home: str, bound: Optional[str]) -> set[str]:
    """The folders whose new children a trace records without the command naming them."""
    roots: set[str] = set()
    home = posixpath.normpath(home) if home and posixpath.isabs(home) else ""
    if home:
        roots |= {home, posixpath.join(home, ".cache"), posixpath.join(home, "Projects")}
    bound = posixpath.normpath(bound) if bound and posixpath.isabs(bound) else ""
    if bound and bound not in _PROTECTED and bound != home and not (home and _within(home, bound)):
        roots.add(bound)
    return roots


def _word_paths(command: str, cwd: Optional[str]) -> list[tuple[str, str]]:
    """Every word of ``command`` that reads as a path (an option's ``=value`` too), resolved like
    ``command_candidates`` resolves its targets."""
    out = []
    for words in _words(command or "") or []:
        for w in words:
            w = w.split("=", 1)[1] if w.startswith("-") and "=" in w else w
            if w and not w.startswith("-"):
                r = _resolve(w, cwd)
                if r:
                    out.append(r)
    return out


def traced_items(result: dict, probe: CommandProbe) -> list[dict]:
    """The traced top-most paths of ``result`` worth recording: the parent is $HOME, ~/.cache, ~/Projects or the
    chat's folder, or the command's own words name the path or a path inside it. Anything deeper that nothing
    names (a file in a tool's cache) is left out."""
    raw = result.get("created_paths")
    if not isinstance(raw, list):
        return []
    home = probe.home or _home(probe.run)
    roots = _trace_roots(home, probe.bound)
    named = [p if kind == "abs" else (posixpath.join(home, p) if home else "")
             for kind, p in probe.cands["paths"] + _word_paths(probe.command, probe.cwd)]
    named = [p for p in named if p]
    out = []
    for item in raw[:MAX_TRACE_ITEMS]:
        if not isinstance(item, dict) or item.get("source") != "trace" or not _valid_path(item.get("path")):
            continue
        path = posixpath.normpath(item["path"])
        if posixpath.dirname(path) in roots or any(_within(n, path) for n in named):
            size = item.get("size")
            out.append({"path": path, "dir": item.get("dir") is True, "exact": True,
                        "size": size if isinstance(size, int) and not isinstance(size, bool) and size >= 0 else 0,
                        "uid": _trace_uid(item.get("uid")), "sudo": item.get("sudo") is True})
    return out


def vanished_items(result: dict, probe: CommandProbe) -> list[dict]:
    """The traced paths of ``result["vanished_paths"]`` (made and removed again by the command's own processes)
    worth recording: only those the command's words name, or a folder above one. A temporary file a tool makes and
    removes by itself is not a path the chat will ever delete."""
    raw = result.get("vanished_paths")
    if not isinstance(raw, list):
        return []
    home = probe.home or _home(probe.run)
    named = [p if kind == "abs" else (posixpath.join(home, p) if home else "")
             for kind, p in probe.cands["paths"] + _word_paths(probe.command, probe.cwd)]
    named = [p for p in named if p]
    out = []
    for item in raw[:MAX_TRACE_ITEMS]:
        if not isinstance(item, dict) or item.get("source") != "trace" or not _valid_path(item.get("path")):
            continue
        path = posixpath.normpath(item["path"])
        if any(_within(n, path) for n in named):
            out.append({"path": path, "dir": False, "exact": True, "size": 0, "gone": True,
                        "uid": _trace_uid(item.get("uid")), "sudo": False})
    return out


def record_vanished(agent: Any, command: str, result: dict, probe: Optional[CommandProbe]) -> None:
    """Record, as the chat's own and gone, the paths the traced command made and removed again."""
    if agent is None or not isinstance(result, dict) or probe is None:
        return
    found = vanished_items(result, probe)
    if found:
        record(agent, found, "terminal", command, source="trace")


def record_command(agent: Any, command: str, result: dict, probe: Optional[CommandProbe]) -> None:
    """After a foreground terminal command: what a trace of it, or else its own words, proved it created. With a
    trace (``result["trace"]``) only its items count, even for a command that failed; the command patterns are
    the fallback for a command that was not traced, or whose trace may miss paths (lost or incomplete). A
    device's inotify report of what appeared while it ran is never used: it names no process."""
    if agent is None or not isinstance(result, dict) or probe is None:
        return
    if probe.home:
        remember_home(chat_key(agent), probe.home)
    trace = result.get("trace")
    if isinstance(trace, dict):
        found = traced_items(result, probe)
        if found:
            record(agent, found, "terminal", command, source="trace")
        record_vanished(agent, command, result, probe)
        lost = trace.get("lost")
        if trace.get("incomplete") is not True and not (isinstance(lost, int) and not isinstance(lost, bool)
                                                        and lost > 0):
            ok = result.get("returncode", result.get("exit_code")) == 0
            if ok and probe.volumes:  # docker's daemon makes a volume, not the command's processes
                _record_volumes(agent, [{"path": f"{VOLUME_PREFIX}{v}"} for v in probe.volumes], command)
            return
    items = probe.after(result)
    volumes = [i for i in items if i["path"].startswith(VOLUME_PREFIX)]
    items = [i for i in items if not i["path"].startswith(VOLUME_PREFIX)]
    if items:
        record(agent, items, "terminal", command)
    if volumes:
        _record_volumes(agent, volumes, command)


def _record_volumes(agent: Any, volumes: list[dict], command: str) -> None:
    key = chat_key(agent)
    with _LOCK:
        data = load(key)
        have = {e.get("path") for e in data["entries"]}
        for v in volumes:
            if v["path"] not in have:
                data["entries"].append({"path": v["path"], "by": creator_id(agent), "tool": "terminal",
                                        "command": command[:300], "time": time.time(), "size": 0, "dir": False,
                                        "exists": True, "checked": time.time(), "exact": True, "kind": "volume",
                                        "source": "command"})
        _save(key, data)


# --- the file tools -----------------------------------------------------------------------------------------

def before_write(file_ops: Any, paths: list[str]) -> dict[str, str]:
    """Path -> top-most new path, for each of ``paths`` that does not exist yet (probed on the backend)."""
    if current_agent() is None:
        return {}
    try:
        return missing_tops(file_ops_run(file_ops), [p for p in paths if p]) or {}
    except Exception:
        logger.debug("created paths: write probe failed", exc_info=True)
        return {}


def after_write(tool: str, tops: dict[str, str], sizes: Optional[dict[str, int]] = None) -> None:
    agent = current_agent()
    if agent is None or not tops:
        return
    sizes = sizes or {}
    items = [{"path": top, "dir": top != path, "size": int(sizes.get(path) or 0), "exact": True}
             for path, top in tops.items()]
    try:
        record(agent, items, tool)
    except Exception:
        logger.debug("created paths: record failed", exc_info=True)


# --- the notice and the tool --------------------------------------------------------------------------------

def human_size(n: int) -> str:
    size = float(n or 0)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def _age(t: Any) -> str:
    try:
        secs = max(0, time.time() - float(t))
    except (TypeError, ValueError):
        return "?"
    if secs < 3600:
        return f"{int(secs // 60)}m"
    if secs < 86400:
        return f"{int(secs // 3600)}h"
    return f"{int(secs // 86400)}d"


NOTICE_TITLE = "Files this agent created that still exist"


def notice_text(items: list[dict], me: str, names: Optional[dict] = None, attempt: int = 1,
                inner: Optional[list[dict]] = None, sudo_roots: Iterable[str] = ()) -> str:
    lines = [NOTICE_TITLE, ""]
    if attempt > 1:
        lines += [f"You have not decided these yet (request {attempt}). You cannot finish until every item below "
                  "is deleted, kept with a reason, or handed to the user with a reason. Do that now, with tool "
                  "calls, before any other text.", ""]
    lines += [
             "Before you report done, decide each item below:",
             "- delete it: leftovers(action=\"delete\", paths=[...]) (no approval; it works for what your subagents "
             "made too),",
             "- keep it: leftovers(action=\"keep\", paths=[...], reason=\"one line why\"),",
             "- or, when only the user can judge it, leftovers(action=\"hand_over\", paths=[...], reason=\"...\"): it is "
             "kept and listed on the user's Leftovers page; nobody is asked in the chat.",
             "Keep what is the work product (files the user asked for, repos, commits). Delete scratch, "
             "worktrees and build output you no longer need. An item marked kept was decided earlier, by a "
             "subagent or a day or more ago: delete it, or keep it again with a fresh reason. Your answer above is "
             "already shown to the user: do not repeat or restate it. When every item is decided, end with one "
             "short line saying what you deleted, kept or handed over.", ""]
    for e in items[:MAX_NOTICE_ITEMS]:
        by = e.get("by") or "?"
        name = (names or {}).get(by) or ""
        who = "" if by == me else f", by {name[:60] + ('…' if len(name) > 60 else '') if name else 'a subagent'}"
        what = e.get("tool") or "?"
        if what == "terminal" and e.get("command"):
            what = (e["command"].split("\n", 1)[0])[:60]
        d = e.get("decision") if isinstance(e.get("decision"), dict) else None
        if d and temporary_reason(d.get("reason")) and not d.get("handed_over") and not _work_product(d.get("reason")):
            what += f'; you kept it "{d.get("reason")}", which is not a decision now that you are done'
        elif d:
            dby = str(d.get("by") or "")
            who_kept = "you" if dby == me else ((names or {}).get(dby) or "a subagent")
            what += f'; kept by {who_kept[:60]} {_age(d.get("time"))} ago: "{str(d.get("reason") or "")[:120]}"'
        root = ("; root-owned: delete it with sudo rm -rf yourself"
                if e.get("sudo") is True and _sudo_ok(e.get("path"), sudo_roots) else
                "; root-owned: hand it over, do not sudo it" if e.get("sudo") is True else "")
        lines.append(f"- {e['path']}{'/' if e.get('dir') else ''} ({human_size(e.get('size') or 0)}, "
                     f"{_age(e.get('time'))} ago{who}; {what}{root})")
    if len(items) > MAX_NOTICE_ITEMS:
        lines.append(f"- and {len(items) - MAX_NOTICE_ITEMS} more: leftovers(action=\"list\")")
    lines += _inner_lines(inner or [])
    return "\n".join(lines)


REVIEW_TITLE = "Tidy up your leftovers now"


def review_request(chat: str) -> Optional[dict]:
    """What the hub's \"Tidy up\" button sends to one chat: ``{"kind", "text"}``, the text of a short turn that
    only reviews the chat's leftovers with the ``leftovers`` tool and reports what it deleted and kept. The hub
    submits it as an injected kind (``agent/authorship.py``), so it never shows as the user's message. ``None``
    when the chat has nothing left to review. Every existing item is listed, decided or not: the user asked."""
    from agent.authorship import LEFTOVERS_REVIEW
    data = load(chat)
    items = [e for e in data["entries"] if isinstance(e, dict) and e.get("exists", True)
             and e.get("user") != "keep" and not _covered(e, data)]
    if not items:
        return None
    items.sort(key=lambda e: -(e.get("size") or 0))
    names = data.get("names") or {}
    lines = [REVIEW_TITLE, "",
             "The user asked you to review everything your agents created that still exists. Do only this: no "
             "other work, no other tools than leftovers (and a read of a file when you must know what it is).",
             "- delete what is scratch or no longer needed: leftovers(action=\"delete\", paths=[...]),",
             "- keep the work product with a fresh one-line reason: leftovers(action=\"keep\", paths=[...], reason=...),",
             "- or, when only the user can judge, leftovers(action=\"hand_over\", paths=[...], reason=...).",
             "Then report in one or two lines what you deleted and what you kept, and why. Skip an item a "
             "subagent that is still running works in.", ""]
    for e in items[:MAX_NOTICE_ITEMS]:
        by = str(e.get("by") or "")
        d = e.get("decision") if isinstance(e.get("decision"), dict) else None
        note = f'; kept {_age(d.get("time"))} ago: "{str(d.get("reason") or "")[:120]}"' if d else "; undecided"
        who = "" if by == chat else f", by {(names.get(by) or 'a subagent')[:60]}"
        lines.append(f"- {e['path']}{'/' if e.get('dir') else ''} ({human_size(e.get('size') or 0)}, "
                     f"{_age(e.get('time'))} ago{who}{note})")
    if len(items) > MAX_NOTICE_ITEMS:
        lines.append(f"- and {len(items) - MAX_NOTICE_ITEMS} more: leftovers(action=\"list\")")
    lines += _inner_lines(inner_items(None, data, items))
    return {"kind": LEFTOVERS_REVIEW, "text": "\n".join(lines)}


def _inner_lines(inner: list[dict]) -> list[str]:
    """The prompt lines for build output inside kept folders: each with its size and what it is."""
    if not inner:
        return []
    lines = ["", "Regenerable build output and other large folders inside the folders above are listed on their own "
                 "(largest first). Delete the output you no longer need: leftovers(action=\"delete\", "
                 "paths=[...]). Keep the folder, its source, its commits and anything you still need. "
                 "leftovers(action=\"list\") shows the current sizes."]
    for i in inner[:MAX_NOTICE_ITEMS]:
        lines.append(f"- {i['path']}/ ({human_size(i['size'])}; {i.get('label') or 'regenerable build output'})")
    if len(inner) > MAX_NOTICE_ITEMS:
        lines.append(f"- and {len(inner) - MAX_NOTICE_ITEMS} more: leftovers(action=\"list\")")
    return lines


# --- build output inside a recorded folder --------------------------------------------------------------------

MIN_INNER_BYTES = 100 * 1024 * 1024
BIG_INNER_BYTES = 1024 * 1024 * 1024
INNER_TTL_S = 3600
MAX_INNER_ITEMS = 60
_INNER_NAMES = ("target", "target-*", "ci-target-*", "build", "runs", "bins", "tmp", ".cache", "node_modules",
                "CMakeFiles")
_INNER_FIND = (
    r'''d=$1; find "$d" -mindepth 1 -maxdepth 6 \( -name .git -prune \) -o -type d \( '''
    + " -o ".join(f"-name {shlex.quote(n)}" for n in _INNER_NAMES) +
    r''' \) -prune -print 2>/dev/null | head -200 | while IFS= read -r p; do
  if [ -n "$(git -C "$(dirname -- "$p")" ls-files -- "$(basename -- "$p")" 2>/dev/null | head -1)" ]; then continue; fi
  printf 'C\t%s\n' "$p"; done
if [ -e "$d/.git" ]; then git -C "$d" ls-files -o --directory 2>/dev/null | head -200 |
  while IFS= read -r p; do case $p in */) printf 'U\t%s\n' "$d/${p%/}";; esac; done; fi
''')
# Folders by size, whatever they are called (dumps/, game/, cache/, run/ ...): a capped ``du`` keeps what it counted
# when the cap hits. A folder that holds a checkout (a ``.git`` inside), tracked files, or sits in a checkout
# without being git-ignored, is source: never listed.
_INNER_BIG = (
    r'''timeout 45 du -k -x --max-depth=4 -- "$d" 2>/dev/null | awk -F'\t' -v m=@MIN_KB@ '$1 >= m' | sort -rn |
  head -300 | while IFS=$'\t' read -r k p; do
  [ "$p" = "$d" ] && continue
  [ -e "$p/.git" ] && continue
  if git -C "$p" rev-parse --show-toplevel >/dev/null 2>&1 && ! git -C "$p" check-ignore -q -- "$p" 2>/dev/null; then continue; fi
  if [ -n "$(find "$p" -maxdepth 4 -name .git -print -quit 2>/dev/null)" ]; then continue; fi
  if [ -n "$(git -C "$(dirname -- "$p")" ls-files -- "$(basename -- "$p")" 2>/dev/null | head -1)" ]; then continue; fi
  printf 'B\t%s\t%s\n' "$k" "$p"; done
''')


def _inner_script() -> str:
    return _INNER_FIND + _INNER_BIG.replace("@MIN_KB@", str(max(1, BIG_INNER_BYTES // 1024))) + "echo DONE\n"


_SIZE_SCRIPT = (
    'p=$1; o=$(timeout 15 du -k -x -d1 -- "$p" 2>/dev/null); rc=$?; '
    'if [ $rc -eq 124 ]; then printf \'L\\t%s\\n\' "$(printf %s "$o" | awk -v p="$p" \'$2 != p {s += $1} END {print s + 0}\')"; '
    'else printf \'S\\t%s\\n\' "$(printf %s "$o" | tail -n 1 | cut -f1)"; fi')
INNER_BUDGET_S = 40.0
INNER_SCAN_DEADLINE_S = 150.0


def _walk_size(run: Run, path: str) -> Optional[int]:
    """Bytes under ``path``; a walk that hits its 15 s cap reports what it had counted (a lower bound, which is
    enough to tell a huge folder from a small one). ``None`` when the folder is gone or the probe failed."""
    try:
        code, out = run(f"set -- {_q(path)}; " + _SIZE_SCRIPT)
    except Exception:
        return None
    if code != 0:
        return None
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) == 2 and parts[0] in ("S", "L"):
            try:
                return int(parts[1]) * 1024
            except ValueError:
                return None
    return None


def _scan_inner(run: Run, folder: str, budget_s: float = INNER_BUDGET_S) -> Optional[list[dict]]:
    """The regenerable subfolders of ``folder`` (build output by name, or untracked/git-ignored folders of a
    worktree, never one that holds a tracked file), with their sizes, largest first; ``None`` when the probe
    failed. Each folder is sized with a capped walk and the whole scan stops sizing at ``budget_s``; the ones
    left unsized are not listed this time (the next scan, an hour on, starts with them)."""
    try:
        code, out = run(f"set -- {_q(folder)}; " + _inner_script())
    except Exception:
        logger.debug("created paths: inner scan failed", exc_info=True)
        return None
    if code != 0 or "DONE" not in out:
        return None
    named, loose, big = [], [], {}
    for line in out.splitlines():
        if line[:2] in ("C\t", "U\t"):
            p = posixpath.normpath(line[2:])
            if _valid_path(p) and p != folder and _within(p, folder):
                (named if line[0] == "C" else loose).append(p)
        elif line.startswith("B\t"):
            _, _, rest = line.partition("\t")
            kb, _, raw = rest.partition("\t")
            p = posixpath.normpath(raw)
            if kb.isdigit() and _valid_path(p) and p != folder and _within(p, folder):
                big[p] = int(kb) * 1024
    # An untracked folder that holds a build folder is listed by that build folder, the more precise item.
    loose = [p for p in loose if not any(_within(q, p) for q in named)]
    found = list(dict.fromkeys(named + loose))
    found = [p for p in found if not any(q != p and _within(p, q) for q in found)]
    # A large folder is listed by what holds its size: one that a single subfolder fills by half or more gives
    # way to that subfolder. A named or git-ignored item beats a large folder it holds or sits inside.
    big = {p: n for p, n in big.items() if not any(q != p and _within(q, p) and m * 2 >= n for q, m in big.items())
           and not any(_within(p, q) or _within(q, p) for q in found)}
    start = time.monotonic()
    items = [{"path": p, "size": n, "big": True} for p, n in big.items()]
    for p in found:
        if time.monotonic() - start >= budget_s:
            break
        size = _walk_size(run, p)
        if size is not None:
            items.append({"path": p, "size": size})
    items.sort(key=lambda i: -i["size"])
    return items[:MAX_INNER_ITEMS]


def inner_items(agent: Any, data: dict, entries: list[dict], run: Optional[Run] = None) -> list[dict]:
    """Build output inside the existing recorded folders of ``entries``, as rows of their own (``inside`` names
    the folder). Re-scanned on the backend at most once an hour per folder; cached in the record."""
    cache = data.setdefault("inner", {})
    now = time.time()
    changed = False
    rows: list[dict] = []
    # Folders never scanned go first, then the stalest, so a scan cut off by its overall deadline resumes where it
    # stopped on the next call instead of re-scanning the same first folders every time.
    entries = sorted(entries, key=lambda e: float((cache.get(e.get("path")) or {}).get("checked") or 0)
                     if isinstance(e, dict) else 0.0)
    started = time.monotonic()
    for e in entries:
        if not (isinstance(e, dict) and e.get("dir") and e.get("exists", True) and _valid_path(e.get("path"))):
            continue
        folder = e["path"]
        got = cache.get(folder)
        stale = not isinstance(got, dict) or now - float(got.get("checked") or 0) >= INNER_TTL_S
        if run is not None and stale and time.monotonic() - started < INNER_SCAN_DEADLINE_S:
            items = _scan_inner(run, folder)
            if items is not None:
                got = cache[folder] = {"checked": now, "items": items}
                changed = True
        for i in (got or {}).get("items") or []:
            if int(i.get("size") or 0) >= MIN_INNER_BYTES:
                big = i.get("big") is True
                rows.append({"path": i["path"], "size": int(i["size"]), "dir": True, "inside": folder,
                             "by": e.get("by"), "kind": "large folder" if big else "build output",
                             "label": (f"large folder inside {folder}, not recognised as build output: check what it "
                                       "holds first" if big else f"regenerable build output inside {folder}")})
    if changed:
        with _LOCK:
            fresh = load(data.get("chat") or chat_key(agent))
            fresh["inner"] = {**(fresh.get("inner") or {}), **cache}
            _save(fresh["chat"], fresh)
    rows.sort(key=lambda r: -r["size"])
    return list({r["path"]: r for r in reversed(rows)}.values())[::-1]


def _forget_inner(data: dict, path: str) -> None:
    for got in (data.get("inner") or {}).values():
        if isinstance(got, dict) and isinstance(got.get("items"), list):
            got["items"] = [i for i in got["items"] if not _within(str(i.get("path")), path)]


def leftovers_tool(action: str = "list", paths: Optional[list] = None, reason: str = "", agent: Any = None) -> str:
    agent = agent if agent is not None else current_agent()
    key = chat_key(agent)
    if not key:
        return json.dumps({"ok": False, "error": "no chat to read"})
    action = (action or "list").strip().lower()
    if action == "list":
        settle_gone(agent)
        data = load(key)
        me, names = creator_id(agent), data.get("names") or {}
        rows = []
        for e in lane_entries(agent, data):
            if not e.get("exists", True):
                continue
            row = {k: e.get(k) for k in ("path", "by", "tool", "size", "dir", "exists", "decision")}
            row["exists"] = True
            row["goal"] = "" if row["by"] == key else str(names.get(row["by"]) or "")
            row["creator"] = "this chat" if row["by"] == key else row["by"]
            row["mine"] = row["by"] == me
            row["age"] = _age(e.get("time"))
            if e.get("sudo") is True:
                row["sudo"] = True
            rows.append(row)
        listed = {r["path"] for r in rows}
        for i in inner_items(agent, data, [e for e in lane_entries(agent, data) if e.get("exists", True)],
                             agent_run(agent)):
            if i["path"] in listed:
                continue
            rows.append({"path": i["path"], "by": i["by"], "size": i["size"], "dir": True, "exists": True,
                         "inside": i["inside"], "kind": i["kind"], "mine": i["by"] == me,
                         "creator": "this chat" if i["by"] == key else i["by"],
                         "note": f"{i['label']}: delete it to free space; the folder, its source and commits stay"})
        rows.sort(key=lambda r: -(r.get("size") or 0))
        return json.dumps({"ok": True, "chat": key, "count": len(rows), "entries": rows[:200]}, ensure_ascii=False)
    if action == "delete":
        if not isinstance(paths, list) or not paths:
            return json.dumps({"ok": False, "error": "paths is required"})
        return json.dumps(delete(agent, [str(p) for p in paths]), ensure_ascii=False)
    if action in _DECISIONS:
        if not isinstance(paths, list) or not paths:
            return json.dumps({"ok": False, "error": "paths is required"})
        if not (reason or "").strip():
            return json.dumps({"ok": False, "error": "reason is required: one line on why"})
        return json.dumps(decide(agent, [str(p) for p in paths], action, reason), ensure_ascii=False)
    return json.dumps({"ok": False, "error": f"unknown action {action!r}"})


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
        "also change a decision a subagent made. "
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

from tools.registry import registry

registry.register(
    name="leftovers", toolset="file", schema=LEFTOVERS_SCHEMA,
    handler=lambda args, **kw: leftovers_tool(action=args.get("action", "list"), paths=args.get("paths"),
                                              reason=args.get("reason") or ""),
    emoji="🧹")
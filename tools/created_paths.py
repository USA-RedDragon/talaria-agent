"""Files and folders the agents of a chat created, kept per chat so nothing an agent leaves behind is lost.

Three sources record a path, each only when it did not exist before:

* the file tools (``write_file``, ``patch``): the top-most folder or file a write created, probed before it ran;
* the terminal backend: a Talaria device reports, with each command's result (``created_paths``), the top-most
  new paths under ~/.cache, ~/Projects, $HOME and the chat's bound folder while the command ran;
* known command patterns (``mkdir``, ``git worktree add``, ``-o``/``--output``, ``>`` redirects, ``mktemp``,
  ``docker volume create``), checked for existence before the command runs and again after it.

Each entry keeps the path, which chat or subagent created it, the tool or command, the time, the size and
whether it still exists. Before an agent reports done it is shown what it created that still exists
(``agent/turn_stop_gates.py``) and deletes each item, keeps it with a reason or hands it to the user
(the ``leftovers`` tool). Nothing is ever deleted automatically. Deleting a recorded path needs no approval
card (``tools/approval_own_jobs.py``), for the chat's own agents only.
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
_DECISIONS = ("keep", "hand_over")
_LOCK = threading.RLock()
_SAFE_KEY = re.compile(r"[^A-Za-z0-9_.-]")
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
    for e in data["entries"]:
        if isinstance(e, dict) and isinstance(e.get("decision"), dict) and \
                e["decision"].get("reason") == "the agent finished without deciding":
            del e["decision"]
    return data


def _save(key: str, data: dict) -> None:
    path = _file(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _valid_path(path: Any) -> bool:
    return (isinstance(path, str) and posixpath.isabs(path) and not any(c in path for c in "\n\t\x00")
            and posixpath.normpath(path) not in _PROTECTED)


def record(agent: Any, items: Iterable[dict], tool: str, command: str = "") -> list[dict]:
    """Add the paths in ``items`` (``{"path", "dir", "size", "exact"}``) as created by ``agent``. A path the chat
    already holds keeps its first creator; one recorded as gone is recorded again. Returns the new entries."""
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
            if any(_within(path, p) for p, e in index.items() if p != path and e.get("exists", True)):
                continue
            size = item.get("size")
            entry = {
                "path": path, "by": by, "tool": tool, "command": (command or "")[:300], "time": now,
                "size": size if isinstance(size, int) and not isinstance(size, bool) and size >= 0 else 0,
                "dir": item.get("dir") is True, "exists": True, "checked": now,
                "exact": item.get("exact", True) is not False,
            }
            old = index.get(path)
            if old is not None and old.get("exists", True):
                if entry["exact"] and not old.get("exact", True):
                    old["exact"] = True
                old["size"] = max(int(old.get("size") or 0), entry["size"])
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
    with another command) and that is not known to be gone: the chat's own paths for the approval review."""
    data = load(chat_key(agent))
    return {e["path"]: bool(e.get("dir")) for e in data["entries"]
            if isinstance(e, dict) and _valid_path(e.get("path")) and e.get("exact", True)
            and e.get("exists", True)}


def _running_subagents() -> set[str]:
    try:
        from tools.delegate_tool_registry import _active_subagents, _active_subagents_lock
        with _active_subagents_lock:
            return {str(r.get("subagent_id")) for r in _active_subagents.values() if r.get("subagent_id")}
    except Exception:
        return set()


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
        from tools.delegate_tool_wait import waits_of
        out += [f"watched process {w.get('session_id')}" for w in waits_of(agent)]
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
                        r"still (?:running|in use|needed)|in progress)\b", re.I)


def temporary_reason(reason: Any) -> bool:
    """A keep that only defers the cleanup ("until the rollout finishes"): not a decision at a real finish."""
    return isinstance(reason, str) and bool(_TEMPORARY.search(reason))


def settled(e: dict) -> bool:
    """The agent decided on the entry: deleted it, kept it for good with a reason, or handed it to the user."""
    d = e.get("decision")
    if not isinstance(d, dict):
        return False
    return not (d.get("action") == "keep" and temporary_reason(d.get("reason")))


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
        if by in data["tree"] and by not in data.setdefault("finished", []):
            data["finished"].append(by)
            _save(key, data)


def pending(agent: Any, data: Optional[dict] = None) -> list[dict]:
    """Existing, undecided entries that ``agent`` or a finished subagent below it created. A subagent counts as
    finished only once its final result was given; until then its paths are its own gate's."""
    key = chat_key(agent)
    data = data if data is not None else load(key)
    me = creator_id(agent)
    finished = set(data.get("finished") or [])
    running = (_running_subagents() | (set(data.get("tree") or {}) - finished)) - {me}
    out = []
    for e in data["entries"]:
        if not isinstance(e, dict) or not e.get("exists", True) or settled(e) or _covered(e, data):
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


def decide(agent: Any, paths: list[str], action: str, reason: str) -> dict:
    """Mark the chat's entries for ``paths`` kept or handed to the user, with ``reason``."""
    if action not in _DECISIONS:
        return {"ok": False, "error": f"unknown decision {action!r}"}
    if action == "keep" and temporary_reason(reason):
        return {"ok": False, "error": "a keep must be for good: if you still need the path, keep working and delete it "
                                      "when you are done; otherwise hand it to the user with a reason"}
    key = chat_key(agent)
    wanted = {posixpath.normpath(p) for p in paths if isinstance(p, str) and p}
    done, unknown = [], []
    with _LOCK:
        data = load(key)
        for e in data["entries"]:
            if e.get("path") in wanted:
                e["decision"] = {"action": "keep", "reason": (reason or "").strip()[:300], "by": creator_id(agent),
                                 "time": time.time()}
                if action == "hand_over":
                    e["decision"]["handed_over"] = True
                done.append(e["path"])
        unknown = sorted(wanted - set(done))
        if done:
            _save(key, data)
    return {"ok": bool(done), "decided": done, "unknown": unknown}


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
    return None


_OPTS_WITH_VALUE = {"git": {"-b", "-B", "--reason", "--orphan"}, "mkdir": {"-m", "--mode"}}


def command_candidates(command: str, cwd: Optional[str]) -> dict:
    """What ``command`` may create: ``{"paths": [(kind, path)], "mktemp": bool, "volumes": [name]}``."""
    out: dict = {"paths": [], "mktemp": False, "volumes": []}
    segs = _words(command or "")
    if not segs:
        return out
    for words in segs:
        while words and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", words[0]):
            words = words[1:]
        if not words:
            continue
        prog = posixpath.basename(words[0])
        args = words[1:]
        if prog == "git":
            gcwd = cwd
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
                        r = _resolve(w, gcwd if gcwd and posixpath.isabs(gcwd) else cwd)
                        if r:
                            out["paths"].append(r)
                        break
                continue
        targets: list[str] = []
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
            cwd = r[1] if r and r[0] == "abs" else None
            continue
        if prog == "mkdir":
            skip = False
            for w in rest:
                if skip:
                    skip = False
                elif w in _OPTS_WITH_VALUE["mkdir"]:
                    skip = True
                elif not w.startswith("-"):
                    targets.append(w)
        elif prog == "git" and len(rest) >= 3 and rest[0] == "worktree" and rest[1] == "add":
            skip = False
            for w in rest[2:]:
                if skip:
                    skip = False
                elif w in _OPTS_WITH_VALUE["git"]:
                    skip = True
                elif not w.startswith("-"):
                    targets.append(w)
                    break
        elif prog == "mktemp" and len(segs) == 1:
            out["mktemp"] = True
        elif prog == "docker" and len(rest) >= 3 and rest[:2] == ["volume", "create"]:
            names = [w for w in rest[2:] if not w.startswith("-")]
            if names and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", names[0]):
                out["volumes"].append(names[0])
        else:
            for j, w in enumerate(rest):
                if w in ("-o", "--output") and j + 1 < len(rest):
                    targets.append(rest[j + 1])
                elif w.startswith("--output="):
                    targets.append(w.split("=", 1)[1])
        for t in targets:
            r = _resolve(t, cwd)
            if r:
                out["paths"].append(r)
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
    """Created paths of one terminal command from its own words: probed before the command runs, checked after."""

    def __init__(self, command: str, cwd: Optional[str], run: Run, bound: Optional[str]):
        self.cands = command_candidates(command, cwd)
        self.run = run
        self.bound = bound
        self.home = ""
        self.missing: dict[str, str] = {}
        self.volumes: list[str] = []
        self.active = bool(self.cands["paths"] or self.cands["mktemp"] or self.cands["volumes"])

    def before(self) -> None:
        if not self.active:
            return
        homes = [p for k, p in self.cands["paths"] if k == "home"]
        script = "printf 'H\\t%s\\n' \"$HOME\"; "
        if self.cands["volumes"]:
            script += ("for v in " + " ".join(_q(v) for v in self.cands["volumes"]) + "; do "
                       "docker volume inspect -- \"$v\" >/dev/null 2>&1 || printf 'V\\t%s\\n' \"$v\"; done; ")
        script += "echo DONE"
        try:
            code, out = self.run(script)
        except Exception:
            self.active = False
            return
        for line in out.splitlines():
            if line.startswith("H\t"):
                self.home = line[2:].strip()
            elif line.startswith("V\t"):
                self.volumes.append(line[2:].strip())
        if not self.home and homes:
            homes = []
        paths = [p for k, p in self.cands["paths"] if k == "abs"]
        paths += [posixpath.join(self.home, p) for p in homes]
        paths = [p for p in paths if watched(p, self.home, self.bound)]
        found = missing_tops(self.run, paths) if paths else {}
        self.missing = {t: t for t in (found or {}).values() if watched(t, self.home, self.bound)}

    def after(self, result: dict, reported: Iterable[str] = ()) -> list[dict]:
        """The entries this command proved it created (``result`` is the backend's result dict)."""
        if not self.active or result.get("returncode", result.get("exit_code")) != 0:
            return []
        tops = [t for t in self.missing if t not in set(reported)]
        if self.cands["mktemp"]:
            lines = [ln.strip() for ln in str(result.get("output") or "").splitlines() if ln.strip()]
            if len(lines) == 1 and watched(lines[0], self.home, self.bound):
                tops.append(lines[0])
        items = []
        if tops:
            found = stat_paths(self.run, tops) or {}
            items = [{"path": p, **found[p], "exact": True} for p in tops if p in found]
        items += [{"path": p, "exact": True} for p in reported if p in self.missing]
        items += [{"path": f"docker-volume:{v}", "exact": True} for v in self.volumes]
        return items


def record_command(agent: Any, command: str, result: dict, probe: Optional[CommandProbe]) -> None:
    """After a foreground terminal command: what the device reported, then what the command's words proved."""
    if agent is None or not isinstance(result, dict):
        return
    reported = [e for e in result.get("created_paths") or () if isinstance(e, dict) and e.get("path")]
    items = [{"path": e["path"], "dir": e.get("dir") is True, "size": e.get("size") or 0,
              "exact": e.get("shared") is not True} for e in reported]
    proven = probe.after(result, [e["path"] for e in reported]) if probe is not None else []
    exact = {i["path"] for i in proven}
    for i in items:
        if i["path"] in exact:
            i["exact"] = True
    items += [i for i in proven if i["path"] not in {x["path"] for x in items}]
    volumes = [i for i in items if i["path"].startswith("docker-volume:")]
    items = [i for i in items if not i["path"].startswith("docker-volume:")]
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
                                        "exists": True, "checked": time.time(), "exact": True, "kind": "volume"})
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


def notice_text(items: list[dict], me: str, names: Optional[dict] = None, attempt: int = 1) -> str:
    lines = [NOTICE_TITLE, ""]
    if attempt > 1:
        lines += [f"You have not decided these yet (request {attempt}). You cannot finish until every item below "
                  "is deleted, kept with a reason, or handed to the user with a reason. Do that now, with tool "
                  "calls, before any other text.", ""]
    lines += [
             "Before you report done, decide each item below:",
             "- delete it (rm -rf <path>; paths this chat created need no approval),",
             "- keep it: leftovers(action=\"keep\", paths=[...], reason=\"one line why\"),",
             "- or, when only the user can judge it, leftovers(action=\"hand_over\", paths=[...], reason=\"...\"): it is "
             "kept and listed on the user's Leftovers page; nobody is asked in the chat.",
             "Keep what is the work product (files the user asked for, repos, commits). Delete scratch, "
             "worktrees and build output you no longer need. Then give your final answer again.", ""]
    for e in items[:MAX_NOTICE_ITEMS]:
        by = e.get("by") or "?"
        name = (names or {}).get(by) or ""
        who = "" if by == me else f", by {name[:60] + ('…' if len(name) > 60 else '') if name else 'a subagent'}"
        what = e.get("tool") or "?"
        if what == "terminal" and e.get("command"):
            what = (e["command"].split("\n", 1)[0])[:60]
        d = e.get("decision") if isinstance(e.get("decision"), dict) else None
        if d and temporary_reason(d.get("reason")):
            what += f'; you kept it "{d.get("reason")}", which is not a decision now that you are done'
        lines.append(f"- {e['path']}{'/' if e.get('dir') else ''} ({human_size(e.get('size') or 0)}, "
                     f"{_age(e.get('time'))} ago{who}; {what})")
    if len(items) > MAX_NOTICE_ITEMS:
        lines.append(f"- and {len(items) - MAX_NOTICE_ITEMS} more: leftovers(action=\"list\")")
    return "\n".join(lines)


def leftovers_tool(action: str = "list", paths: Optional[list] = None, reason: str = "", agent: Any = None) -> str:
    agent = agent if agent is not None else current_agent()
    key = chat_key(agent)
    if not key:
        return json.dumps({"ok": False, "error": "no chat to read"})
    action = (action or "list").strip().lower()
    if action == "list":
        data = load(key)
        rows = [{k: e.get(k) for k in ("path", "by", "tool", "size", "dir", "exists", "decision")}
                for e in data["entries"] if e.get("exists", True)]
        rows.sort(key=lambda r: -(r.get("size") or 0))
        return json.dumps({"ok": True, "chat": key, "count": len(rows), "entries": rows[:200]}, ensure_ascii=False)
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
        "List and decide the files this chat's agents created. They come from write_file, patch, and new "
        "paths a terminal command made under ~/.cache, ~/Projects, $HOME or the chat's folder. Before you "
        "report done, delete "
        "what you no longer need (rm -rf; this chat's own paths need no approval), and decide the rest: keep "
        "(the work product; give a one-line reason) or hand_over (kept for the user to look at on their Leftovers page "
        "when they want; nothing is shown in the chat; say what it is). "
        "Actions: list, keep, hand_over."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["list", "keep", "hand_over"]},
            "paths": {"type": "array", "items": {"type": "string"}, "description": "For keep and hand_over."},
            "reason": {"type": "string", "description": "For keep and hand_over: one line."},
        },
        "required": ["action"],
    },
}

from tools.registry import registry  # noqa: E402

registry.register(
    name="leftovers", toolset="file", schema=LEFTOVERS_SCHEMA,
    handler=lambda args, **kw: leftovers_tool(action=args.get("action", "list"), paths=args.get("paths"),
                                              reason=args.get("reason") or ""),
    emoji="🧹")

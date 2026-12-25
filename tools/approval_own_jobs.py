"""The agent's own jobs, for the provenance review (smart approval).

A kill, stop, steer or stdin write that targets a background process or a subagent this agent, or one of its own
subagents, started in this session is the agent managing its own work. The harness checks that itself: from the
process registry (the owner of each process, including processes a subagent handed off or left to this agent) and
from its own records in the agent's transcript (the ``session_id`` and ``pid`` a ``terminal(background=true)``
call returned, the subagent ids and handed-off processes a ``delegate_task`` call returned). Such a call runs
without a card. Anything the harness cannot tie to the session tree is reviewed as before, and the review is told
that the target is not one of the agent's jobs.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("tools.approval")

PROCESS_ACTIONS = frozenset({"kill", "write", "submit", "close", "handoff"})
SUBAGENT_ACTIONS = frozenset({"stop", "steer"})
_MIN_PREFIX = 4
_KILL_SIGNAL = re.compile(r"^-(?:\d+|[A-Z][A-Z0-9+-]*|SIG[A-Z0-9+-]+)$", re.IGNORECASE)
_SHELL_META = re.compile(r"[<>`]|\$\(|\$\{|&\s*$|\|&|<<")
_HARMLESS_REDIRECT = re.compile(r"(?:\d*>&\d|(?:\d+|&)?>>?\s*/dev/null(?![\w/.-]))")


@dataclass
class JobTable:
    """What the session tree started: process ids with their PIDs and commands, and subagent ids."""
    processes: dict = field(default_factory=dict)   # proc id -> {"pid": int | None, "command": str}
    subagents: set = field(default_factory=set)
    started_pids: set = field(default_factory=set)   # PIDs the session's own commands printed (``echo $!``)
    made_dirs: dict = field(default_factory=dict)    # created dir -> True when the command proves it was new
    owned_roots: dict = field(default_factory=dict)  # folder the user gave this lane (ledger) -> ledger id
    made_files: dict = field(default_factory=dict)   # file the tree wrote (write_file, a heredoc) -> True
    env: dict = field(default_factory=dict)          # variables the session's own commands exported
    traced: set = field(default_factory=set)         # own paths a device's trace proved (tools/created_paths/)
    remote_files: dict = field(default_factory=dict)  # "host:path" an own scp/rsync made (approval_own_remote.py)
    remote_dirs: dict = field(default_factory=dict)   # "host:dir" an own ``ssh host 'mkdir DIR'`` made

    def pids(self) -> dict:
        """PID -> process id, for the processes whose PID the harness recorded."""
        return {p["pid"]: proc for proc, p in self.processes.items() if isinstance(p.get("pid"), int) and p["pid"] > 1}

    def own_pids(self, kids: dict | None = None) -> dict:
        """PID -> {"id", "command"} for every recorded PID and every descendant of one. ``kids`` is the process
        tree of the machine the command runs on (PID -> child PIDs); without it this host's /proc is read."""
        out = {pid: {"id": proc, "command": self.processes[proc].get("command", "")[:200]}
               for pid, proc in self.pids().items()}
        out.update({pid: {"id": "echo $!", "command": ""} for pid in self.started_pids if pid > 1 and pid not in out})
        if out:
            kids = _proc_children() if kids is None else kids
            todo = [pid for pid in out if not self.processes.get(out[pid]["id"], {}).get("exited")]
            while todo:
                parent = todo.pop()
                for child in kids.get(parent, ()):
                    if child > 1 and child not in out:
                        out[child] = {"id": f"child of {parent}", "command": ""}
                        todo.append(child)
        return out


def _proc_children() -> dict:
    """PID -> child PIDs of every live process (from /proc)."""
    kids: dict = {}
    try:
        names = os.listdir("/proc")
    except OSError:
        return kids
    for name in names:
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", "rb") as fh:
                data = fh.read().decode("utf-8", "replace")
            ppid = int(data[data.rindex(")") + 2:].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        kids.setdefault(ppid, []).append(int(name))
    return kids


def owner_ids(agent) -> set[str]:
    """The process owner ids of this agent: its task ids (every turn's) and its session id."""
    ids = {str(x) for x in (getattr(agent, "_process_owner_task_ids", None) or ()) if x}
    for attr in ("_current_task_id", "session_id", "_subagent_id"):
        value = getattr(agent, attr, None)
        if isinstance(value, str) and value:
            ids.add(value)
    return ids


def _descendant_owners(agent) -> tuple[set[str], set[str]]:
    """Owner ids and subagent ids of the live subagents below ``agent`` in the spawn tree."""
    owners: set[str] = set()
    subagents: set[str] = set()
    try:
        from tools.delegate_tool_registry import _active_subagents, _active_subagents_lock, _owns_subagent_record
        with _active_subagents_lock:
            records = list(_active_subagents.values())
        memo: dict[str, str] = {}
        for record in records:
            if not _owns_subagent_record(record, agent, memo):
                continue
            sid = record.get("subagent_id")
            if sid:
                subagents.add(str(sid))
                owners.add(str(sid))
            child = record.get("agent")
            if child is not None:
                owners |= owner_ids(child)
    except Exception as exc:
        logger.debug("own jobs: subagent registry unreadable: %s", exc)
    return owners, subagents


def _registry_processes(owners: set[str]) -> dict:
    out: dict = {}
    if not owners:
        return out
    try:
        from tools.process_registry import process_registry as reg
        with reg._lock:
            sessions = list(reg._running.values()) + list(reg._finished.values())
        for s in sessions:
            if str(getattr(s, "owner_task_id", "") or "") in owners:
                out[s.id] = {"pid": getattr(s, "pid", None), "command": str(getattr(s, "command", "") or ""),
                             "exited": bool(getattr(s, "exited", False))}
    except Exception as exc:
        logger.debug("own jobs: process registry unreadable: %s", exc)
    return out


def _json(content: Any):
    if isinstance(content, (dict, list)):
        return content
    if not isinstance(content, str):
        return None
    try:
        return json.loads(content)
    except Exception:
        return None


def _collect_key(value: Any, key: str, out: list, depth: int = 0) -> None:
    if depth > 6:
        return
    if isinstance(value, dict):
        for k, v in value.items():
            if k == key and isinstance(v, str) and v:
                out.append(v)
            else:
                _collect_key(v, key, out, depth + 1)
    elif isinstance(value, list):
        for v in value[:200]:
            _collect_key(v, key, out, depth + 1)


def _lists_under(value: Any, key: str, depth: int = 0) -> list:
    """The items of every list stored under ``key`` in a parsed result (each child's entry has its own)."""
    out: list = []
    if depth > 6:
        return out
    if isinstance(value, dict):
        for k, v in value.items():
            if k == key and isinstance(v, list):
                out.extend(v[:50])
            else:
                out.extend(_lists_under(v, key, depth + 1))
    elif isinstance(value, list):
        for v in value[:200]:
            out.extend(_lists_under(v, key, depth + 1))
    return out


def _transcript_jobs(messages: list | None, table: JobTable) -> None:
    """The harness's own records in the transcript: what a background ``terminal`` call and a ``delegate_task``
    call returned. Only top-level result fields count, never command output."""
    from tools.approval_automode import _call_parts, _parse_args
    msgs = [m for m in (messages or []) if isinstance(m, dict)]
    results = {m.get("tool_call_id"): m.get("content") for m in msgs if m.get("role") == "tool"}
    for message in msgs:
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            cid, name, raw = _call_parts(call)
            if cid not in results:
                continue
            args = _parse_args(raw)
            value = _json(results[cid])
            if not isinstance(value, dict):
                continue
            if name == "terminal" and not args.get("background"):
                _record_command(args, value, table)
            elif name == "write_file":
                _record_write(args, value, table)
            if name == "terminal" and args.get("background"):
                sid = value.get("session_id")
                if isinstance(sid, str) and sid.startswith("proc_"):
                    pid = value.get("pid")
                    table.processes.setdefault(sid, {"pid": pid if isinstance(pid, int) else None,
                                                     "command": str(args.get("command") or "")})
            elif name == "delegate_task":
                ids: list = []
                _collect_key(value, "subagent_id", ids)
                table.subagents.update(ids)
                for handed in _lists_under(value, "handed_off_processes"):
                    if isinstance(handed, dict) and isinstance(handed.get("session_id"), str):
                        table.processes.setdefault(handed["session_id"], {"pid": None,
                                                                          "command": str(handed.get("command") or "")})


_LEDGERS: OrderedDict[str, JobTable] = OrderedDict()
_LEDGER_LOCK = threading.Lock()
_MAX_LEDGERS, _MAX_ENTRIES = 64, 4000


def _tree_key(agent) -> str:
    for attr in ("_approval_review_root_session", "session_id"):
        value = getattr(agent, attr, None)
        if isinstance(value, str) and value:
            return value
    return ""


def _owner_key(agent) -> str:
    for attr in ("_current_task_id", "session_id"):
        value = getattr(agent, attr, None)
        if isinstance(value, str) and value:
            return value
    return ""


def plan_new_dirs(agent, args: dict) -> list[str]:
    """Before a foreground ``terminal`` call runs: the directories its ``mkdir`` steps would make that do not
    exist yet, each missing component of a ``mkdir -p`` path on its own. A directory that already exists is
    never the agent's own, so it is never in the list."""
    if not isinstance(args, dict) or args.get("background"):
        return []
    key = _tree_key(agent) if agent is not None else ""
    with _LEDGER_LOCK:
        env = dict((_LEDGERS[key].env.get(_owner_key(agent)) or {}) if key in _LEDGERS else {})
    planned: list[str] = []
    try:
        _record_command(args, {"exit_code": 0}, JobTable(env=env), planned)
    except Exception:
        return []
    missing: list[str] = []
    for path in planned:
        path = os.path.normpath(path)
        while path not in ("/", "") and not os.path.lexists(path):
            if path not in missing:
                missing.append(path)
            path = os.path.dirname(path)
    return missing


def created_dirs(planned: list[str]) -> list[str]:
    """The planned directories that exist now, so the command made them."""
    return [p for p in planned if os.path.isdir(p) and not os.path.islink(p)]


def record_tree(agent, args: dict, raw_result: Any, tool: str = "terminal") -> None:
    """Called after a ``terminal`` or ``write_file`` call ran: what it proved (PIDs, directories made, files
    written) goes into the ledger of the chat's whole delegation tree, so the parent sees what a subagent made
    and the reverse."""
    key = _tree_key(agent) if agent is not None else ""
    value = _json(raw_result)
    if not key or not isinstance(args, dict) or not isinstance(value, dict):
        return
    owner = _owner_key(agent)
    with _LEDGER_LOCK:
        ledger = _LEDGERS.pop(key, None) or JobTable()
        _LEDGERS[key] = ledger
        while len(_LEDGERS) > _MAX_LEDGERS:
            _LEDGERS.popitem(last=False)
        scratch = JobTable(env=dict(ledger.env.get(owner) or {}))
        if tool == "write_file":
            _record_write(args, value, scratch)
        elif args.get("background"):
            pid = value.get("pid")
            if isinstance(pid, int) and pid > 1:
                scratch.started_pids.add(pid)
        else:
            _record_command(args, value, scratch)
        if len(ledger.made_dirs) < _MAX_ENTRIES:
            for path, provable in scratch.made_dirs.items():
                ledger.made_dirs[path] = ledger.made_dirs.get(path, False) or provable
        if len(ledger.started_pids) < _MAX_ENTRIES:
            ledger.started_pids |= scratch.started_pids
        if len(ledger.made_files) < _MAX_ENTRIES:
            ledger.made_files.update(scratch.made_files)
        if len(ledger.remote_files) + len(ledger.remote_dirs) < _MAX_ENTRIES:
            ledger.remote_files.update(scratch.remote_files)
            ledger.remote_dirs.update(scratch.remote_dirs)
        if tool != "write_file":
            ledger.env[owner] = scratch.env


def _merge_ledger(table: JobTable, agent) -> None:
    key = _tree_key(agent) if agent is not None else ""
    with _LEDGER_LOCK:
        ledger = _LEDGERS.get(key)
        if ledger is None:
            return
        table.started_pids |= ledger.started_pids
        home = table.env.get("HOME")
        for path, provable in ledger.made_dirs.items():
            table.made_dirs[path] = table.made_dirs.get(path, False) or provable
        table.made_files.update(ledger.made_files)
        table.remote_files.update(ledger.remote_files)
        table.remote_dirs.update(ledger.remote_dirs)
        env = ledger.env.get(_owner_key(agent)) or {}
    for k, v in env.items():
        table.env.setdefault(k, v)
    if home:
        table.env["HOME"] = home


def _device_home(agent) -> str:
    try:
        from tools import created_paths
        return created_paths.device_home(agent)
    except Exception as exc:
        logger.debug("own jobs: no device home: %s", exc)
        return ""


def _merge_owned_roots(table: JobTable, agent) -> None:
    """The folders the user's own decision-ledger words gave this lane (tools/approval_standing.py): every path
    strictly inside one is the tree's own."""
    try:
        from tools import approval_standing
        stmts = approval_standing.chat_statements(approval_standing.chat_messages_of(agent))
        if stmts:
            table.owned_roots.update(approval_standing.owned_roots(stmts, _base_env(table).get("HOME") or ""))
    except Exception as exc:
        logger.debug("own jobs: owned roots unreadable: %s", exc)


def _merge_created(table: JobTable, agent) -> None:
    """The paths the chat's agents created and that are not known to be gone (tools/created_paths/): any of
    them, or anything inside one, is the tree's own to delete; a traced one also with ``sudo rm``."""
    try:
        from tools import created_paths
        for path, is_dir in created_paths.own_paths(agent).items():
            table.made_dirs[path] = True
            if not is_dir:
                table.made_files[path] = True
        table.traced |= created_paths.own_traced(agent)
    except Exception as exc:
        logger.debug("own jobs: created paths unreadable: %s", exc)


def _ledger_proven(paths: list[str], agent) -> list[str]:
    """The ``paths`` that lie in or are a path the chat's created-paths record holds as made by one of its own agents."""
    try:
        from tools import created_paths
        held = created_paths.own_paths(agent)
    except Exception as exc:
        logger.debug("own jobs: created paths unreadable: %s", exc)
        return []
    return [t for t in paths if any(t == p or t.startswith(p.rstrip("/") + "/") for p in held)]


def job_table(agent, messages: list | None, root: bool = False) -> JobTable:
    """The session tree's process table: this agent's processes and its live subagents' (registry), plus the
    harness records in its own transcript. With ``root`` the root chat's transcript counts too, so the
    processes of finished sibling lanes the root dispatched do."""
    table = JobTable()
    if agent is not None:
        home = _device_home(agent)
        if home:
            # ``~`` and $HOME in the agent's commands are the backend's, not this process's (a gateway runs
            # with its own HOME): every expansion below uses it.
            table.env["HOME"] = home
        owners = owner_ids(agent)
        child_owners, child_ids = _descendant_owners(agent)
        table.processes.update(_registry_processes(owners | child_owners))
        table.subagents |= child_ids
    if root and agent is not None:
        try:
            from tools import approval_automode
            root_messages = approval_automode.root_messages_of(agent)
            if isinstance(root_messages, list):
                _transcript_jobs(root_messages, table)
        except Exception as exc:
            logger.debug("own jobs: root transcript unreadable: %s", exc)
    _transcript_jobs(messages, table)
    if agent is not None:
        _merge_ledger(table, agent)
        _merge_created(table, agent)
        _merge_owned_roots(table, agent)
    if agent is not None and table.subagents:
        for proc, info in _registry_processes(set(table.subagents)).items():
            table.processes.setdefault(proc, info)
    return table


_ASSIGN = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", re.DOTALL)


def _lex(command: str) -> list[tuple[str, list[str]]] | None:
    """``[(operator before, words)]`` of a shell command, split on ``; && || |``; None when it cannot be split."""
    try:
        lexer = shlex.shlex(_HARMLESS_REDIRECT.sub(" ", command).replace("\n", " ; "), posix=True, punctuation_chars="|&;")
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return None
    out: list[tuple[str, list[str]]] = []
    op, seg = ";", []
    for tok in tokens + [";"]:
        if tok and set(tok) <= set("|&;"):
            if seg:
                out.append((op, seg))
            op, seg = tok, []
        else:
            seg.append(tok)
    return out


def _expand(word: str, env: dict, cwd: str | None) -> str | None:
    """An absolute, normalized path for ``word`` ($VAR, ${VAR} and ~ from ``env``), or None when unknown."""
    if word == "~" or word.startswith("~/"):
        home = env.get("HOME")
        if not home:
            return None
        word = home + word[1:]
    elif word.startswith("~"):
        return None
    missing = []

    def sub(m):
        value = env.get(m.group(1) or m.group(2))
        if value is None:
            missing.append(1)
            return ""
        return value

    word = re.sub(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))", sub, word)
    if missing or "$" in word or "`" in word:
        return None
    if not os.path.isabs(word):
        if not cwd:
            return None
        word = os.path.join(cwd, word)
    return os.path.normpath(word)


def _base_env(table: JobTable | None = None) -> dict:
    env = {k: os.environ[k] for k in ("HOME", "TMPDIR") if os.environ.get(k)}
    if table is not None:
        env.update(table.env)
    return env


_HEREDOC = re.compile(r"<<(-?)[ \t]*(['\"]?)([A-Za-z_][\w.-]*)\2")
_HEREDOC_TARGET = re.compile(r"(?:^|[;&|(]|\s)(?:cat\b[^;&|\n]*?>>?[ \t]*|tee(?:[ \t]+-a)?[ \t]+)([^\s;&|<>]+)")


def _strip_heredocs(command: str) -> tuple[str, list[str]]:
    """``command`` without its heredoc bodies (file content, never commands that ran), and the files the heredocs
    were written to with ``cat > f <<EOF`` or ``tee f <<EOF``."""
    lines = command.split("\n")
    out: list[str] = []
    targets: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        found = list(_HEREDOC.finditer(line))
        out.append(_HEREDOC.sub(" ", line) if found else line)
        i += 1
        for m in found:
            target = _HEREDOC_TARGET.search(line)
            if target:
                targets.append(target.group(1).strip("'\""))
            while i < len(lines) and (lines[i].lstrip("\t") if m.group(1) else lines[i]) != m.group(3):
                i += 1
            i += 1
    return "\n".join(out), targets


def _write_target(prog: str, words: list[str]) -> str | None:
    if prog == "tee":
        rest = [w for w in words if not w.startswith("-")]
        return rest[0] if len(rest) == 1 else None
    for i, w in enumerate(words):
        if w in (">", ">>") and i + 1 < len(words):
            return words[i + 1]
        if w.startswith(">") and w.lstrip(">"):
            return w.lstrip(">")
    return None


def _record_write(args: dict, result: dict, table: JobTable) -> None:
    """A ``write_file`` call that succeeded: the file is the tree's own."""
    path = args.get("path")
    if not isinstance(path, str) or not path.strip() or result.get("error") or "bytes_written" not in result:
        return
    full = _expand(path.strip(), _base_env(table), None)
    if full:
        table.made_files[full] = True


def _record_command(args: dict, result: dict, table: JobTable, planned: list | None = None) -> None:
    """What a finished foreground ``terminal`` call proves: the PID ``echo $!`` printed, the directories
    ``mkdir`` and ``mktemp -d`` made. Only a call that exited 0 counts, and never a step after ``||``."""
    command = str(args.get("command") or "")
    if result.get("exit_code") != 0 or not command.strip():
        return
    created = result.get("created_dirs")
    if isinstance(created, list):
        for made in created[:200]:
            if isinstance(made, str) and os.path.isabs(made):
                table.made_dirs[made] = True
    output = str(result.get("output") or "")
    lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
    if "$!" in command and lines and all(ln.isdigit() for ln in lines):
        table.started_pids.update(int(ln) for ln in lines if int(ln) > 1)
    command, written = _strip_heredocs(command)
    try:
        from tools import approval_own_remote as remote
        remote.record(command, _base_env(table), table.remote_files, table.remote_dirs)
    except Exception as exc:
        logger.debug("own jobs: remote copies unreadable: %s", exc)
    segs = _lex(command)
    if segs is None:
        return
    workdir = args.get("workdir")
    cwd = workdir if isinstance(workdir, str) and os.path.isabs(workdir) else None
    env = _base_env(table)
    if len(segs) == 1 and os.path.basename(segs[0][1][0]) == "mktemp" and "-d" in segs[0][1] and len(lines) == 1:
        made = _expand(lines[0], env, None) if os.path.isabs(lines[0]) else None
        if made:
            table.made_dirs[made] = True
        return
    for op, seg in segs:
        if op == "||":
            continue
        local = dict(env)
        words = list(seg)
        exported = bool(words) and words[0] == "export"
        if exported:
            words = words[1:]
        assigned = []
        while words and _ASSIGN.match(words[0]):
            name, value = _ASSIGN.match(words[0]).groups()
            assigned.append((name, _expand(value, env, None) if value.startswith(("~", "$", "/")) else value))
            words = words[1:]
        if not words or exported:
            for name, value in assigned:
                if value is None:
                    env.pop(name, None)
                else:
                    env[name] = value
            continue
        local.update({n: v for n, v in assigned if v is not None})
        prog = os.path.basename(words[0])
        if prog == "cd" and len(words) == 2:
            cwd = _expand(words[1], local, cwd)
        elif prog in ("cat", "tee") and written:
            target = _write_target(prog, words[1:])
            made = _expand(target, local, cwd) if target in written else None
            if made:
                table.made_files[made] = True
        elif prog == "mkdir":
            parents, skip = False, False
            paths = []
            for w in words[1:]:
                if skip:
                    skip = False
                elif w in ("-m", "--mode"):
                    skip = True
                elif w.startswith("-"):
                    parents = parents or w == "--parents" or (not w.startswith("--") and "p" in w)
                else:
                    paths.append(w)
            for w in paths:
                made = _expand(w, local, cwd)
                if not made:
                    continue
                if planned is not None:
                    planned.append(made)
                elif not parents:
                    table.made_dirs[made] = True
    table.env.update(env)


def _resolve_process(ref: str, table: JobTable) -> str | None:
    """The table's process id that ``ref`` (full id or unique prefix, with or without ``proc_``) names. When the
    registry resolves ``ref`` it decides, so a prefix that the tool would resolve to another process never counts."""
    ref = ref.strip()
    if not ref:
        return None
    try:
        from tools.process_registry import process_registry as reg
        session = reg.get(ref)
        if session is not None:
            return session.id if session.id in table.processes else None
    except Exception:
        pass
    full = ref if ref.startswith("proc_") else f"proc_{ref}"
    if full in table.processes:
        return full
    if len(full) - len("proc_") < _MIN_PREFIX:
        return None
    hits = [p for p in table.processes if p.startswith(full)]
    return hits[0] if len(hits) == 1 else None


def _kill_args(words: list[str]) -> list[int] | None:
    """The PIDs one ``kill`` names (signal options first), or None for a list call, a name or PID 0, 1, -1."""
    pids: list[int] = []
    ended, i = False, 0
    while i < len(words):
        w = words[i]
        if not ended:
            if w == "--":
                ended, i = True, i + 1
                continue
            if w in ("-s", "-n", "--signal"):
                i += 2
                continue
            if w.startswith("--") or w in ("-l", "-L"):
                return None
            if not pids and _KILL_SIGNAL.match(w):
                i += 1
                continue
        if not re.fullmatch(r"-?\d+", w) or abs(int(w)) <= 1:
            return None
        pids.append(abs(int(w)))
        i += 1
    return pids or None


def kill_pids(command: str) -> list[int] | None:
    """The PIDs of a command made only of ``kill`` calls with numeric PIDs (plus harmless read-only steps and a
    short ``sleep``), or None. ``kill -- -PGID`` names a process group by its leader."""
    from tools.approval_automode import is_read_only_command
    if not isinstance(command, str) or not command.strip() or "\n" in command.strip():
        return None
    text = _HARMLESS_REDIRECT.sub(" ", command)
    if _SHELL_META.search(text):
        return None
    try:
        lexer = shlex.shlex(text, posix=True, punctuation_chars="|&;")
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return None
    segments: list[list[str]] = []
    seg: list[str] = []
    for tok in tokens + [";"]:
        if tok and set(tok) <= set("|&;"):
            if tok not in (";", "&&", "||"):
                return None
            if seg:
                segments.append(seg)
            seg = []
        else:
            seg.append(tok)
    pids: list[int] = []
    for seg in segments:
        if seg[:2] == ["sudo", "-n"]:
            seg = seg[2:]
        if not seg:
            return None
        prog = os.path.basename(seg[0])
        if prog == "kill":
            found = _kill_args(seg[1:])
            if not found:
                return None
            pids.extend(found)
        elif prog == "sleep" and len(seg) == 2 and re.fullmatch(r"\d+(?:\.\d+)?", seg[1]) and float(seg[1]) <= 10 or prog in ("true", ":") or is_read_only_command(shlex.join(seg)):
            continue
        else:
            return None
    return pids or None


_GDB_EX = re.compile(r"(?:bt|backtrace|where)(?: full| \d+)?|thread apply all (?:bt|backtrace)(?: full)?|"
                     r"info [a-z]+(?: [a-z]+)?|detach|quit|set (?:pagination|confirm|width|height) \S+|"
                     r"thread \d+|frame \d+")
_DEBUG_VALUE_OPTS = {
    "perf": {"-o", "--output", "-e", "--event", "-F", "--freq", "-c", "--count", "-m", "--mmap-pages", "-p", "--pid",
             "-t", "--tid", "-C", "--cpu", "--call-graph", "-r", "--realtime", "-I", "--interval-print", "-D"},
    "strace": {"-o", "--output", "-e", "--trace", "-s", "--string-limit", "-p", "-P", "--trace-path", "-S", "-O"},
}


def _writes_only_home(path: str) -> bool:
    if path == "/dev/null":
        return True
    home = _base_env().get("HOME")
    full = _expand(path, _base_env(), None)
    return bool(home and full and full.startswith(home.rstrip("/") + "/"))


def _debug_pids(command: str) -> list[int] | None:
    """The PIDs of ``[timeout N] sudo -n gdb|perf|strace -p <pid>`` (attach only, no scripts, no program to
    run, output only to /dev/null or under $HOME), optionally piped into read-only filters, else None."""
    from tools.approval_automode import is_read_only_command
    if not isinstance(command, str) or not command.strip() or _SHELL_META.search(_HARMLESS_REDIRECT.sub(" ", command)):
        return None
    segs = _lex(command)
    if not segs:
        return None
    pids: list[int] = []
    for i, (op, seg) in enumerate(segs):
        if i and op == "|":
            if not is_read_only_command(shlex.join(seg)):
                return None
            continue
        words = list(seg)
        if words[0] == "timeout" and len(words) > 2 and re.fullmatch(r"\d+[smh]?", words[1]):
            words = words[2:]
        if words[:2] != ["sudo", "-n"] or len(words) < 3:
            if len(seg) and (os.path.basename(seg[0]) in ("true", ":") or is_read_only_command(shlex.join(seg))):
                continue
            return None
        words = words[2:]
        prog = os.path.basename(words[0])
        found = _tool_pids(prog, words[1:])
        if not found:
            return None
        pids.extend(found)
    return pids or None


def _tool_pids(prog: str, args: list[str]) -> list[int] | None:
    pids: list[int] = []
    if prog == "gdb":
        i = 0
        while i < len(args):
            w = args[i]
            if w in ("-batch", "--batch", "-q", "-quiet", "--quiet", "-nx", "--nx", "-n"):
                i += 1
            elif w in ("-p", "--pid") and i + 1 < len(args) and args[i + 1].isdigit():
                pids.append(int(args[i + 1]))
                i += 2
            elif w in ("-ex", "--eval-command", "-eval-command") and i + 1 < len(args) and _GDB_EX.fullmatch(args[i + 1].strip()):
                i += 2
            else:
                return None
        return pids or None
    if prog == "perf":
        if not args or args[0] not in ("record", "stat", "top", "trace"):
            return None
        rest = args[1:]
    elif prog in ("strace", "ltrace"):
        rest = args
        prog = "strace"
    else:
        return None
    values = _DEBUG_VALUE_OPTS[prog if prog in _DEBUG_VALUE_OPTS else "strace"]
    i = 0
    while i < len(rest):
        w = rest[i]
        if "inject" in w or "fault" in w or w == "--":
            return None
        if not w.startswith("-"):
            return None
        if w in ("-p", "--pid"):
            if i + 1 >= len(rest) or not re.fullmatch(r"\d+(?:,\d+)*", rest[i + 1]):
                return None
            pids.extend(int(x) for x in rest[i + 1].split(","))
            i += 2
        elif w in values:
            if i + 1 >= len(rest) or "inject" in rest[i + 1] or "fault" in rest[i + 1]:
                return None
            if w in ("-o", "--output") and not _writes_only_home(rest[i + 1]):
                return None
            i += 2
        else:
            i += 1
    return pids or None


def _rm_targets(command: str, table: JobTable, workdir, sudo: set | None = None) -> list[str] | None:
    """The absolute paths of a command made only of ``rm -r[f]`` (no globs) and harmless steps, else None. An
    ``rm`` behind a bare ``sudo`` or ``sudo -n`` counts too; its paths are added to ``sudo``."""
    from tools.approval_automode import is_read_only_command
    if not isinstance(command, str) or not command.strip() or _SHELL_META.search(_HARMLESS_REDIRECT.sub(" ", command)):
        return None
    segs = _lex(command)
    if not segs:
        return None
    env = _base_env(table)
    cwd = workdir if isinstance(workdir, str) and os.path.isabs(workdir) else None
    out: list[str] = []
    after_cd = False
    for op, seg in segs:
        if op == "|":
            return None
        words = list(seg)
        as_root = False
        if words[0] == "sudo":
            words = words[2:] if words[1:2] == ["-n"] else words[1:]
            as_root = True
            if not words or os.path.basename(words[0]) != "rm":
                return None
        if after_cd and op != "&&":
            return None  # a failed cd would leave the rm in another folder
        after_cd = words[0] == "cd"
        if after_cd:
            if len(words) != 2 or op == "||":
                return None
            cwd = _expand(words[1], env, cwd)
            continue
        if os.path.basename(words[0]) != "rm":
            if os.path.basename(words[0]) in ("true", ":") or is_read_only_command(shlex.join(words)):
                continue
            return None
        paths = _rm_paths(words, env, cwd)
        if paths is None:
            return None
        for path in paths:
            out.append(path)
            if as_root and sudo is not None:
                sudo.add(path)
    return out or None


def _rm_paths(words: list[str], env: dict, cwd: str | None) -> list[str] | None:
    """The absolute paths of one ``rm -r[f] <path...>`` (no globs, no unknown options), else None."""
    recursive, ended, paths = False, False, []
    for w in words[1:]:
        if not ended and w == "--":
            ended = True
        elif not ended and w.startswith("--"):
            if w == "--recursive":
                recursive = True
            elif w not in ("--force", "--verbose", "--dir"):
                return None
        elif not ended and w.startswith("-") and len(w) > 1:
            if not re.fullmatch(r"-[rRfvd]+", w):
                return None
            recursive = recursive or bool(set(w) & set("rR"))
        else:
            paths.append(w)
    if not recursive or not paths:
        return None
    out = []
    for w in paths:
        if any(c in w for c in "*?[{"):
            return None
        path = _expand(w, env, cwd)
        if path is None:
            return None
        out.append(path)
    return out


# --- systemd user units ----------------------------------------------------------------------------------------
# ``systemctl --user stop <unit>`` of a unit a ``systemd-run`` of this chat made: the device adopts the unit's
# cgroup for the talaria command that ran systemd-run and reports that command's owner for every process in it
# (``process_owners``), so the unit's processes prove it, never the unit's name or the command text.

_UNIT_NAME = re.compile(r"[A-Za-z0-9:_.@-]+")
_UNIT_TYPES = (".service", ".scope", ".socket", ".timer", ".path", ".mount", ".automount", ".swap", ".target",
               ".slice", ".device")
_UNIT_VERBS = frozenset({"stop", "kill", "restart", "try-restart", "reset-failed"})
_UNIT_FLAGS = frozenset({"--user", "--no-block", "-q", "--quiet", "--no-ask-password"})
_SIGNAL_VALUE = re.compile(r"(?:SIG)?[A-Z0-9+]+|\d+", re.IGNORECASE)
MAX_UNIT_PIDS = 64
_NOT_OURS = object()


def _unit_stops(words: list[str]):
    """The units one ``systemctl --user stop|kill|restart|try-restart|reset-failed <unit...>`` names (``.service``
    added when the name has no type); None when ``words`` is no such call (another verb: maybe read-only);
    ``_NOT_OURS`` for a stop that is not the chat's to prove (no ``--user``, an unknown option, a bad name)."""
    if not words or os.path.basename(words[0]) != "systemctl":
        return None
    flags, values, positional, ended, i = set(), {}, [], False, 1
    while i < len(words):
        w = words[i]
        if not ended and w == "--":
            ended = True
        elif not ended and w in ("-s", "--signal", "--kill-whom", "--kill-who") and i + 1 < len(words):
            values[w.lstrip("-")[:1] if w in ("-s", "--signal") else "k"] = words[i + 1]
            i += 1
        elif not ended and w.startswith(("--signal=", "--kill-whom=", "--kill-who=")):
            key, _, value = w.partition("=")
            values["s" if key == "--signal" else "k"] = value
        elif not ended and w.startswith("-"):
            flags.add(w)
        else:
            positional.append(w)
        i += 1
    if not positional or positional[0] not in _UNIT_VERBS:
        return None
    if "--user" not in flags or not flags <= _UNIT_FLAGS:
        return _NOT_OURS
    if "s" in values and not _SIGNAL_VALUE.fullmatch(values["s"]):
        return _NOT_OURS
    if "k" in values and values["k"] not in ("main", "control", "all"):
        return _NOT_OURS
    units = []
    for name in positional[1:]:
        if not _UNIT_NAME.fullmatch(name) or name.startswith("-") or name.endswith("@"):
            return _NOT_OURS
        units.append(name if name.endswith(_UNIT_TYPES) else name + ".service")
    return units or _NOT_OURS


_UNIT_READ_VERBS = frozenset({"is-active", "is-failed", "is-enabled", "status", "show"})
_UNIT_READ_FLAGS = frozenset({"--user", "-q", "--quiet", "--no-pager", "--value", "-l", "--full"})


def _unit_read(words: list[str]) -> bool:
    """``systemctl --user is-active|is-failed|is-enabled|status|show <unit...>`` with harmless options only: a
    read-only look at units (the checker's read-only list does not know ``systemctl``)."""
    if not words or os.path.basename(words[0]) != "systemctl":
        return False
    positional, i = [], 1
    while i < len(words):
        w = words[i]
        if w in ("-p", "--property", "-n", "--lines") and i + 1 < len(words):
            i += 1
        elif w.startswith(("--property=", "--lines=")):
            pass
        elif w.startswith("-"):
            if w not in _UNIT_READ_FLAGS:
                return False
        elif not _UNIT_NAME.fullmatch(w):
            return False
        else:
            positional.append(w)
        i += 1
    return "--user" in words and bool(positional) and positional[0] in _UNIT_READ_VERBS


def _unit_probe(unit: str) -> str:
    """A read-only command that prints the PIDs in ``unit``'s cgroup and its child cgroups (none when the unit is
    gone or inactive). The name passed :data:`_UNIT_NAME`, so it holds no quote."""
    q = f"'{unit}'"
    return (f"cg=$(systemctl --user show -p ControlGroup --value -- {q} 2>/dev/null) || exit 0; "
            '[ -n "$cg" ] && [ -d /sys/fs/cgroup"$cg" ] || exit 0; '
            'cat /sys/fs/cgroup"$cg"/cgroup.procs $(find /sys/fs/cgroup"$cg" -mindepth 2 -name cgroup.procs '
            "2>/dev/null) 2>/dev/null; exit 0")


def prove_unit(agent, machine, unit: str) -> tuple[bool, str]:
    """``(own, fact)``: own when the unit has a process and the device proves every one runs in a command, or a
    unit a ``systemd-run`` of a command made, that this chat started. Else the fact that says what is not proven."""
    from tools import approval_own_scopes as scopes
    if machine.local:
        return False, f"{unit}: the device could not report which command it belongs to"
    out = machine.run(_unit_probe(unit))
    if out is None:
        return False, f"{unit}: the device could not report which processes it runs"
    pids = sorted({int(w) for w in out.split() if w.isdigit() and int(w) > 1})
    if not pids:
        return False, f"{unit} has no running process, so nothing proves who started it"
    if len(pids) > MAX_UNIT_PIDS:
        return False, f"{unit} runs more than {MAX_UNIT_PIDS} processes, too many to prove"
    own, why = scopes.prove(agent, machine, pids)
    missing = [p for p in pids if p not in own]
    if not missing:
        return True, ""
    reasons = "; ".join(dict.fromkeys(f"PID {p}: {why[p]}" for p in missing if p in why))
    return False, f"{unit} is not proven to be a unit this chat started ({reasons})"


def _mixed_plan(command: str, table: JobTable, workdir) -> list[tuple] | None:
    """The steps of a command split on ``; && ||`` (a pipe only into a read-only filter) whose every step is
    read-only, a ``systemctl --user`` unit stop, an ``rm -r`` (``sudo``/``sudo -n`` too) or a ``kill`` of PIDs:
    ``[("unit", name) | ("rm", path, as_root) | ("kill", pid)]``; None for any other command."""
    from tools.approval_automode import is_read_only_command
    if not isinstance(command, str) or not command.strip() or _SHELL_META.search(_HARMLESS_REDIRECT.sub(" ", command)):
        return None
    segs = _lex(command)
    if not segs:
        return None
    env = _base_env(table)
    cwd = workdir if isinstance(workdir, str) and os.path.isabs(workdir) else None
    out: list[tuple] = []
    after_cd = False
    for op, seg in segs:
        words = list(seg)
        if op == "|":
            if not is_read_only_command(shlex.join(words)):
                return None
            continue
        if after_cd and op != "&&":
            return None
        after_cd = words[0] == "cd"
        if after_cd:
            if len(words) != 2 or op == "||":
                return None
            cwd = _expand(words[1], env, cwd)
            continue
        units = _unit_stops(words)
        if units is _NOT_OURS:
            return None
        if units is not None:
            out.extend(("unit", u) for u in units)
            continue
        if _unit_read(words):
            continue
        as_root = False
        if words[0] == "sudo":
            words = words[2:] if words[1:2] == ["-n"] else words[1:]
            as_root = True
            if not words or os.path.basename(words[0]) not in ("rm", "kill"):
                return None
        prog = os.path.basename(words[0])
        if prog == "rm":
            paths = _rm_paths(words, env, cwd)
            if paths is None:
                return None
            out.extend(("rm", p, as_root) for p in paths)
        elif prog == "kill":
            pids = _kill_args(words[1:])
            if not pids:
                return None
            out.extend(("kill", p) for p in pids)
        elif prog in ("true", ":") or is_read_only_command(shlex.join(words)):
            continue
        else:
            return None
    return out or None


def _check_mixed(plan: list[tuple], agent, messages) -> JobCheck:
    """Own when every step of ``plan`` is: each unproven target is named in the fact with why."""
    from tools import approval_own_lineage as lineage
    from tools import approval_own_scopes as scopes
    machine = lineage.Machine(agent)
    owned: list[dict] = []
    unproven: list[str] = []
    facts: list[str] = []
    for unit in dict.fromkeys(s[1] for s in plan if s[0] == "unit"):
        ok, why = prove_unit(agent, machine, unit)
        if ok:
            owned.append({"unit": unit})
        else:
            unproven.append(unit)
            facts.append(why)
    rms = [(s[1], s[2]) for s in plan if s[0] == "rm"]
    if rms:
        sudo = {p for p, root in rms if root}

        def own(t: str, table: JobTable) -> bool:
            return _own_traced(t, table) if t in sudo else _own_dir(t, table)

        probe = job_table(agent, messages)
        if not all(own(p, probe) for p, _ in rms):
            probe = job_table(agent, messages, root=True)
        for p, _ in rms:
            if own(p, probe):
                owned.append({"path": p})
            else:
                unproven.append(p)
                facts.append(f"{p} is not a directory this agent or its subagents created in this session"
                             + (" that a trace proved" if p in sudo else ""))
    pids = list(dict.fromkeys(s[1] for s in plan if s[0] == "kill"))
    if pids:
        table = job_table(agent, messages)
        by_pid = table.own_pids(machine.kids())
        if any(p not in by_pid for p in pids):
            by_pid = job_table(agent, messages, root=True).own_pids(machine.kids())
        missing = [p for p in pids if p not in by_pid]
        scoped, why = scopes.prove(agent, machine, missing)
        missing = [p for p in missing if p not in scoped]
        owned.extend({"pid": p} for p in pids if p not in missing)
        if missing:
            unproven.extend(str(p) for p in missing)
            facts.append(scopes.fact(missing, why))
    if not unproven:
        return JobCheck(True, owned)
    return JobCheck(False, fact="; ".join(facts), unproven=unproven)


def _protected(path: str, provable: bool, home: str | None = None) -> bool:
    home = home if home is not None else (_base_env().get("HOME") or "")
    home = os.path.realpath(home) if home else ""
    path = os.path.realpath(path)
    if path == "/" or (home and (path == home or home.startswith(path.rstrip("/") + "/"))):
        return True
    if not provable and os.path.dirname(path) in ("/", home):
        return True
    return os.path.exists(os.path.join(path, ".git"))


def _own_traced(path: str, table: JobTable) -> bool:
    """True when ``path`` is one of the tree's own directories and lies in a path a device's trace proved it
    created: the only paths the tree may delete with ``sudo rm`` without a card."""
    return _own_dir(path, table) and any(path == t or path.startswith(t.rstrip("/") + "/") for t in table.traced)


def _own_dir(path: str, table: JobTable) -> bool:
    """True when ``path`` is a directory this session tree made, or lies inside one."""
    real = os.path.realpath(path)
    home = _base_env(table).get("HOME") or ""
    if _protected(real, True, home):
        return False
    for made, provable in table.made_dirs.items():
        if path != made and not path.startswith(made.rstrip("/") + "/"):
            continue
        real_made = os.path.realpath(made)
        if (real == real_made or real.startswith(real_made + "/")) and not _protected(real_made, provable, home):
            return True
    for root in table.owned_roots:
        real_root = os.path.realpath(root)
        if path.startswith(root.rstrip("/") + "/") and real.startswith(real_root.rstrip("/") + "/"):
            return True
    return False


_SCRIPT_SHELLS = frozenset({"bash", "sh", "zsh", "dash"})


def _script_of(command: str, env: dict, workdir) -> str | None:
    """The script of ``[cd <dir> &&] [bash|sh|zsh|dash [-eux]] <script> [args]`` piped only into read-only
    filters, as an absolute path; None for any other command."""
    from tools.approval_automode import is_read_only_command
    if not isinstance(command, str) or not command.strip() or _SHELL_META.search(_HARMLESS_REDIRECT.sub(" ", command)):
        return None
    segs = _lex(command)
    if not segs:
        return None
    cwd = workdir if isinstance(workdir, str) and os.path.isabs(workdir) else None
    script = None
    for op, seg in segs:
        words = list(seg)
        if script is not None:
            if op != "|" or not is_read_only_command(shlex.join(words)):
                return None
            continue
        if op not in (";", "&&"):
            return None
        if words[0] == "cd" and len(words) == 2:
            cwd = _expand(words[1], env, cwd)
            if cwd is None:
                return None
            continue
        if words[0] in _SCRIPT_SHELLS or (os.path.basename(words[0]) in _SCRIPT_SHELLS
                                          and os.path.dirname(words[0]) in ("/bin", "/usr/bin")):
            i = 1
            while i < len(words) and re.fullmatch(r"-[euxv]+", words[i]):
                i += 1
            if i >= len(words) or words[i].startswith("-"):
                return None
            path = words[i]
        elif "/" in words[0] and os.path.basename(words[0]) not in _SCRIPT_SHELLS:
            path = words[0]
        else:
            return None
        script = _expand(path, env, cwd)
        if script is None:
            return None
    return script


def own_script(command: str, agent=None, messages: list | None = None, workdir=None,
               fetched: list | tuple = ()) -> str | None:
    """The script ``command`` runs when the chat's delegation tree wrote that file itself (write_file, a heredoc;
    any agent of the tree) and the command does nothing else (:func:`_script_of`). A file the session cloned,
    unpacked or downloaded (``fetched``) never counts. Only for when the judge could not answer."""
    probe = job_table(agent, messages)
    script = _script_of(command, _base_env(probe), workdir)
    if script is None:
        return None
    for path in fetched or ():
        if isinstance(path, str) and (script == path or script.startswith(path.rstrip("/") + "/")):
            return None
    if script not in probe.made_files:
        probe = job_table(agent, messages, root=True)
        if script not in probe.made_files:
            return None
    return script


@dataclass
class JobCheck:
    own: bool                      # every target is one of the session tree's jobs
    targets: list = field(default_factory=list)   # [{"id"|"pid": ..., "command": ...}]
    fact: str = ""                 # for the review when not own
    unproven: list = field(default_factory=list)  # the targets not proven own (unit, path, PID), when known


def check(tool_name: str, args: dict, agent=None, messages: list | None = None) -> JobCheck | None:
    """None when the call is not a job control call. Otherwise whether every target is the agent's own job."""
    args = args if isinstance(args, dict) else {}
    action = str(args.get("action") or "").strip().lower()
    if tool_name in ("process_manage", "process") and action in PROCESS_ACTIONS:
        ref = args.get("session_id")
        if not isinstance(ref, str) or not ref.strip():
            return JobCheck(False, fact="the call names no process")
        table = job_table(agent, messages)
        pid = _resolve_process(ref, table)
        if pid:
            return JobCheck(True, [{"id": pid, "command": table.processes[pid].get("command", "")[:200]}])
        return JobCheck(False, fact=f"{ref.strip()} is not a process this agent or its subagents started in this session")
    if tool_name == "delegate_task" and action in SUBAGENT_ACTIONS:
        ref = args.get("subagent_id")
        if not isinstance(ref, str) or not ref.strip():
            return JobCheck(False, fact="the call names no subagent")
        table = job_table(agent, messages)
        if ref.strip() in table.subagents:
            return JobCheck(True, [{"id": ref.strip()}])
        return JobCheck(False, fact=f"{ref.strip()} is not a subagent this agent started in this session")
    if tool_name in ("write_file", "patch"):
        return own_worktree_edit(tool_name, args, agent)
    if tool_name == "terminal" and not args.get("background"):
        command = str(args.get("command") or "")
        pids = kill_pids(command)
        if pids is None:
            pids = _debug_pids(command)
        from tools import approval_own_lineage as lineage
        if pids is not None:
            machine = lineage.Machine(agent)
            table = job_table(agent, messages)
            by_pid = table.own_pids(machine.kids())
            if any(p not in by_pid for p in pids):
                table = job_table(agent, messages, root=True)
                by_pid = table.own_pids(machine.kids())
            missing = [p for p in pids if p not in by_pid]
            from tools import approval_own_scopes as scopes
            scoped, why = scopes.prove(agent, machine, missing)
            missing = [p for p in missing if p not in scoped]
            if not missing:
                return JobCheck(True, [{"pid": p, **by_pid.get(p, {"id": "talaria command of this chat"})} for p in pids])
            return JobCheck(False, fact=scopes.fact(missing, why), unproven=[str(p) for p in missing])
        plan = lineage.kill_plan(command)
        if plan is not None:
            return lineage.check_plan(plan, agent, messages)
        probe = job_table(agent, messages)
        remote_check = _check_remote_rm(command, probe, agent, messages)
        if remote_check is not None:
            return remote_check
        steps = _mixed_plan(command, probe, args.get("workdir"))
        if steps is not None and (any(s[0] == "unit" for s in steps) or len({s[0] for s in steps}) > 1):
            return _check_mixed(steps, agent, messages)
        sudo: set = set()
        targets = _rm_targets(command, probe, args.get("workdir"), sudo)
        if targets is None:
            return _check_deletions(command, args.get("workdir"), agent, messages)

        def own(t: str, table: JobTable) -> bool:
            return _own_traced(t, table) if t in sudo else _own_dir(t, table)

        if not all(own(t, probe) for t in targets):
            probe = job_table(agent, messages, root=True)
        foreign = [t for t in targets if not own(t, probe)]
        if not foreign:
            return JobCheck(True, [{"path": t} for t in targets])
        fact = (", ".join(foreign[:3]) + " is not a directory this agent or its subagents "
                "created in this session" + (" that a trace proved" if set(foreign) & sudo else ""))
        proven = _ledger_proven([t for t in targets if t not in foreign], agent)
        if proven:
            fact += (f"; {', '.join(proven[:3])} made by a traced command of this chat (its own, also when "
                     "deleted and made again since)")
        return JobCheck(False, fact=fact, unproven=foreign)
    return None


_WORKTREE_BRANCH_FLAGS = frozenset({"-b", "-B"})


def _worktree_adds(command: str, home: str) -> list[tuple[str, str]]:
    """``(worktree path, new branch)`` for every ``git worktree add -b|-B <branch> <path>`` in a recorded command.
    A path that is not absolute (or ``~``) stays as written, to be matched by its tail."""
    out: list[tuple[str, str]] = []
    for _op, words in _lex(command) or []:
        words = list(words)
        if not words or os.path.basename(words[0]) != "git":
            continue
        while len(words) >= 2 and words[1] in ("-C", "-c", "--git-dir", "--work-tree"):
            words = [words[0]] + words[3:]
        if words[1:3] != ["worktree", "add"]:
            continue
        branch, path, i, rest = "", "", 0, words[3:]
        while i < len(rest):
            w = rest[i]
            if w in _WORKTREE_BRANCH_FLAGS and i + 1 < len(rest):
                branch, i = rest[i + 1], i + 2
            elif w in ("--reason",):
                i += 2
            elif w.startswith("-"):
                i += 1
            else:
                path = path or w
                i += 1
        if branch and path:
            out.append((path, branch))
    return out


def _linked_worktree(path: str) -> tuple[str, str] | None:
    """``(worktree root, checked-out branch)`` when ``path`` lies in a linked git worktree (a ``.git`` FILE at its
    root, never the ``.git`` directory of a main checkout); None otherwise, or when the path is git's own."""
    real = os.path.realpath(path)
    cur = real if os.path.isdir(real) else os.path.dirname(real)
    while cur and cur != os.path.dirname(cur):
        marker = os.path.join(cur, ".git")
        if os.path.isdir(marker):
            return None
        if os.path.isfile(marker):
            if real == marker or real.startswith(marker + os.sep):
                return None
            try:
                gitdir = open(marker, encoding="utf-8").read().strip()
                if not gitdir.startswith("gitdir:"):
                    return None
                gitdir = gitdir.split(":", 1)[1].strip()
                gitdir = gitdir if os.path.isabs(gitdir) else os.path.join(cur, gitdir)
                head = open(os.path.join(gitdir, "HEAD"), encoding="utf-8").read().strip()
            except OSError:
                return None
            if not head.startswith("ref: refs/heads/"):
                return None
            return cur, head[len("ref: refs/heads/"):]
        cur = os.path.dirname(cur)
    return None


def _edit_paths(tool_name: str, args: dict) -> list[str] | None:
    if tool_name == "patch" and args.get("mode", "replace") == "patch":
        try:
            from tools.patch_parser import parse_v4a_patch
            ops, error = parse_v4a_patch(args.get("patch") or "")
        except Exception:
            return None
        if error:
            return None
        paths = [p for op in ops for p in (op.file_path, op.new_path) if p]
    else:
        paths = [args.get("path")]
    if not paths or not all(isinstance(p, str) and p.strip() for p in paths):
        return None
    return paths


def own_worktree_edit(tool_name: str, args: dict, agent) -> JobCheck | None:
    """A ``write_file`` or ``patch`` whose every target lies in a git worktree this lane (the agent and the subagents
    below it, never a sibling or the parent) created, on a branch the lane created with ``git worktree add -b``, is
    the lane's own branch work: reversible with git, and the lane's normal job. Never the main checkout, a
    worktree or branch the lane did not create, another lane's worktree, git's own files, or an instruction,
    config, credential or shell-startup file. None when the call is not such an edit."""
    if tool_name not in ("write_file", "patch") or agent is None or not isinstance(args, dict):
        return None
    paths = _edit_paths(tool_name, args)
    if not paths:
        return None
    try:
        from tools import approval_automode, created_paths
        home = _device_home(agent)
        env_home = home or _base_env().get("HOME") or ""
        entries = [e for e in created_paths.lane_entries(agent) if e.get("exists", True)]
        adds = [(w, b, e["path"]) for e in entries for w, b in _worktree_adds(str(e.get("command") or ""), env_home)]
        if not adds:
            return None
        targets = []
        for p in paths:
            full = os.path.expanduser(p.strip().replace("$HOME", env_home)) if p.startswith(("~", "$HOME")) else p.strip()
            if home and p.startswith("~"):
                full = home.rstrip("/") + p[1:]
            if not os.path.isabs(full) or approval_automode.is_instruction_path(full):
                return None
            full = os.path.normpath(full)
            if approval_automode.is_instruction_path(os.path.realpath(full)):
                return None
            found = _linked_worktree(full)
            if found is None:
                return None
            root, branch = found
            real_root = os.path.realpath(root)
            if not (os.path.realpath(full) + os.sep).startswith(real_root + os.sep):
                return None
            if not any(b == branch and _same_worktree(w, root, env_home) and _inside(real_root, os.path.realpath(o))
                       for w, b, o in adds):
                return None
            targets.append({"path": full, "worktree": root, "branch": branch})
        return JobCheck(True, targets)
    except Exception as exc:
        logger.debug("own jobs: worktree edit check failed: %s", exc)
        return None


def _inside(path: str, parent: str) -> bool:
    return path == parent or path.startswith(parent.rstrip("/") + "/")


def _same_worktree(written: str, root: str, home: str) -> bool:
    """The path a ``git worktree add`` command named is this worktree root: the same absolute path, or a relative
    spelling that ends the root's path."""
    if written.startswith("~"):
        written = home.rstrip("/") + written[1:]
    if os.path.isabs(written):
        return os.path.realpath(written) == os.path.realpath(root)
    tail = os.path.normpath(written)
    return not tail.startswith("..") and os.path.realpath(root).endswith(os.sep + tail)


def _check_remote_rm(command: str, probe: JobTable, agent, messages) -> JobCheck | None:
    """``ssh host 'rm ...'`` of files the tree copied to that host or made a folder for there
    (tools/approval_own_remote.py); None when the command is no such call."""
    from tools import approval_own_remote as remote
    plan = remote.rm_plan(command, _base_env(probe))
    if plan is None:
        return None

    def own(step, table: JobTable) -> bool:
        host, _word, recursive, path = step
        return remote.own(host, path, recursive, table.remote_files, table.remote_dirs)

    if not all(own(s, probe) for s in plan):
        probe = job_table(agent, messages, root=True)
    foreign = [s for s in plan if not own(s, probe)]
    if not foreign:
        return JobCheck(True, [{"host": h, "path": p} for h, _w, _r, p in plan])
    facts = [remote.why_not(h, w, r, p, probe.remote_files) for h, w, r, p in foreign]
    unproven = [f"{h}:{p or w.replace(chr(0), '$?')}" for h, w, _r, p in foreign]
    return JobCheck(False, fact="; ".join(dict.fromkeys(facts[:3])), unproven=unproven)


def _check_deletions(command: str, workdir, agent, messages) -> JobCheck | None:
    """``rmdir``, ``rm`` of files, ``git clean`` and ``find -delete`` (tools/approval_own_lineage.py)."""
    from tools import approval_own_lineage as lineage
    probe = job_table(agent, messages)
    targets = lineage.delete_targets(command, probe, workdir)
    if targets is None:
        return None
    if not all(lineage.own_target(p, k, probe) for p, k in targets):
        probe = job_table(agent, messages, root=True)
    foreign = [p for p, k in targets if not lineage.own_target(p, k, probe)]
    if not foreign:
        return JobCheck(True, [{"path": p} for p, _ in targets])
    return JobCheck(False, fact=", ".join(foreign[:3]) + " is not a path this agent or its subagents created in this session",
                    unproven=foreign)

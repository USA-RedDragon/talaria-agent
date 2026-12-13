"""Kills and deletions of what the agent's own lineage made, proven on the machine the command runs on.

Two things the plain PID / ``rm -rf`` checks of :mod:`tools.approval_own_jobs` cannot see:

* A kill by pattern (``pkill -f PAT``, ``pgrep -f PAT | xargs kill``, ``ps ... | grep PAT | awk '{print $2}' |
  xargs kill``) names no PID. It is own only when the live process list of the machine the command runs on (the
  task's terminal environment, a device included; read with a bounded, read-only ``ps``) matches at least one
  process and every match is an own PID or a descendant of one. A list that cannot be read, no match or one foreign
  match is never own. Only patterns whose meaning is the same in grep, pgrep and Python's ``re`` are accepted.
* Deleting what the chat tree created with ``rmdir``, ``rm`` (a file, no ``-r``), ``git clean`` and ``find ...
  -delete``: only when every path it can reach is a path the tree's records prove it made.

Only harness records count (registry, created paths, the transcript's tool-call records), never text in output,
files or comments.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import threading
from dataclasses import dataclass
from typing import Any

from tools import approval_own_jobs as J

LIST_COMMAND = "ps -eo pid,ppid,args"
LIST_TIMEOUT = 5
_JOIN_TIMEOUT = LIST_TIMEOUT + 3


@dataclass(frozen=True)
class Pattern:
    positive: tuple = ()          # every one must match
    negative: tuple = ()          # none may match
    full: bool = True


# ps argv -> 1-based column of the PID
_PS_FORMS = {
    ("ps", "aux"): 2, ("ps", "auxww"): 2, ("ps", "-ef"): 2, ("ps", "-eF"): 2,
    ("ps", "-eo", "pid,args"): 1, ("ps", "-eo", "pid,command"): 1, ("ps", "-eo", "pid,ppid,args"): 1,
    ("ps", "-A", "-o", "pid,args"): 1,
}

_TOKEN = r"(?:\[[A-Za-z0-9_./ -]\]|\.\*|\.|[A-Za-z0-9 _/:=,@%-])"
_PATTERN = re.compile(rf"{_TOKEN}+")


def safe_pattern(text: str) -> bool:
    """A pattern that means the same to grep (basic or extended), pgrep and ``re``: literals, ``.``, ``.*`` and
    single-character classes, with at least three letters or digits that must match."""
    if not isinstance(text, str) or not _PATTERN.fullmatch(text):
        return False
    stripped = re.sub(r"\[[^\]]\]", lambda m: m.group(0)[1], text.replace(".*", ""))
    return sum(c.isalnum() for c in stripped) >= 3


# --- the machine the command runs on ---------------------------------------------------------------------------

def _task_env(agent):
    """The terminal environment ``terminal`` uses for this agent's task (a device's included), or None."""
    try:
        from tools import terminal_tool as T
        task = str(getattr(agent, "_current_task_id", None) or getattr(agent, "session_id", None) or "default")
        eff = T._resolve_container_task_id(task)
        with T._env_lock:
            return T._lookup_active_env(eff, task)
    except Exception:
        return None


def _config_is_local() -> bool:
    try:
        from tools import terminal_tool as T
        return str(T._get_env_config().get("env_type") or "local") == "local"
    except Exception:
        return os.environ.get("TERMINAL_ENV", "local") == "local"


def _env_is_local(env) -> bool:
    try:
        from tools.environments.local import LocalEnvironment
        return isinstance(env, LocalEnvironment)
    except Exception:
        return False


_LINE = re.compile(r"^\s*(\d+)\s+(\d+)\s+(.*)$")


class Machine:
    """The machine a ``terminal`` command of this agent runs on, and its process list (read once, bounded)."""

    def __init__(self, agent):
        self.env = _task_env(agent)
        self.local = _env_is_local(self.env) if self.env is not None else _config_is_local()
        self.remote = not self.local
        self._listing: Any = False

    def run(self, command: str) -> str | None:
        """The output of a read-only command on the machine, or None when it did not answer in time."""
        if self.env is None and self.remote:
            return None
        if self.local:
            try:
                done = subprocess.run(shlex.split(command), capture_output=True, text=True, timeout=LIST_TIMEOUT,
                                      check=False, stdin=subprocess.DEVNULL)
            except (OSError, subprocess.SubprocessError, ValueError):
                return None
            return done.stdout if done.returncode == 0 else None
        box: list = []

        def go():
            try:
                box.append(self.env.execute(command, cwd="", timeout=LIST_TIMEOUT))
            except Exception:
                box.append(None)

        worker = threading.Thread(target=go, daemon=True)
        worker.start()
        worker.join(_JOIN_TIMEOUT)
        result = box[0] if box else None
        if not isinstance(result, dict) or result.get("returncode", result.get("exit_code")) not in (0, None):
            return None
        out = result.get("output")
        return out if isinstance(out, str) else None

    def listing(self) -> dict | None:
        """PID -> (ppid, args) of every process on the machine, or None."""
        if self._listing is False:
            text = self.run(LIST_COMMAND)
            rows = {}
            for line in (text or "").splitlines():
                m = _LINE.match(line)
                if m:
                    rows[int(m.group(1))] = (int(m.group(2)), m.group(3))
            self._listing = rows or None
        return self._listing

    def kids(self) -> dict:
        """PID -> child PIDs. A remote machine whose list is unreadable has none (never the server's /proc)."""
        if self.local:
            return J._proc_children()
        rows = self.listing()
        if rows is None:
            return {}
        kids: dict = {}
        for pid, (ppid, _args) in rows.items():
            kids.setdefault(ppid, []).append(pid)
        return kids


# --- parsing a kill command ------------------------------------------------------------------------------------

def _pipelines(command: str):
    segs = J._lex(command)
    if not segs:
        return None
    out: list = []
    for op, words in segs:
        if op == "|" and out:
            out[-1].append(words)
        else:
            out.append([words])
    return out


def _signal_only(words: list[str]) -> bool:
    return len(words) <= 1 and all(J._KILL_SIGNAL.match(w) for w in words)


def _grep(words: list[str]) -> tuple[str, bool] | None:
    """(pattern, inverted) of ``grep [-E] [-v] PAT``, else None."""
    if not words or words[0] != "grep":
        return None
    rest, invert = words[1:], False
    while rest and rest[0] in ("-E", "-v", "-e"):
        invert = invert or rest[0] == "-v"
        rest = rest[1:]
    if len(rest) != 1 or not (safe_pattern(rest[0]) if not invert else _safe_negative(rest[0])):
        return None
    return rest[0], invert


def _safe_negative(text: str) -> bool:
    return bool(_PATTERN.fullmatch(text)) and any(c.isalnum() for c in text)


def kill_plan(command: str):
    """``[("pid", n) | ("pattern", Pattern)]`` of a command made only of kills by PID or by pattern and harmless
    steps, else None."""
    from tools.approval_automode import is_read_only_command
    if not isinstance(command, str) or not command.strip() or "\n" in command.strip():
        return None
    if J._SHELL_META.search(J._HARMLESS_REDIRECT.sub(" ", command)):
        return None
    pipes = _pipelines(command)
    if not pipes:
        return None
    plan: list = []
    for pipe in pipes:
        first = list(pipe[0])
        if first[:2] == ["sudo", "-n"]:
            first = first[2:]
        if not first:
            return None
        prog = os.path.basename(first[0])
        if len(pipe) == 1:
            if prog == "kill":
                found = J._kill_args(first[1:])
                if not found:
                    return None
                plan += [("pid", p) for p in found]
            elif prog == "pkill":
                rest = first[1:]
                flags = [w for w in rest if w == "-f"]
                sigs = [w for w in rest if w != "-f" and J._KILL_SIGNAL.match(w)]
                pats = [w for w in rest if w not in sigs and w not in flags]
                if len(flags) != 1 or len(sigs) > 1 or len(pats) != 1 or not safe_pattern(pats[0]):
                    return None
                plan.append(("pattern", Pattern((pats[0],), (), True)))
            elif (prog == "sleep" and len(first) == 2 and re.fullmatch(r"\d+(?:\.\d+)?", first[1])
                  and float(first[1]) <= 10) or prog in ("true", ":") or is_read_only_command(shlex.join(first)):
                continue
            else:
                return None
            continue
        item = _pipeline_pattern(pipe)
        if item is None:
            return None
        plan.append(("pattern", item))
    return plan if any(k == "pattern" or k == "pid" for k, _ in plan) else None


def _pipeline_pattern(pipe: list) -> Pattern | None:
    """``pgrep -f PAT | xargs kill`` or ``ps FORM | grep.. | awk '{print $N}' | xargs kill``."""
    *head, tail = pipe
    if not tail or tail[0] != "xargs":
        return None
    rest = tail[1:]
    if rest[:1] in (["-r"], ["--no-run-if-empty"]):
        rest = rest[1:]
    if not rest or rest[0] != "kill" or not _signal_only(rest[1:]):
        return None
    first = head[0]
    if first[:1] == ["pgrep"]:
        if len(head) != 1 or len(first) != 3 or first[1] != "-f" or not safe_pattern(first[2]):
            return None
        return Pattern((first[2],), (), True)
    form = tuple(first)
    column = _PS_FORMS.get(form)
    if column is None or len(head) < 3:
        return None
    awk = head[-1]
    if len(awk) != 2 or awk[0] != "awk" or not re.fullmatch(rf"\{{\s*print\s+\${column}\s*\}}", awk[1]):
        return None
    positive: list = []
    negative: list = []
    for words in head[1:-1]:
        g = _grep(words)
        if g is None:
            return None
        (negative if g[1] else positive).append(g[0])
    if not positive:
        return None
    return Pattern(tuple(positive), tuple(negative), True)


# --- deciding -----------------------------------------------------------------------------------------------------

def _matches(pattern: Pattern, machine: Machine) -> list[int] | None:
    pos = [re.compile(p) for p in pattern.positive]
    neg = [re.compile(p) for p in pattern.negative]

    def hit(text: str) -> bool:
        return all(p.search(text) for p in pos) and not any(n.search(text) for n in neg)

    rows = machine.listing()
    if rows is None:
        return None
    return [pid for pid, (_ppid, args) in rows.items() if hit(args)]


def check_plan(plan: list, agent, messages) -> J.JobCheck:
    machine = Machine(agent)
    table = J.job_table(agent, messages)
    by_pid = table.own_pids(machine.kids())
    resolved: list = []
    problems: list[str] = []
    for kind, value in plan:
        if kind == "pid":
            resolved.append(value)
            continue
        found = _matches(value, machine)
        if found is None:
            problems.append("the process list of the machine the command runs on could not be read")
        elif not found:
            problems.append("the pattern matches no process, so it cannot be tied to the agent's own")
        else:
            resolved.extend(found)
    if not problems and any(p not in by_pid for p in resolved):
        table = J.job_table(agent, messages, root=True)
        by_pid = table.own_pids(machine.kids())
    missing = sorted({p for p in resolved if p not in by_pid})
    if problems:
        return J.JobCheck(False, fact="; ".join(dict.fromkeys(problems)))
    from tools import approval_own_scopes as scopes
    scoped, why = scopes.prove(agent, machine, missing)
    missing = [p for p in missing if p not in scoped]
    if missing:
        return J.JobCheck(False, fact=scopes.fact(missing, why))
    return J.JobCheck(True, [{"pid": p, **by_pid.get(p, {"id": "talaria command of this chat"})}
                             for p in sorted(set(resolved))])


# --- deletions ----------------------------------------------------------------------------------------------------

_FIND_TESTS = {"-name": 1, "-iname": 1, "-type": 1, "-mtime": 1, "-mmin": 1, "-maxdepth": 1, "-mindepth": 1,
               "-size": 1, "-empty": 0, "-depth": 0}


def _no_glob(word: str) -> bool:
    return not any(c in word for c in "*?[{")


def _git_clean(words: list[str], env: dict, cwd) -> list | None:
    rest = words[1:]
    base = cwd
    if rest[:1] == ["-C"]:
        if len(rest) < 2:
            return None
        base = J._expand(rest[1], env, cwd)
        rest = rest[2:]
    if not base or rest[:1] != ["clean"]:
        return None
    paths, ended = [], False
    for w in rest[1:]:
        if not ended and w == "--":
            ended = True
        elif not ended and w.startswith("-"):
            if not re.fullmatch(r"-[fdxXqn]+", w):
                return None
        elif not _no_glob(w):
            return None
        else:
            paths.append(w)
    out = [J._expand(w, env, base) for w in paths] or [base]
    return [(p, "tree") for p in out] if all(out) else None


def _find_delete(words: list[str], env: dict, cwd) -> list | None:
    i, paths = 1, []
    while i < len(words) and not words[i].startswith("-"):
        if not _no_glob(words[i]):
            return None
        paths.append(words[i])
        i += 1
    if not paths or words[-1] != "-delete":
        return None
    expr = words[i:-1]
    j = 0
    while j < len(expr):
        arity = _FIND_TESTS.get(expr[j])
        if arity is None or j + arity >= len(expr) + (1 if arity == 0 else 0):
            return None
        j += 1 + arity
    out = [J._expand(w, env, cwd) for w in paths]
    return [(p, "dir") for p in out] if all(out) else None


def delete_targets(command: str, table, workdir) -> list | None:
    """``[(path, kind)]`` that a command made only of ``rmdir``, ``rm`` of files, ``git clean``, ``find ...
    -delete`` and harmless steps can delete; kind ``dir`` (a tree, nothing protected), ``tree`` (a git clean
    below a folder, which may be a repository) or ``file``. None for any other command."""
    from tools.approval_automode import is_read_only_command
    if not isinstance(command, str) or not command.strip() or J._SHELL_META.search(J._HARMLESS_REDIRECT.sub(" ", command)):
        return None
    segs = J._lex(command)
    if not segs:
        return None
    env = J._base_env(table)
    cwd = workdir if isinstance(workdir, str) and os.path.isabs(workdir) else None
    out: list = []
    after_cd = False
    for op, words in segs:
        if op == "|":
            return None
        prog = os.path.basename(words[0])
        if after_cd and op != "&&":
            return None  # a failed cd would leave the delete in another folder
        after_cd = prog == "cd"
        if after_cd:
            if len(words) != 2 or op == "||":
                return None
            cwd = J._expand(words[1], env, cwd)
            continue
        if prog == "rmdir":
            paths = [w for w in words[1:] if w != "-v"]
            if not paths or any(w.startswith("-") or not _no_glob(w) for w in paths):
                return None
            got = [J._expand(w, env, cwd) for w in paths]
            if not all(got):
                return None
            out += [(p, "dir") for p in got]
        elif prog == "rm":
            paths, ended = [], False
            for w in words[1:]:
                if not ended and w == "--":
                    ended = True
                elif not ended and w.startswith("-") and len(w) > 1:
                    if not re.fullmatch(r"-[fv]+", w):
                        return None
                elif not _no_glob(w):
                    return None
                else:
                    paths.append(w)
            got = [J._expand(w, env, cwd) for w in paths]
            if not paths or not all(got):
                return None
            out += [(p, "file") for p in got]
        elif prog == "git":
            got = _git_clean(words, env, cwd)
            if got is None:
                return None
            out += got
        elif prog == "find":
            got = _find_delete(words, env, cwd)
            if got is None:
                return None
            out += got
        elif prog in ("true", ":") or is_read_only_command(shlex.join(words)):
            continue
        else:
            return None
    return out or None


def _protected_but_git(path: str, provable: bool, home: str | None = None) -> bool:
    home = home if home is not None else (J._base_env().get("HOME") or "")
    home = os.path.realpath(home) if home else ""
    path = os.path.realpath(path)
    if path == "/" or (home and (path == home or home.startswith(path.rstrip("/") + "/"))):
        return True
    return not provable and os.path.dirname(path) in ("/", home)


def own_target(path: str, kind: str, table) -> bool:
    if kind == "dir":
        return J._own_dir(path, table)
    if kind == "file":
        return path in table.made_files or J._own_dir(path, table)
    real = os.path.realpath(path)
    home = J._base_env(table).get("HOME") or ""
    if _protected_but_git(real, True, home):
        return False
    for made, provable in table.made_dirs.items():
        if path != made and not path.startswith(made.rstrip("/") + "/"):
            continue
        real_made = os.path.realpath(made)
        if (real == real_made or real.startswith(real_made + "/")) and not _protected_but_git(real_made, provable, home):
            return True
    return False

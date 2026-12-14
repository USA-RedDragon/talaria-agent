"""Reading what a shell command makes: the simple commands of a command line, their redirects, and the paths they
create (``command_candidates``). Pure text work, no I/O: ``tools.created_paths`` keeps the record and the tool."""
from __future__ import annotations

import posixpath
import re
import shlex
from typing import Optional

# --- command patterns ---------------------------------------------------------------------------------------

_REDIRECT = re.compile(r"^(?:\d*|&)>>?$")
_WORD_OK = re.compile(r"^[^`*?\[\]{}|;&<>()]+$")


def split_words(command: str) -> Optional[list[list[str]]]:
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


def resolve(word: str, cwd: Optional[str]) -> Optional[tuple[str, str]]:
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
    r = resolve(dest, cwd) if dest and dest not in (".", "..") else None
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
                        sub = split_words(base[i + 1]) if i + 1 < len(base) else None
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
    segs = split_words(command or "")
    if segs is None and "\n" in (command or ""):
        # A heredoc's body (or a command cut at 300 characters inside one) does not split; its first line is
        # the command itself.
        segs = split_words(command.split("\n", 1)[0])
    if not segs:
        return out
    segs = _expand(segs, out)
    for words in segs:
        # Redirects can stand anywhere in a simple command, before its program too (``2>log cmd``), and alone
        # after a subshell or a group (``( cmd ) 2> log``): take them out first, then read the program.
        words, redirected = _split_redirects(words)
        for t in redirected:
            r = resolve(t, cwd)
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
                r = resolve(t, cwd)
                if r:
                    out["paths"].append(r)
            continue
        if prog == "git":
            while args and args[0] in _GIT_BARE_OPTS:
                args = args[1:]
            while len(args) >= 2 and args[0] in ("-C", "-c", "--git-dir", "--work-tree"):
                if args[0] == "-C":
                    r = resolve(args[1], gcwd)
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
                        r = resolve(w, gcwd or cwd)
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
            r = resolve(rest[0], cwd)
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
            r = resolve(t, cwd)
            if r:
                out["paths"].append(r)
                if t in makes_parents:
                    out["parents"].append(r)
    return out



"""Facts the harness checks itself about a forced ``git push``, for the approval review.

A forced push (``--force``, ``--force-with-lease``, ``+src:dst``) that only moves a branch forward loses nothing:
the commit it overwrites is an ancestor of the one it pushes. The harness checks that with ``git merge-base
--is-ancestor <old> <new>`` in the repository the command runs in, where ``<old>`` is the value the lease names
(``--force-with-lease=<ref>:<old>``) or else the remote-tracking ref of the destination, and tells the review:
``fast_forward`` when it holds, ``not_fast_forward`` when it does not. Nothing is said when it cannot be checked.
"""

from __future__ import annotations

import logging
import posixpath
import re
import shlex
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

Run = Callable[[str], tuple[int, str]]
_REV = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/@{}^~-]*$")


# ``$(git rev-parse [--verify] <rev>)`` names the lease's expected value the way agents write it; it is read as
# ``<rev>`` (the harness resolves it itself). Any other substitution stays unparsed, so no fact is stated.
_REV_PARSE = re.compile(r"\$\(\s*git\s+rev-parse\s+(?:--verify\s+)?([A-Za-z0-9][A-Za-z0-9._/@{}^~-]*)\s*\)")


def _segments(command: str) -> Optional[list[list[str]]]:
    command = _REV_PARSE.sub(r"\1", command)
    try:
        lex = shlex.shlex(command, posix=True, punctuation_chars=";&|")
        lex.whitespace_split = True
        tokens = list(lex)
    except ValueError:
        return None
    segs: list[list[str]] = [[]]
    for tok in tokens:
        if tok in (";", "&&", "||", "|", "&"):
            segs.append([])
        else:
            segs[-1].append(tok)
    return [s for s in segs if s]


def forced_pushes(command: str, workdir: Optional[str]) -> list[dict]:
    """``{"dir", "remote", "src", "dst", "old"}`` for each forced push of ``command`` with one refspec."""
    out: list[dict] = []
    cwd = workdir if isinstance(workdir, str) and posixpath.isabs(workdir) else None
    for words in _segments(command or "") or []:
        if words[0] == "cd" and len(words) == 2:
            cwd = posixpath.normpath(posixpath.join(cwd or "", words[1])) if not words[1].startswith("~") \
                else words[1]
            continue
        if posixpath.basename(words[0]) != "git":
            continue
        args, gdir = words[1:], cwd
        while len(args) >= 2 and args[0] in ("-C", "-c"):
            if args[0] == "-C":
                gdir = args[1] if posixpath.isabs(args[1]) or args[1].startswith("~") or not gdir \
                    else posixpath.join(gdir, args[1])
            args = args[2:]
        if not args or args[0] != "push":
            continue
        forced, lease_old, pos = False, None, []
        for w in args[1:]:
            if w in ("-f", "--force", "--force-with-lease", "--force-if-includes"):
                forced = forced or w != "--force-if-includes"
            elif w.startswith("--force-with-lease="):
                forced = True
                spec = w.split("=", 1)[1]
                if ":" in spec:
                    lease_old = spec.split(":", 1)[1]
            elif w.startswith("-"):
                continue
            else:
                pos.append(w)
        if len(pos) != 2:
            continue
        remote, spec = pos
        if spec.startswith("+"):
            forced, spec = True, spec[1:]
        if not forced:
            continue
        src, dst = spec.split(":", 1) if ":" in spec else (spec, spec)
        if not (_REV.match(src) and _REV.match(dst)) or (lease_old is not None and not _REV.match(lease_old)):
            continue
        out.append({"dir": gdir, "remote": remote, "src": src, "dst": dst, "old": lease_old})
    return out


def _check(run: Run, push: dict) -> Optional[bool]:
    cd = f"cd {shlex.quote(push['dir'])} && " if push.get("dir") and not push["dir"].startswith("~") else \
        (f"cd {push['dir']} && " if push.get("dir") else "")
    old = push["old"]
    if old is None:
        branch = push["dst"].removeprefix("refs/heads/")
        old = f"refs/remotes/{push['remote']}/{branch}"
    script = (cd + f"o=$(git rev-parse --verify -q {shlex.quote(old + '^{commit}')}) && "
              f"n=$(git rev-parse --verify -q {shlex.quote(push['src'] + '^{commit}')}) && "
              'if git merge-base --is-ancestor "$o" "$n"; then echo FF "$o" "$n"; else echo NOFF "$o" "$n"; fi')
    try:
        code, out = run(script)
    except Exception as exc:
        logger.debug("git facts: check failed: %s", exc)
        return None
    if code != 0:
        return None
    last = (out or "").strip().splitlines()[-1:] or [""]
    if last[0].startswith("FF "):
        return True
    if last[0].startswith("NOFF "):
        return False
    return None


def facts(tool_name: str, args: dict, run: Optional[Run], cwd: Optional[str]) -> dict:
    if tool_name != "terminal" or run is None or not isinstance(args, dict):
        return {}
    command = args.get("command")
    if not isinstance(command, str) or "push" not in command:
        return {}
    pushes = forced_pushes(command, args.get("workdir") or cwd)
    if not pushes:
        return {}
    results = [(p, _check(run, p)) for p in pushes]
    if any(r is False for _, r in results):
        p = next(p for p, r in results if r is False)
        return {"not_fast_forward": f"{p['src']} does not descend from the commit {p['dst']} holds now: this push "
                                    "rewrites history and drops commits"}
    if results and all(r is True for _, r in results):
        p = results[0][0]
        return {"fast_forward": f"{p['src']} descends from the commit {p['dst']} holds now (checked with git "
                                "merge-base): this forced push only moves the branch forward; no commit is lost"}
    return {}


def review_facts(tool_name: str, args: dict, agent: Any, cwd: Optional[str]) -> dict:
    """``facts`` with the agent's own backend."""
    if tool_name != "terminal":
        return {}
    try:
        from tools import created_paths
        run = created_paths.agent_run(agent) if agent is not None else None
    except Exception:
        run = None
    return facts(tool_name, args, run, cwd)

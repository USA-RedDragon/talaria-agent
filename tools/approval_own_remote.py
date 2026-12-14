"""Files the chat's own commands put on another host, for the provenance review (smart approval).

A foreground ``terminal`` call of the chat's delegation tree that exited 0 and ran ``scp`` or ``rsync`` from local
sources to ``[user@]host:DEST`` made the copied files on that host: ``DEST/<basename>`` for a destination that is
a folder (ends in ``/``, the remote home, or several sources), else ``DEST`` itself or ``DEST/<basename>`` (it may
have been a folder already). ``ssh host 'mkdir DIR'`` (no ``-p``) proves DIR new. The proof comes from the call's
own arguments and exit status (tools/approval_own_jobs.py records them), never from output text.

A later ``ssh host 'rm [-f] PATH...'`` whose every target is such a file (``rm`` without ``-r``: a recorded file
might be a folder that existed before), or lies in a folder the chat made there, is the chat's own deletion. A
glob, a variable or command substitution the harness cannot resolve, another host or user spec, an absolute path
for a ``~`` record (the remote home is unknown) and anything unrecorded stay unproven, each named in the fact.

Remote paths are kept as ``host:path`` with ``path`` absolute or ``~``-relative (the remote home), normalized.
"""

from __future__ import annotations

import os
import posixpath
import re

_MARK = "\x00"  # stands for what the harness cannot resolve (a variable, ``$(...)``, ``~user``)
_VAR = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")
_ASSIGN = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", re.DOTALL)
_HOST = re.compile(r"^(?:[A-Za-z0-9._-]+@)?[A-Za-z0-9._-]+$")
_GLOB = re.compile(r"[*?\[\]{}]")
_REMOTE_META = re.compile(r"[<>`()]|\$\(")
_HARMLESS_REDIRECT = re.compile(r"(?:\d*>&\d|(?:\d+|&)?>>?\s*/dev/null(?![\w/.-]))")

_SCP_VALUE = frozenset("cDFiJloPSX")
_RSYNC_VALUE = frozenset("efTBM")
_RSYNC_LONG_VALUE = frozenset({
    "--rsh", "--exclude", "--include", "--filter", "--exclude-from", "--include-from", "--rsync-path", "--chmod",
    "--chown", "--timeout", "--bwlimit", "--partial-dir", "--temp-dir", "--backup-dir", "--suffix", "--compare-dest",
    "--copy-dest", "--link-dest", "--log-file", "--log-file-format", "--port", "--password-file", "--max-size",
    "--min-size", "--usermap", "--groupmap", "--block-size", "--info", "--debug", "--out-format", "--iconv",
    "--contimeout", "--sockopts", "--compress-level", "--compress-choice", "--checksum-choice", "--skip-compress",
    "--max-delete", "--modify-window", "--outbuf", "--stop-after", "--stop-at", "--write-batch", "--only-write-batch",
    "--read-batch", "--protocol", "--checksum-seed", "--address", "--config", "--dparam", "--max-alloc"})
_RSYNC_BAIL = frozenset({"-R", "--relative", "--files-from", "--read-batch"})
_SSH_VALUE = frozenset("BbcDEeFIiJLlmOopQRSWw")
_SSH_BAIL_OPTS = ("user", "hostname", "remotecommand", "proxycommand", "localcommand")


# --- the local shell's words -------------------------------------------------------------------------------------

def shell_segments(command: str) -> list[tuple[str, list[list[tuple[str, str]]]]] | None:
    """``[(operator before, [word parts])]`` of a command as the local shell splits it; a part is ``("lit", text)``
    (quoted or plain text), ``("var", name)``, ``("tilde", "")`` (an unquoted ``~`` that starts a word) or
    ``("bad", text)`` (what cannot be resolved). None for redirects, subshells and unbalanced quotes."""
    text = _HARMLESS_REDIRECT.sub(" ", command)
    segs: list = []
    words: list = []
    cur: list | None = None
    op = ";"
    i, n = 0, len(text)

    def end_word():
        nonlocal cur
        if cur is not None:
            words.append(cur)
            cur = None

    def end_seg(new_op):
        nonlocal words, op
        end_word()
        if words:
            segs.append((op, words))
        words, op = [], new_op

    while i < n:
        c = text[i]
        if c in " \t":
            end_word()
            i += 1
            continue
        if c == "\n":
            end_seg(";")
            i += 1
            continue
        if c in ";&|":
            two = text[i:i + 2]
            if two in ("&&", "||"):
                end_seg(two)
                i += 2
                continue
            if two in ("&>", "|&"):
                return None
            end_seg(c)
            i += 1
            continue
        if c in "<>()`":
            return None
        if c == "#" and cur is None:
            j = text.find("\n", i)
            i = n if j < 0 else j
            continue
        if cur is None:
            cur = []
            if c == "~":
                j = i + 1
                cur.append(("tilde", "") if j == n or text[j] in "/ \t;&|\n" else ("bad", "~"))
                i = j
                continue
        if c == "'":
            j = text.find("'", i + 1)
            if j < 0:
                return None
            cur.append(("lit", text[i + 1:j]))
            i = j + 1
        elif c == '"':
            i += 1
            while True:
                if i >= n:
                    return None
                d = text[i]
                if d == '"':
                    i += 1
                    break
                if d == "\\" and i + 1 < n and text[i + 1] in '$`"\\\n':
                    cur.append(("lit", text[i + 1]))
                    i += 2
                elif d == "$":
                    m = _VAR.match(text, i)
                    cur.append(("var", m.group(1) or m.group(2)) if m else ("bad", "$"))
                    i = m.end() if m else i + 1
                elif d == "`":
                    cur.append(("bad", "`"))
                    i += 1
                else:
                    cur.append(("lit", d))
                    i += 1
        elif c == "\\":
            if i + 1 >= n:
                return None
            if text[i + 1] != "\n":
                cur.append(("lit", text[i + 1]))
            i += 2
        elif c == "$":
            m = _VAR.match(text, i)
            cur.append(("var", m.group(1) or m.group(2)) if m else ("bad", "$"))
            i = m.end() if m else i + 1
        else:
            cur.append(("lit", c))
            i += 1
    end_seg(";")
    return segs


def _word(parts: list[tuple[str, str]], env: dict) -> str:
    out = []
    for kind, value in parts:
        if kind == "lit":
            out.append(value)
        elif kind == "var":
            out.append(env[value] if isinstance(env.get(value), str) else _MARK)
        elif kind == "tilde":
            out.append(env.get("HOME") or _MARK)
        else:
            out.append(_MARK)
    return "".join(out)


def _command_words(parts_list: list, env: dict) -> list[str]:
    """The words of one step after the local shell expanded them; ``export X=..`` and bare assignments update
    ``env`` and leave no words."""
    words = [_word(p, env) for p in parts_list]
    exported = words[:1] == ["export"]
    if exported:
        words = words[1:]
    assigned = []
    while words and _ASSIGN.match(words[0]):
        name, value = _ASSIGN.match(words[0]).groups()
        if value.startswith("~/") or value == "~":
            value = (env.get("HOME") or _MARK) + value[1:]
        assigned.append((name, value))
        words = words[1:]
    if not words or exported:
        for name, value in assigned:
            if _MARK in value:
                env.pop(name, None)
            else:
                env[name] = value
        return []
    return words


# --- remote paths ------------------------------------------------------------------------------------------------

def remote_path(text: str) -> str | None:
    """``text`` as the remote shell (or scp/rsync) names it: ``~``-relative for ``~``, ``~/x`` and relative paths
    (the remote home is ssh's working folder), else absolute; normalized. None when it cannot be resolved."""
    if _MARK in text or "$" in text or "`" in text:
        return None
    if text in ("", "~"):
        return "~"
    if text.startswith("~/"):
        tail = text[2:]
    elif text.startswith("~"):
        return None
    elif text.startswith("/"):
        return posixpath.normpath(text) if not text.startswith("//") else posixpath.normpath(text[1:])
    else:
        tail = text
    tail = posixpath.normpath(tail) if tail else "."
    if tail == ".":
        return "~"
    if tail == ".." or tail.startswith("../"):
        return None
    return "~/" + tail


def _split_remote(word: str) -> tuple[str, str] | None:
    """``(host, path)`` of an scp/rsync ``[user@]host:path`` word, else None (a local path, ``host::module``,
    a URL, a bracketed address)."""
    if "://" in word or ":" not in word:
        return None
    host, _, path = word.partition(":")
    if "/" in host or path.startswith(":") or not _HOST.match(host):
        return None
    return host, path


def _copy_args(prog: str, args: list[str]) -> list[str] | None:
    """The positional words of an scp or rsync call, None for an option the harness cannot follow."""
    value_short = _SCP_VALUE if prog == "scp" else _RSYNC_VALUE
    out: list[str] = []
    i, ended = 0, False
    while i < len(args):
        w = args[i]
        i += 1
        if ended or not w.startswith("-") or w == "-":
            out.append(w)
            continue
        if w == "--":
            ended = True
            continue
        if prog == "rsync" and (w in _RSYNC_BAIL or w.split("=", 1)[0] in _RSYNC_BAIL):
            return None
        if w.startswith("--"):
            if prog == "scp":
                return None
            if "=" not in w and w in _RSYNC_LONG_VALUE:
                i += 1
            continue
        for k, ch in enumerate(w[1:], 1):
            if prog == "rsync" and ch == "R":
                return None
            if ch in value_short:
                if k == len(w) - 1:
                    i += 1
                break
    return out


def copy_targets(words: list[str]) -> list[str] | None:
    """The ``host:path`` files one scp/rsync call made on another host, None when it is no such call or the
    harness cannot name what it copied (a glob, a variable, a remote source, a folder's contents)."""
    if not words:
        return None
    prog = os.path.basename(words[0])
    if prog not in ("scp", "rsync"):
        return None
    pos = _copy_args(prog, words[1:])
    if not pos or len(pos) < 2:
        return None
    sources, dest = pos[:-1], pos[-1]
    spec = _split_remote(dest)
    if spec is None:
        return None
    host, dest_text = spec
    names = []
    for src in sources:
        if _MARK in src or _GLOB.search(src) or _split_remote(src) is not None or src.endswith("/"):
            return None
        base = posixpath.basename(src)
        if base in ("", ".", ".."):
            return None
        names.append(base)
    dest_path = remote_path(dest_text)
    if dest_path is None:
        return None
    if dest_text.endswith("/") or dest_path == "~" or len(names) > 1:
        paths = [posixpath.join(dest_path, b) for b in names]
    else:
        paths = [dest_path, posixpath.join(dest_path, names[0])]
    return [f"{host}:{p}" for p in paths]


def ssh_call(words: list[str]) -> tuple[str, str] | None:
    """``(host, remote command text)`` of ``ssh [opts] [user@]host command...``, None for any other call or one the
    harness cannot follow (an option that changes the user, host or command, no command)."""
    if not words or os.path.basename(words[0]) != "ssh":
        return None
    user, i, ended = "", 1, False
    while i < len(words) and not ended:
        w = words[i]
        if w == "--":
            ended, i = True, i + 1
            break
        if not w.startswith("-") or w == "-":
            break
        i += 1
        for k, ch in enumerate(w[1:], 1):
            if ch == "f":
                return None
            if ch in _SSH_VALUE:
                value = w[k + 1:]
                if not value:
                    if i >= len(words):
                        return None
                    value, i = words[i], i + 1
                if ch == "l":
                    user = value
                elif ch == "o" and value.strip().lower().startswith(_SSH_BAIL_OPTS):
                    return None
                break
    if i >= len(words):
        return None
    host = words[i]
    if "://" in host or not _HOST.match(host):
        return None
    if user and "@" not in host:
        host = f"{user}@{host}"
    rest = words[i + 1:]
    if not rest or any(_MARK in w for w in rest[:1]):
        return None
    return host, " ".join(rest)


def _remote_steps(text: str) -> list[list[str]] | None:
    """The steps of a remote command (the remote shell splits them), None when it has redirects or substitutions."""
    if _REMOTE_META.search(text):
        return None
    segs = shell_segments(text)
    if not segs:
        return None
    out = []
    for op, parts_list in segs:
        if op not in (";", "&&", "||"):
            return None
        out.append([_remote_word(parts) for parts in parts_list])
    return out


def _remote_word(parts: list[tuple[str, str]]) -> str:
    """One word as the remote shell sees it: a quoted ``~`` stays literal, so it is not the home there."""
    out = []
    for n, (kind, value) in enumerate(parts):
        if kind == "lit":
            out.append((_MARK if n == 0 and value.startswith("~") else "") + value)
        elif kind == "tilde":
            out.append("~")
        elif kind == "var":
            out.append("$" + value)
        else:
            out.append(_MARK)
    return "".join(out)


def _remote_mkdirs(host: str, text: str) -> list[str]:
    """``host:dir`` for each folder a remote ``mkdir DIR...`` (no ``-p``: it fails on a folder that exists) made."""
    steps = _remote_steps(text)
    if not steps or len(steps) != 1 or os.path.basename(steps[0][0]) != "mkdir":
        return []
    paths, skip = [], False
    for w in steps[0][1:]:
        if skip:
            skip = False
        elif w in ("-m", "--mode"):
            skip = True
        elif w.startswith("-"):
            if w not in ("-v", "--verbose") and not w.startswith("--mode="):
                return []
        else:
            path = remote_path(w) if not _GLOB.search(w) else None
            if path is None or path == "~" or path == "/":
                return []
            paths.append(f"{host}:{path}")
    return paths


def record(command: str, env: dict, files: dict, dirs: dict) -> None:
    """What a foreground ``terminal`` call that exited 0 made on other hosts: a copy step, or ``ssh host 'mkdir
    DIR'``, counts only when every step after it is joined by ``&&``, so its failure would have failed the call."""
    segs = shell_segments(command)
    if not segs:
        return
    env = dict(env)
    for idx, (op, parts_list) in enumerate(segs):
        words = _command_words(parts_list, env)
        if not words or op == "||":
            continue
        if any(later != "&&" for later, _ in segs[idx + 1:]):
            continue
        copied = copy_targets(words)
        if copied:
            for p in copied:
                files[p] = True
            continue
        call = ssh_call(words)
        if call:
            for d in _remote_mkdirs(*call):
                dirs[d] = True


# --- the check ---------------------------------------------------------------------------------------------------

def rm_plan(command: str, env: dict) -> list[tuple[str, str, bool, str]] | None:
    """``[(host, word, recursive, path or "")]`` for a command made only of ``ssh host 'rm ...'`` calls (and
    ``true``); ``path`` is empty when the word cannot be resolved. None for any other command."""
    from tools.approval_automode import is_read_only_command
    segs = shell_segments(command)
    if not segs:
        return None
    env = dict(env)
    out: list = []
    for op, parts_list in segs:
        if op in ("|", "&"):
            return None
        words = _command_words(parts_list, env)
        if not words:
            continue
        if os.path.basename(words[0]) in ("true", ":") or (
                os.path.basename(words[0]) != "ssh" and _MARK not in "".join(words)
                and is_read_only_command(" ".join(words))):
            continue
        call = ssh_call(words)
        if call is None:
            return None
        host, text = call
        steps = _remote_steps(text)
        if not steps:
            return None
        for step in steps:
            prog = os.path.basename(step[0])
            if prog in ("true", ":"):
                continue
            if prog != "rm":
                return None
            recursive, ended, paths = False, False, []
            for w in step[1:]:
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
            if not paths:
                return None
            for w in paths:
                path = "" if _GLOB.search(w) else (remote_path(w) or "")
                out.append((host, w, recursive, path))
    return out or None


def _inside(path: str, parent: str) -> bool:
    return path == parent or path.startswith(parent.rstrip("/") + "/")


def own(host: str, path: str, recursive: bool, files: dict, dirs: dict) -> bool:
    if path in ("", "~", "/"):
        return False
    key = f"{host}:{path}"
    if key in files and not recursive:
        return True
    prefix = f"{host}:"
    return any(d.startswith(prefix) and _inside(path, d[len(prefix):]) for d in dirs)


def why_not(host: str, word: str, recursive: bool, path: str, files: dict) -> str:
    """Why one target of a remote ``rm`` is not the chat's own, naming that target."""
    shown = word.replace(_MARK, "$?")
    if not path:
        if _GLOB.search(word):
            return (f"{host}:{shown} is a glob that could match more than the files this agent or its subagents "
                    f"copied there")
        if _MARK in word or "$" in word or "`" in word:
            return f"{host}:{shown} uses a variable or substitution the harness cannot resolve"
        return f"{host}:{shown} is not a path the harness can resolve on that host"
    key = f"{host}:{path}"
    if key in files and recursive:
        return (f"{key} is a file this chat copied there, not a folder it made, so rm -r of it is not proven its "
                f"own (it may have been a folder already)")
    return (f"{key} is not a file this agent or its subagents copied to {host} (scp/rsync) or inside a folder "
            f"they made there in this session")

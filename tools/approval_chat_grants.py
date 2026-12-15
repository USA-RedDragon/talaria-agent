"""Chat-scoped grants for smart approval (provenance review).

A user who writes in a chat that agents may run code from a named source ("agents and subagents may run
code in clones of github.com/owner/repo", "approved to run code from owner/repo") has consented, for that
chat and every subagent under it, to later commands that run code from a clone of exactly that source. So
has a user who picks "Always allow code from this source in this chat" on an approval card.

Grants live in the session store with the chat (``state_meta`` key ``approval_grants:<session id>``), never
in config.yaml. Only two things make one: a user-authored message of the chat or its root chat (read through
``user_authored_text``, so subagent results, peer-agent messages, tool output and runtime notes never count),
and the card choice. A later user message that withdraws it ("no longer approved to run code from X",
"I revoke the approval to run code") ends it. A grant names one repository: its identity is the host and the
``owner/repo`` path, so a different repo, a fork name or a look-alike host is not covered.

Grant wording the parser below does not recognize ("you can run its tests") still reaches the review model
as the user's own words; the parser only adds what must not depend on the model or on the transcript still
holding the message (compaction): the clone is not held as external code, and the grant's words stay in the
review.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
import re
import time
from typing import Any, Iterable
from urllib.parse import unquote, urlsplit

logger = logging.getLogger(__name__)

META_PREFIX = "approval_grants:"
_MAX_EVENTS = 200

# A repository reference: a URL (https://, ssh://, git://), scp-style git@host:owner/repo, host/owner/repo
# with a dotted host, or a bare owner/repo (GitHub).
_REF_RE = re.compile(
    r"(?:(?:https?|ssh|git)://(?:[\w.-]+@)?(?P<h1>[\w.-]+\.[a-z]{2,})(?::\d+)?/(?P<p1>[\w.-]+/[\w.-]+))"
    r"|(?:[\w.-]+@(?P<h2>[\w.-]+\.[a-z]{2,}):/?(?P<p2>[\w.-]+/[\w.-]+))"
    r"|(?:(?<![\w./@:-])(?P<h3>[\w-]+(?:\.[\w-]+)*\.[a-z]{2,})/(?P<p3>[\w.-]+/[\w.-]+))"
    r"|(?:(?<![\w./@:~-])(?P<p4>[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*)(?![\w/]))",
    re.IGNORECASE)

_RUN = re.compile(r"\b(run|runs|running|execute|executing|exec|test|tests|testing|build|building|install|"
                  r"installing|import|importing)\b", re.IGNORECASE)
_PERMIT = re.compile(r"\b(approved|approval|allowed|allow|permitted|permission|authori[sz]ed|ok|okay|fine|"
                     r"free to|go ahead|consent|granted)\b"
                     r"|\b(you|agents?|subagents?|they|it)\s+(can|may)\b", re.IGNORECASE)
_NEGATION = re.compile(r"(\b(not|never|don't|dont|cannot|can't|cant|mustn't|shouldn't|won't|stop|"
                       r"revoke[ds]?|revoking|withdraw[ns]?|withdrew|rescind(?:ed)?|disallow(?:ed)?|"
                       r"forbid(?:den)?|anymore|longer)\b|\bno\s+(code|running|tests?|more)\b)", re.IGNORECASE)
# Wording that limits or excludes: such a sentence neither grants nor withdraws (the review model reads it).
_LIMIT = re.compile(r"\b(except|unless|other than|besides|without|but not|only if|if)\b", re.IGNORECASE)
_WITHDRAW = re.compile(r"\b(revoke[ds]?|revoking|withdraw[ns]?|withdrew|rescind(?:ed)?|take back|no longer|"
                       r"not allowed anymore|not approved anymore|disallow(?:ed)?|forbid(?:den)?)\b", re.IGNORECASE)
_SENTENCE = re.compile(r"(?<=[.!?;])\s+|\n+")


def source_identity(ref: str) -> str | None:
    """``host/owner/repo`` (lowercase, no ``.git``) for a clone URL or a reference in text, or ``None``.

    ``owner/repo`` alone is GitHub. ``..`` segments, whitespace and backslashes give ``None``."""
    if not isinstance(ref, str):
        return None
    ref = ref.strip().rstrip("/").rstrip(".,;:)!?\"'")
    if not ref or any(c.isspace() for c in ref) or "\\" in ref:
        return None
    m = _REF_RE.fullmatch(ref)
    if m is None:
        return None
    host = m.group("h1") or m.group("h2") or m.group("h3") or "github.com"
    path = m.group("p1") or m.group("p2") or m.group("p3") or m.group("p4")
    owner, repo = path.split("/", 1)
    repo = repo[:-4] if repo.lower().endswith(".git") else repo
    if not owner or not repo or ".." in (owner, repo) or owner.startswith(".") or repo.startswith("."):
        return None
    host = host.lower().removeprefix("www.")
    return f"{host}/{owner.lower()}/{repo.lower()}"


# --- download sources ---------------------------------------------------------------------------------
# A source is named the same way whether code is cloned from it or downloaded from it: GitHub (and its raw and
# codeload hosts) and the other forges give ``host/owner/repo``, so a release asset of a repo and a clone of
# that repo are one source; a few package hosts name the project in the first path segment; any other host is
# its own source (``host``). The host is parsed, never searched for: ``github.com.evil.example`` and
# ``github.com@evil.example`` are other hosts.

_GITHUB_HOSTS = frozenset({"github.com", "raw.githubusercontent.com", "codeload.github.com"})
_FORGE_HOSTS = frozenset({"gitlab.com", "codeberg.org", "bitbucket.org", "git.sr.ht", "gitea.com", "sr.ht"})
# host -> path prefix words skipped before the project name (the first segment after them names the project)
_PROJECT_HOSTS = {
    "pypi.org": ("project", "simple"), "registry.npmjs.org": (), "www.npmjs.com": ("package",),
    "npmjs.com": ("package",), "crates.io": ("crates", "api", "v1"), "static.crates.io": ("crates",),
    "sourceforge.net": ("projects",), "downloads.sourceforge.net": ("project",), "rubygems.org": ("gems",),
    "proxy.golang.org": (), "pkg.go.dev": (),
}
_HOST_RE = re.compile(r"[a-z0-9]([a-z0-9.-]*[a-z0-9])?")
_SEG_RE = re.compile(r"[\w.@~+-]+")
_NPM_SHORTHAND = re.compile(r"(github|gitlab|bitbucket|gist):([\w.-]+/[\w.-]+)", re.IGNORECASE)


def _identity(host: str, segments: list[str], keep: int, display: bool = False) -> str:
    return "/".join([host] + [s if display else s.lower() for s in segments[:keep]])


def url_source(ref: str, *, clone: bool = False, display: bool = False) -> str | None:
    """The source a URL downloads or clones from, or ``None`` when it names none.

    ``https://github.com/o/r/releases/download/v1/x``, ``https://raw.githubusercontent.com/o/r/main/x``,
    ``git+https://github.com/o/r.git@v1`` and ``git@github.com:o/r.git`` are all ``github.com/o/r``. On another
    forge it is ``host/owner/repo`` too. A package host names the project (``pypi.org/<name>``); every other
    host is the source by itself (``dl.example.com``). With ``clone`` (or a ``.git`` path, or an ``ssh``/``git``
    scheme) a ``host/owner/repo`` path is the repository whatever the host. With ``display`` the owner and
    repo keep their case (for a button); identities are compared in lowercase."""
    if not isinstance(ref, str):
        return None
    ref = ref.strip().rstrip(".,;:)!?\"'")
    if not ref or any(c.isspace() for c in ref) or "\\" in ref:
        return None
    m = _NPM_SHORTHAND.fullmatch(ref)
    if m:
        host = {"github": "github.com", "gist": "gist.github.com", "gitlab": "gitlab.com",
                "bitbucket": "bitbucket.org"}[m.group(1).lower()]
        return source_identity(f"https://{host}/{m.group(2)}")
    scp = re.fullmatch(r"[\w.-]+@(?P<h>[\w.-]+\.[a-z]{2,}):/?(?P<p>[\w.-]+/[\w.-]+?)(?:\.git)?/?", ref, re.IGNORECASE)
    if scp:
        return source_identity(f"https://{scp.group('h')}/{scp.group('p')}")
    if ref.lower().startswith("git+"):
        ref, clone = ref[4:], True
    try:
        parts = urlsplit(ref)
        host, port = parts.hostname, parts.port
    except ValueError:
        return None
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https", "ftp", "git", "ssh") or not host:
        return None
    host = host.lower().rstrip(".").removeprefix("www.")
    if not _HOST_RE.fullmatch(host) or host == "localhost" or ".." in host:
        return None
    if port and port != {"http": 80, "https": 443, "ftp": 21, "git": 9418, "ssh": 22}[scheme]:
        host = f"{host}:{port}"
    segments = [unquote(s) for s in parts.path.split("/") if s]
    if any(s in (".", "..") or not _SEG_RE.fullmatch(s) for s in segments):
        return None
    if segments and (clone or scheme in ("git", "ssh") or segments[-1].lower().split("@", 1)[0].endswith(".git")):
        clone = True
    if segments and clone:  # the last segment may carry ``@ref`` (pip) and ``.git``
        segments[-1] = segments[-1].split("@", 1)[0]
        if segments[-1].lower().endswith(".git"):
            segments[-1] = segments[-1][:-4]
    if host == "api.github.com" and segments[:1] == ["repos"]:
        host, segments = "github.com", segments[1:]
    if host in _GITHUB_HOSTS or host in _FORGE_HOSTS:
        host = "github.com" if host in _GITHUB_HOSTS else host
        if "-" in segments:  # GitLab: ``group/subgroup/project/-/releases``
            segments = segments[:segments.index("-")]
            return _identity(host, segments, len(segments), display) if len(segments) >= 2 else None
        return _identity(host, segments, 2, display) if len(segments) >= 2 and segments[1] else None
    skip = _PROJECT_HOSTS.get(host)
    if skip is not None:
        rest = segments
        while rest and rest[0] in skip:
            rest = rest[1:]
        if rest and rest[0].startswith("@") and len(rest) > 1:  # npm scope
            return _identity(host, rest, 2, display)
        return _identity(host, rest, 1, display)
    if clone and len(segments) >= 2:
        return _identity(host, segments, 2, display)
    return host


# Hosts a source named by the review model may be on: the forges and package hosts above. Any other host (a
# look-alike of one of these included) offers no button, so the model cannot make the card name a stranger.
_JUDGE_HOSTS = _GITHUB_HOSTS | _FORGE_HOSTS | frozenset(_PROJECT_HOSTS) | frozenset({"gist.github.com"})
_JUDGE_BAD = re.compile(r"[\s*?\[\]{}<>$`|;&\\,\"'^]")


def judge_source(text: str) -> tuple[str, str] | None:
    """``(identity, display)`` of a source the review model named (``github.com/owner/repo``, a clone URL,
    ``git@github.com:owner/repo.git``, ``pypi.org/<project>``), or ``None`` when it is not exactly one valid
    source: the host must be a known forge or package host (no look-alike, no port, no user part), the path
    must name an owner and a repo (a project on a package host), and nothing may be a wildcard, a variable or
    a list. The same naming as every other grant source (``url_source``), so the grant covers what a clone of
    or a download from that repo names."""
    if not isinstance(text, str):
        return None
    ref = text.strip()
    if not ref or len(ref) > 200 or not card_identity(ref):
        return None
    image = image_source(ref)
    if image is not None:
        return image
    if "://" not in ref and not re.match(r"[\w.-]+@", ref) and not _NPM_SHORTHAND.fullmatch(ref):
        ref = "https://" + ref
    ident = url_source(ref, clone=True)
    shown = url_source(ref, clone=True, display=True)
    if not ident or not shown:
        return None
    parts = ident.split("/")
    if parts[0] not in _JUDGE_HOSTS or len(parts) < 2 or (parts[0] in _GITHUB_HOSTS | _FORGE_HOSTS and len(parts) < 3):
        return None
    return ident, shown


_REGISTRIES = {"docker.io": "docker.io", "index.docker.io": "docker.io", "registry-1.docker.io": "docker.io",
               "registry.hub.docker.com": "docker.io", "hub.docker.com": "docker.io", "ghcr.io": "ghcr.io",
               "quay.io": "quay.io", "gcr.io": "gcr.io", "registry.k8s.io": "registry.k8s.io",
               "k8s.gcr.io": "k8s.gcr.io", "mcr.microsoft.com": "mcr.microsoft.com", "public.ecr.aws": "public.ecr.aws",
               "registry.gitlab.com": "registry.gitlab.com", "nvcr.io": "nvcr.io", "cgr.dev": "cgr.dev",
               "lscr.io": "lscr.io", "docker.elastic.co": "docker.elastic.co"}
_IMAGE_PATH = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*(?:/[a-z0-9]+(?:[._-][a-z0-9]+)*)+")
_IMAGE_TOOLS = frozenset({"docker", "podman", "nerdctl", "crane", "skopeo", "ctr", "buildah", "regctl", "oras"})


def image_source(ref: str) -> tuple[str, str] | None:
    """``(identity, display)`` of a container image on a known registry (``docker.io/hashicorp/tfe-agent``,
    ``docker://ghcr.io/o/i:tag``, ``https://hub.docker.com/r/o/i``), the tag and digest dropped; ``None`` for
    anything else (a registry that is not known, a bare ``owner/name``, a wildcard)."""
    if not isinstance(ref, str):
        return None
    ref = ref.strip().rstrip(".,;:)!?\"'")
    if not ref or len(ref) > 300 or _JUDGE_BAD.search(ref):
        return None
    for scheme in ("docker://", "oci://", "https://", "http://"):
        if ref.lower().startswith(scheme):
            ref = ref[len(scheme):]
    ref = ref.split("@", 1)[0]
    host, _, path = ref.partition("/")
    registry = _REGISTRIES.get(host.lower())
    if registry is None or not path:
        return None
    if host.lower() == "hub.docker.com":
        segs = [s for s in path.split("/") if s]
        path = "/".join(segs[1:3]) if segs[:1] in (["r"], ["repository"]) else ("library/" + segs[1] if segs[:1] == ["_"] else "")
    last = path.rsplit("/", 1)
    if ":" in last[-1]:
        path = path[: len(path) - len(last[-1])] + last[-1].split(":", 1)[0]
    path = path.strip("/")
    if registry == "docker.io" and "/" not in path:
        path = "library/" + path
    if not _IMAGE_PATH.fullmatch(path.lower()) or ".." in path:
        return None
    return f"{registry}/{path.lower()}", f"{registry}/{path}"


def bare_image_source(text: str, commands: Iterable[str]) -> tuple[str, str] | None:
    """``(identity, display)`` for an image the review model named as ``owner/name`` (or ``name``) without a
    registry, when a container tool command of the session (``docker pull``, ``docker save``, ``crane export``,
    ``skopeo copy``) names exactly one image with that path; never a guess."""
    want = (text or "").strip().lower().split("@", 1)[0]
    if ":" in want.rsplit("/", 1)[-1]:
        want = want.rsplit(":", 1)[0]
    if not want or not re.fullmatch(r"[a-z0-9][\w.-]*(?:/[\w.-]+)*", want) or ".." in want:
        return None
    found: dict[str, str] = {}
    from tools.approval_automode import _shell_units, _image_export
    for command in commands:
        for words in _shell_units(command):
            prog, args = os.path.basename(words[0]), words[1:]
            if prog not in _IMAGE_TOOLS:
                continue
            export = _image_export(prog, args)
            hit = image_source(export[0]) if export else _container_operand(prog, args)
            if hit and hit[0].split("/", 1)[1] in (want, "library/" + want):
                found[hit[0]] = hit[1]
    return next(iter(found.items())) if len(found) == 1 else None


def shared_host(host: str) -> bool:
    return host in _JUDGE_HOSTS or host in _REGISTRIES


def forge_repo(url: str) -> str | None:
    """The ``host/owner/repo`` identity of a URL on a known forge (GitHub, GitLab, Codeberg, ...: an archive, a
    release asset, a clone URL), or ``None`` for every other host, a package host included. A tree unpacked from
    an archive is that repo's code only when the archive came from there."""
    ident = url_source(url) if isinstance(url, str) else None
    parts = (ident or "").split("/")
    if len(parts) >= 3 and parts[0] in _GITHUB_HOSTS | _FORGE_HOSTS and all(parts):
        return ident
    return None


_BARE_REPO = re.compile(r"[\w.-]+/[\w.-]+")


def bare_repo_source(text: str, fetched: list[str]) -> tuple[str, str] | None:
    """``(identity, display)`` for a source the review model named as ``owner/repo`` without a host, when exactly
    one forge repo the session fetched (``fetched``: clone and download URLs) has that owner and repo; never a
    guess: no match, two forges, or a wildcard give ``None``."""
    ref = text.strip() if isinstance(text, str) else ""
    if not _BARE_REPO.fullmatch(ref) or ".." in ref.split("/"):
        return None
    want = ref.lower()
    found: dict[str, str] = {}
    for url in fetched:
        ident = forge_repo(url)
        if ident and ident.split("/", 1)[1] == want:
            found[ident] = forge_repo_display(url) or ident
    return next(iter(found.items())) if len(found) == 1 else None


def forge_repo_display(url: str) -> str | None:
    return url_source(url, display=True) if forge_repo(url) else None


def fetch_identity(ref: str) -> str | None:
    """The identity of a source a command or a clone names (see ``url_source``)."""
    return url_source(ref)


def covers(grants: Any, ref: str) -> bool:
    """Whether a grant covers the source ``ref`` names: its identity, by either reading, is granted."""
    image = image_source(ref) if isinstance(ref, str) and ref.startswith("docker://") else None
    ids = {image[0]} if image else {i for i in (url_source(ref), source_identity(ref)) if i}
    return bool(ids & set(grants))


_HTTP_VALUES = frozenset({
    '-d', '--data', '--data-raw', '--data-ascii', '--data-binary', '--data-urlencode', '--json',
    '-H', '--header', '-F', '--form', '--form-string', '-X', '--request', '-T', '--upload-file',
    '-u', '--user', '-x', '--proxy', '-e', '--referer', '-A', '--user-agent', '-b', '--cookie',
    '-c', '--cookie-jar', '--post-data', '--post-file', '--body-data', '--body-file', '--method',
    '--output-dir', '--directory-prefix', '-P', '-o', '--output', '--output-document', '-K', '--config',
})


def _operands(args, values):
    words = iter(args)
    for word in words:
        if word == '--':
            yield from words
            break
        if word in values:
            next(words, None)
        elif not word.startswith('-'):
            yield word


def _container_operand(prog, args):
    if prog not in ('docker', 'podman', 'nerdctl') or not args or args[0] not in ('run', 'create', 'pull'):
        return None
    values = {'--name', '--entrypoint', '-e', '--env', '--env-file', '-v', '--volume', '--mount',
              '-p', '--publish', '--network', '-w', '--workdir', '-u', '--user', '--platform', '--pull'}
    ref = next(_operands(args[1:], values), '')
    if not ref or '://' in ref:
        return None
    if '/' not in ref or '.' not in ref.split('/')[0]:
        ref = 'docker.io/' + ref
    return image_source(ref)


def download_urls(prog: str, args: list[str]) -> list[str]:
    """Transfer operands only. An HTTP body, referrer, proxy, etc. is not a download target."""
    values = _HTTP_VALUES | ({'-O'} if prog == 'wget' else set())
    options = []
    for word in args:
        if prog == 'curl' and re.fullmatch(r'-[fsSLkIvq]+[dHFexuATocX]', word):
            word = '-' + word[-1]  # short options clustered before a value-taking flag
        options.append(word.removeprefix('--url='))
    return [w for w in _operands(options, values) if re.match(r'(?:https?|ftp)://', w, re.IGNORECASE)]


def command_sources(command: str, *, saved_only: set | None = None) -> list[tuple[str, str | None]]:
    """Source operands of fetch/install operations. Unknown targets remain unknown for grant checks."""
    from tools.approval_automode import (_shell_steps, _SHELLS, _CLONE_OPTS_WITH_VALUE,
                                         _INSTALLERS, _INSTALL_VERBS, _VALUE_FLAGS)
    out = {}
    saved_refs, streamed = set(), set()
    steps = list(_shell_steps(command))
    for i, (words, op) in enumerate(steps):
        prog, args = os.path.basename(words[0]), words[1:]
        if prog in ('python', 'python3') and args[:2] == ['-m', 'pip']:
            prog, args = 'pip', args[2:]
        if prog in ('curl', 'wget'):
            sink = steps[i + 1][0] if op == '|' and i + 1 < len(steps) else []
            runs = sink and os.path.basename(sink[0]) in _SHELLS | {'python', 'python3', 'perl', 'ruby', 'node', 'tar'}
            runs = runs and '-c' not in sink and not any(not w.startswith('-') for w in sink[1:])
            saved = '>' in args or prog == 'wget' and not any(w.endswith('O-') for w in args) or any(
                w in ('--output', '--output-document', '--remote-name') or w.startswith(('--output=', '--output-document='))
                or re.fullmatch(r'-[a-zA-Z]*[oO]', w) for w in args)
            if runs or saved:
                for ref in download_urls(prog, args):
                    (streamed if runs else saved_refs).add(ref)
                    out[ref] = url_source(ref)
        elif prog in ('git', 'gh'):
            rest = _operands(args, _CLONE_OPTS_WITH_VALUE | {'-C', '--git-dir', '--work-tree', '--config-env'})
            verb = next(rest, '')
            if prog == 'gh':
                if verb != 'repo' or next(rest, '') != 'clone':
                    continue
            elif verb not in ('clone', 'fetch', 'pull'):
                continue
            ref = next(rest, '')
            if prog == 'gh' and source_identity(ref):
                ref = 'https://github.com/' + ref if ref.count('/') == 1 else ref
            if ref and (url_source(ref, clone=True) or '$' in ref or '://' in ref):
                out[ref] = url_source(ref, clone=True)
        elif prog in ('docker', 'podman', 'nerdctl'):
            image = _container_operand(prog, args)
            if image:
                out['docker://' + image[1]] = image[0]
        elif prog in _INSTALLERS:
            if prog in ('npm', 'pnpm', 'yarn', 'bun') and args[:1] == ['run']:
                continue
            if prog not in ('npx', 'bunx', 'uvx'):
                if not args or args[0] not in _INSTALL_VERBS:
                    continue
                args = args[2:] if args[0] in ('pip', 'tool') else args[1:]
            for ref in _operands(args, _VALUE_FLAGS):
                if '://' in ref or _NPM_SHORTHAND.fullmatch(ref) or ref.startswith('git@'):
                    out[ref] = url_source(ref)
                elif prog == 'go' and re.fullmatch(r'[\w.-]+\.[a-z]+/[\w.-]+/[\w./-]+(?:@[\w.-]+)?', ref):
                    out[ref] = url_source('https://' + ref.split('@')[0], clone=True)
                elif prog in ('npm', 'npx', 'pnpm', 'yarn', 'bun', 'bunx') and re.fullmatch(r'[\w-][\w.-]*/[\w-][\w.-]*(?:#[\w./-]+)?', ref):
                    out[ref] = source_identity('github.com/' + ref.split('#')[0])
    if saved_only is not None:
        saved_only.update(saved_refs - streamed)
    return list(out.items())


def sources_in(text: str) -> list[str]:
    """Repository identities a piece of user text names, in order."""
    found: list[str] = []
    for m in _REF_RE.finditer(text or ""):
        ident = source_identity(m.group(0))
        if ident and ident not in found:
            found.append(ident)
    return found


def _sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE.split(text or "") if s.strip()]


def events_of_text(text: str) -> list[tuple[str, str | None]]:
    """``(kind, source)`` events one user message makes: ``("grant", src)`` or ``("withdraw", src|None)``
    (``None`` withdraws every grant of the chat). A question grants nothing."""
    # Every review scans each user message of the whole chat again: a text is scanned once.
    return list(_events_of_text(text or ""))


@functools.lru_cache(maxsize=4096)
def _events_of_text(text: str) -> tuple[tuple[str, str | None], ...]:
    out: list[tuple[str, str | None]] = []
    for sentence in _sentences(text):
        srcs = sources_in(sentence)
        negated = bool(_NEGATION.search(sentence))
        if srcs:
            if negated:
                if _RUN.search(sentence) or _PERMIT.search(sentence):
                    out.extend(("withdraw", s) for s in srcs)
                continue
            if sentence.rstrip().endswith("?") or _LIMIT.search(sentence):
                continue
            if _RUN.search(sentence) and _PERMIT.search(sentence):
                out.extend(("grant", s) for s in srcs)
        elif _WITHDRAW.search(sentence) and re.search(r"\b(approv|grant|permission|allow|run|code)", sentence, re.IGNORECASE):
            out.append(("withdraw", None))
    return tuple(out)


def _key(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, default=str).encode()).hexdigest()[:16]


def message_events(rows: Iterable[tuple[float | None, str]]) -> list[dict]:
    """Events from user-authored texts ``(timestamp, text)`` in chat order. A row without a time takes the
    time of the row before it, so order holds."""
    out: list[dict] = []
    last = 0.0
    for ts, text in rows:
        ts = float(ts) if isinstance(ts, (int, float)) and ts > 0 else last
        last = ts
        for kind, src in events_of_text(text):
            out.append({"kind": kind, "source": src, "at": ts, "via": "message",
                        "words": text[:600], "key": _key(kind, src, ts, text)})
    return out


def active_grants(events: Iterable[dict]) -> dict[str, dict]:
    """``source -> the grant event`` still in force after the events in time order."""
    state: dict[str, dict] = {}
    for ev in sorted(events, key=lambda e: (e.get("at") or 0.0, e.get("seq", 0))):
        src = ev.get("source")
        if ev.get("kind") == "grant" and src:
            state[src] = ev
        elif ev.get("kind") == "withdraw":
            if src is None:
                state.clear()
            else:
                state.pop(src, None)
    return state


# --- store ------------------------------------------------------------------------------------------------

def _tip(store, session_id: str) -> str:
    try:
        return store.lineage.tip(session_id) or session_id
    except Exception:
        return session_id


def _lineage(store, session_id: str) -> list[str]:
    """Every session of the chat's compression chain (*store* is the storage interface handle)."""
    tip = _tip(store, session_id)
    try:
        ids = list(store.lineage.lineage(tip))
    except Exception:
        ids = []
    for sid in (session_id, tip):
        if sid not in ids:
            ids.append(sid)
    return ids


def stored_events(db, session_id: str) -> list[dict]:
    """The grant events recorded for the chat (every session of its compression chain)."""
    out: list[dict] = []
    if db is None or not session_id:
        return out
    for sid in _lineage(db, session_id):
        try:
            raw = db.state_meta.get(META_PREFIX + sid)
            items = json.loads(raw) if raw else []
        except Exception as exc:
            logger.debug("approval grants of %s unreadable: %s", sid, exc)
            continue
        out.extend(e for e in items if isinstance(e, dict) and e.get("kind") in ("grant", "withdraw"))
    return out


def record_events(db, session_id: str, events: list[dict]) -> int:
    """Add events not recorded yet (by key) to the chat's current session. Returns how many were added."""
    if db is None or not session_id or not events:
        return 0
    known = {e.get("key") for e in stored_events(db, session_id)}
    new = [e for e in events if e.get("key") not in known]
    if not new:
        return 0
    tip = _tip(db, session_id)
    try:
        raw = db.state_meta.get(META_PREFIX + tip)
        items = json.loads(raw) if raw else []
        items = [e for e in items if isinstance(e, dict)] + new
        db.state_meta.set(META_PREFIX + tip, json.dumps(items[-_MAX_EVENTS:]))
    except Exception as exc:
        logger.warning("Smart approval: could not record a chat grant for %s: %s", tip, exc)
        return 0
    for ev in new:
        logger.info("Smart approval: chat %s %s %s (%s)", tip, ev["kind"], ev.get("source") or "all", ev.get("via"))
    return len(new)


def card_identity(ref: str) -> str | None:
    """Parse one complete card identity, never an arbitrary URL prefix or a list."""
    if not isinstance(ref, str):
        return None
    ref = ref.strip()
    if not ref or len(ref) > 300 or _JUDGE_BAD.search(ref) or '#' in ref or ref.count('://') > 1:
        return None
    if ref.lower().endswith(('.insteadof', '.pushinsteadof')):
        return None
    if '://' in ref:
        if not ref.startswith(('https://', 'http://', 'git://', 'ssh://', 'docker://', 'oci://')):
            return None
        ref = ref.split('://', 1)[1].rstrip('/')
    if ref.startswith('git@'):
        ref = ref[4:].replace(':', '/', 1)
    host, *path = ref.lower().split('/')
    if host in _REGISTRIES:
        image = image_source(ref)
        return image[0] if image and re.fullmatch(r'[\w./-]+(?::[\w.-]+)?(?:@sha256:[\da-f]{64})?', ref) else None
    if '.' not in host and len(path) == 1:
        return source_identity(ref) if re.fullmatch(r'[\w.-]+/[\w.-]+', ref) else None
    name, sep, port = host.partition(':')
    if sep and (not re.fullmatch(r'[0-9]{1,5}', port) or not 0 < int(port) <= 65535):
        return None
    if name == 'localhost' or not all(re.fullmatch(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?', s) for s in name.split('.')):
        return None
    if any(not re.fullmatch(r'[\w~+-][\w.~+-]*', part.removeprefix('@') if i == 0 and host in _PROJECT_HOSTS else part)
           or part.endswith('.') for i, part in enumerate(path)):
        return None
    if host in _PROJECT_HOSTS:
        if not path or len(path) != (2 if path[0].startswith('@') else 1):
            return None
    elif path or host in _JUDGE_HOSTS:
        if len(path) != 2 and not (host == 'gitlab.com' and len(path) > 2):
            return None
        path[-1] = path[-1].removesuffix('.git')
        if not path[-1]:
            return None
    return '/'.join([host, *path])


def _card_words(src: str, where: str) -> str:
    return (f"I allow code from {src} to run {where}: a clone of it, a download from it, a package installed "
            f"from it, an image pulled from it and files unpacked from it. Nothing else is allowed by this: code "
            f"from any other source, a file on this machine, a package from a registry, or a command that pipes a "
            f"download into a shell.")


def scope_grant_event(src: str, scope: str) -> dict:
    """The grant event of a card answer the approval state holds: ``always`` (``code_source:<src>`` in
    command_allowlist) or ``session`` (this chat's session approvals)."""
    where = "in every chat and its subagents" if scope == "always" else "in this chat and its subagents"
    return {"kind": "grant", "source": src, "at": 0.0, "via": "card", "scope": scope,
            "words": _card_words(src, where) + (" (Always allow on an approval card)" if scope == "always" else ""),
            "key": _key("scope", scope, src)}


def record_card_grant(db, session_id: str, sources: str | Iterable[str]) -> list[dict]:
    """The approval card choice \"Allow code from <source> in this chat\": one grant per source (an identity such as
    ``github.com/o/r``, or a URL). Returns the events recorded."""
    if isinstance(sources, str):
        sources = [sources]
    if db is None or not session_id:
        return []
    now = time.time()
    events = []
    for ref in sources:
        src = card_identity(ref)
        if src:
            events.append({"kind": "grant", "source": src, "at": now, "via": "card",
                           "words": _card_words(src, "in this chat and its subagents"),
                           "key": _key("card", src, now)})
    if not events:
        return []
    return events if record_events(db, session_id, events) else []

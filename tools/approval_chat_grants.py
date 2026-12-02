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


# --- one normalizer --------------------------------------------------------------------------------------------
# Every place that compares a source (a trusted_sources entry, a stored grant, an allowlist entry, the review
# model's source, a card's text, a command's package argument) reads it through ``normalize_source``, so a spelling
# can never decide whether two names are the same source.

_SCHEME = re.compile(r"[a-z][a-z0-9+.-]*://", re.IGNORECASE)
_SCP = re.compile(r"[\w.-]+@(?P<h>[\w.-]+\.[a-z]{2,}):/?(?P<p>[\w.~+-][\w.@~+/-]*)", re.IGNORECASE)
_DEFAULT_PORTS = frozenset({"21", "22", "80", "443", "9418"})
_NOT_A_SOURCE = re.compile(r"[\s*?\[\]{}<>$`|;&\\,\"'^]")
_MIRRORS = {"raw.githubusercontent.com": "github.com", "codeload.github.com": "github.com",
            "gist.githubusercontent.com": "gist.github.com"}


def normalize_source(ref: Any) -> str | None:
    """The canonical form of a source, or ``None`` when ``ref`` names none: lowercase ``host/path`` with the scheme
    (``git+`` and ``docker://`` too), ``user@``, ssh ``host:`` form, default port, ``www.``, ``.git``, ``@version``,
    ``:tag``, ``#ref``, ``?query`` and trailing slash removed; ``github:o/r`` and a bare ``o/r`` are GitHub; GitHub's
    raw, codeload and API hosts are ``github.com``; Docker Hub's hosts are ``docker.io``. The path stays whole
    (``github.com/o/r/cmd/x``): :func:`source_matches` compares by path prefix."""
    if not isinstance(ref, str):
        return None
    text = ref.strip().strip("'\"").rstrip(".,;:)!?\"'").rstrip("/")
    if not text or len(text) > 400:
        return None
    short = _NPM_SHORTHAND.fullmatch(text)
    if short:
        host = {"github": "github.com", "gist": "gist.github.com", "gitlab": "gitlab.com",
                "bitbucket": "bitbucket.org"}[short.group(1).lower()]
        text, scheme = f"{host}/{short.group(2)}", True
    else:
        if text.lower().startswith("git+"):
            text = text[4:]
        scheme = bool(_SCHEME.match(text))
        text = _SCHEME.sub("", text, count=1)
        scp = None if scheme else _SCP.fullmatch(text)
        if scp:
            text, scheme = f"{scp.group('h')}/{scp.group('p')}", True
    text = re.split(r"[?#]", text, maxsplit=1)[0].rstrip("/")
    if not text or _NOT_A_SOURCE.search(text):
        return None
    head, _, rest = text.partition("/")
    head = head.rsplit("@", 1)[-1] if "@" in head else head
    host, _, port = head.partition(":")
    host = host.lower().rstrip(".")
    segments = [unquote(s) for s in rest.split("/") if s]
    if not scheme and "." not in host and segments:  # a bare ``owner/repo`` is GitHub's
        host, port, segments = "github.com", "", [head] + segments
    host = host.removeprefix("www.")
    if not _HOST_RE.fullmatch(host) or "." not in host:
        return None
    segments = [s.split("@", 1)[0] if "@" in s and not s.startswith("@") else s for s in segments]
    registry = _REGISTRIES.get(host)
    if registry is not None and segments and ":" in segments[-1]:  # an image's ``:tag``
        segments[-1] = segments[-1].split(":", 1)[0]
    if any(s in (".", "..") or not _SEG_RE.fullmatch(s) for s in segments):
        return None
    if segments and segments[-1].lower().endswith(".git"):
        segments[-1] = segments[-1][:-4]
    host = _MIRRORS.get(host, host)
    if host == "api.github.com" and segments[:1] == ["repos"]:
        host, segments = "github.com", segments[1:]
    if registry is not None:
        host = registry
        if host == "docker.io" and len(segments) == 1:
            segments = ["library"] + segments
    elif port and port not in _DEFAULT_PORTS and port.isdigit():
        host = f"{host}:{port}"
    return "/".join([host] + [s.lower() for s in segments])


def _aliases(norm: str) -> set[str]:
    """A GitHub repo and its ``ghcr.io`` image are one source."""
    out = {norm}
    if norm.startswith("ghcr.io/"):
        out.add("github.com/" + norm[len("ghcr.io/"):])
    elif norm.startswith("github.com/"):
        out.add("ghcr.io/" + norm[len("github.com/"):])
    return out


def source_matches(prefix: str, norm: str, *, strict: bool = False) -> bool:
    """Whether the normalized source ``norm`` is ``prefix`` or lies under it (on a path-segment boundary; GitHub
    and ghcr.io names are alike). ``strict``: only a source under ``prefix``, never ``prefix`` itself."""
    if not prefix or not norm:
        return False
    for p in _aliases(prefix):
        for n in _aliases(norm):
            if n.startswith(p + "/") or (n == p and not strict):
                return True
    return False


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
    if not _HOST_RE.fullmatch(host) or "." not in host:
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
    if not ref or len(ref) > 200 or _JUDGE_BAD.search(ref.rstrip(".")):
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
    for command in commands:
        words = re.split(r"[\s;&|()]+", command or "")
        for i, word in enumerate(words):
            if os.path.basename(word) not in _IMAGE_TOOLS:
                continue
            for arg in words[i + 1:i + 12]:
                if not arg or arg.startswith("-"):
                    continue
                cand = arg.strip("'\"")
                if "/" not in cand.split(":", 1)[0] or "." not in cand.split("/", 1)[0]:
                    cand = "docker.io/" + cand
                hit = image_source(cand)
                if hit and (hit[0].split("/", 1)[1] == want or hit[0].split("/", 1)[1] == "library/" + want):
                    found[hit[0]] = hit[1]
    return next(iter(found.items())) if len(found) == 1 else None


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


def source_key(ref: Any) -> str | None:
    """The grant identity of a source: its canonical form (:func:`normalize_source`), cut to ``host/owner/repo``
    on a forge (``github.com/o/r/cmd/x`` is the repo ``github.com/o/r``) and to the project on a package host."""
    norm = normalize_source(ref)
    if norm is None:
        return None
    host = norm.split("/", 1)[0]
    if host in _GITHUB_HOSTS or host in _FORGE_HOSTS or host == "gist.github.com":
        return url_source("https://" + norm, clone=True) or norm
    if host in _PROJECT_HOSTS and isinstance(ref, str) and _SCHEME.match(ref.strip()):
        return url_source(ref) or norm
    return norm


def covers(grants: Any, ref: str) -> bool:
    """Whether a grant covers the source ``ref`` names: a grant (or trusted prefix) equal to the source or above it
    on a path-segment boundary, by any reading of the reference (canonical form, forge identity, image)."""
    image = image_source(ref) if isinstance(ref, str) and ref.startswith("docker://") else None
    ids = {image[0]} if image else {i for i in (url_source(ref), source_identity(ref)) if i}
    norm = normalize_source(ref)
    if norm:
        ids.add(norm)
    key = source_key(ref)
    if key:
        ids.add(key)
    for grant in grants:
        gn = normalize_source(grant) or (grant.lower() if isinstance(grant, str) else "")
        if any(source_matches(gn, i) for i in ids):
            return True
    return False


_CMD_URL = re.compile(
    r"(?:git\+)?(?:https?|ssh|git|ftp)://[^\s'\"<>|;&`)(\\]+"
    r"|\b[\w.-]+@[\w.-]+\.[a-z]{2,}:/?[\w.-]+/[\w.-]+"
    r"|\b(?:github|gitlab|bitbucket|gist):[\w.-]+/[\w.-]+", re.IGNORECASE)
_PKG_CMD = re.compile(r"\b(?:npm|pnpm|yarn|bun)\s+(?:install|i|add|exec|dlx|x)\b|\bnpx\b|\bgo\s+(?:install|run|get)\b")


def command_sources(command: str) -> list[tuple[str, str | None]]:
    """``(reference, identity)`` for each remote source a shell command or script names: URLs (``https``,
    ``git+https``, ``ssh``, ``ftp``), ``git@host:owner/repo``, ``github:owner/repo``, and for ``npm install`` and
    ``go install`` the ``owner/repo`` and ``host/owner/repo`` shorthands. Order of appearance, no repeats. The
    identity is ``None`` when the reference names no source (a URL built from a variable)."""
    out: list[tuple[str, str | None]] = []
    seen: set[str] = set()

    def add(ref: str, ident: str | None) -> None:
        if ref not in seen:
            seen.add(ref)
            out.append((ref, ident))

    text = command or ""
    for m in _CMD_URL.finditer(text):
        ref = m.group(0).rstrip(".,;:!?\"'")
        add(ref, url_source(ref))
    for segment in re.split(r"&&|\|\||;|\||\n", text):
        golike = re.match(r"\s*go\s+(?:install|run|get)\b", segment)
        if not (golike or _PKG_CMD.search(segment)):
            continue
        for word in (w.strip("'\"") for w in segment.split()):
            if word.startswith(("-", ".", "/", "~", "$")) or "://" in word or ":" in word:
                continue
            if golike:  # go install host/owner/repo/cmd@version
                if re.fullmatch(r"[a-z0-9][a-z0-9.-]*\.[a-z]{2,}/[\w.-]+/[\w.-]+(?:/[\w./-]*)?(?:@[\w.-]+)?", word, re.IGNORECASE):
                    add(word, url_source("https://" + word.split("@")[0], clone=True))
            elif re.fullmatch(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*(?:#[\w./-]+)?", word):  # npm: owner/repo is GitHub
                add(word, source_identity("github.com/" + word.split("#")[0]))
    return out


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


_REVOKE = re.compile(r"\b(stop\s+(?:allowing|approving|permitting|authori[sz]ing)|no\s+longer\s+(?:allow\w*|approv\w*|permit\w*)|"
                    r"revok\w+|withdr(?:aw\w*|ew)|rescind\w*|disallow\w*|forbid\w*|"
                    r"(?:do\s*n['\u2019]?t|do\s+not)\s+(?:allow|approve|permit))\b", re.IGNORECASE)
_PERMISSION_NOUN = re.compile(r"\b(approv\w*|grants?|permission|allow\w*|permit\w*|consent|authori[sz]\w*)\b", re.IGNORECASE)


def _named_in(sentence: str, known: Iterable[str]) -> list[str]:
    """The granted sources whose repository name (the last path segment, at least 3 characters) the sentence says."""
    out = []
    for src in known:
        name = src.rstrip("/").rsplit("/", 1)[-1]
        if len(name) >= 3 and re.search(rf"(?<![\w./-]){re.escape(name)}(?![\w/-])", sentence, re.IGNORECASE):
            out.append(src)
    return out


def events_of_text(text: str, known: Iterable[str] = ()) -> list[tuple[str, str | None]]:
    """``(kind, source)`` events one message the user typed makes: ``(\"grant\", src)`` or ``(\"withdraw\", src|None)``
    (``None`` withdraws every grant of the chat). A question grants nothing. A withdrawal is an explicit revocation:
    a negated run or permission that names a source, a revoking verb (``stop allowing``, ``revoke``, ``no longer
    approve``) that names a granted source by its repository name (``known``: the granted sources), or one that
    names a permission (``I revoke the approval``) and no source. ``never install anything`` and ``this no longer
    needs to run`` withdraw nothing."""
    out: list[tuple[str, str | None]] = []
    known = list(known)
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
                known.extend(s for s in srcs if s not in known)
            continue
        if sentence.rstrip().endswith("?") or not _REVOKE.search(sentence) and not _WITHDRAW.search(sentence):
            continue
        named = _named_in(sentence, known) if _REVOKE.search(sentence) else []
        if named:
            out.extend(("withdraw", s) for s in named)
        elif _WITHDRAW.search(sentence) and _PERMISSION_NOUN.search(sentence):
            out.append(("withdraw", None))
    return out


def _key(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, default=str).encode()).hexdigest()[:16]


def message_events(rows: Iterable[tuple[float | None, str]], known: Iterable[str] = ()) -> list[dict]:
    """Events from the texts the user typed ``(timestamp, text)`` in chat order. A row without a time takes the
    time of the row before it, so order holds. ``known``: the sources already granted (a withdrawal may name one
    by its repository name)."""
    out: list[dict] = []
    last = 0.0
    seen = list(known)
    for ts, text in rows:
        ts = float(ts) if isinstance(ts, (int, float)) and ts > 0 else last
        last = ts
        for kind, src in events_of_text(text, seen):
            src = (source_key(src) or src) if src else src
            if kind == "grant" and src and src not in seen:
                seen.append(src)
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
        for e in items:
            if isinstance(e, dict) and e.get("kind") in ("grant", "withdraw"):
                src = e.get("source")  # stored before the one normalizer: read in its canonical form
                out.append({**e, "source": source_key(src) or src} if isinstance(src, str) and src else e)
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
    """The identity a card's source names: an identity already (``github.com/o/r``, ``dl.example.com``,
    ``docker.io/o/i``), or a URL, ``owner/repo`` or Go module reference, in the one canonical form."""
    if not isinstance(ref, str):
        return None
    ref = ref.strip()
    image = image_source(ref)
    if image is not None:
        return image[0]
    if not ref or any(c.isspace() for c in ref) or "," in ref:
        return None
    return source_key(ref)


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

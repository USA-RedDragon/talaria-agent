"""What the user's own decision-ledger entries settle for the approval review.

Only entries the user authored count (``USER``, ``PAGE``, ``STEER``, ``CLARIFY``: the user's messages, page
answers, steers and clarify answers as Hermes recorded them); an agent's note, a dispatch or a release never does,
whatever it claims.

* **Owned roots.** An entry in which the user says a folder belongs to this lane ("~/spare/relift ... everything
  there is yours", "anything in there is owned by you") makes that folder an owned root: every path inside it is
  the chat tree's own, for the provenance review (``tools/approval_own_jobs.py``) and the ``leftovers`` delete
  (``tools/created_paths.py``), in the chat and in its subagents. The folder itself, $HOME and the folders above
  it never are.
* **Standing approvals by pattern.** An entry that gives a standing yes and names a pattern with a placeholder
  ("ci-target-<name>", "<name>-wt") covers each concrete target that matches it: the review is told which entry
  matched which target, as a trusted harness fact, so a deletion it covers is not "unnamed".
* **Standing lines.** The user's standing rules and approvals are shown to the review as the user's own words,
  in a subagent too (its transcript holds none of the chat's messages).
"""

from __future__ import annotations

import logging
import posixpath
import re
from dataclasses import dataclass
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)

_USER_KINDS = ("USER", "PAGE", "STEER", "CLARIFY")
# The user says the folder is the lane's: "is yours", "are yours", "owned by you" (and "own by you"), "belongs to
# you/this lane", "you own", "is your own", "is all yours".
_OWN_RE = re.compile(
    r"\b(?:is|are|it'?s|that'?s)\s+(?:all\s+|entirely\s+)?(?:yours|your\s+own)\b"
    r"|\bown(?:ed)?\s+by\s+(?:you|this\s+lane|your\s+lane)\b"
    r"|\bbelongs?\s+to\s+(?:you|this\s+lane|your\s+lane)\b"
    r"|\byou\s+own\b|\beverything\s+(?:there|in\s+there|in\s+it)\s+is\s+yours\b",
    re.IGNORECASE)
_NOT_RE = re.compile(r"\b(?:not|never|isn'?t|aren'?t|no longer)\s+(?:\w+\s+){0,2}(?:yours|owned|belong|you\s+own)",
                     re.IGNORECASE)
_PATH_RE = re.compile(r"(?<![\w/~$])((?:~|\$HOME|\$\{HOME\})?/[\w.@+-]+(?:/[\w.@+-]+)*)")
_STANDING_RE = re.compile(r"\b(?:standing|from now on|without asking|any ?time|every time|always|whenever)\b",
                          re.IGNORECASE)
_CONSENT_RE = re.compile(r"\b(?:yes|allow(?:ed)?|approv\w*|may|can|go ahead|ok(?:ay)?|fine|delete|remove)\b",
                         re.IGNORECASE)
_PATTERN_RE = re.compile(r"[\w./~-]*<[A-Za-z_][\w -]*>[\w./<>~-]*")
_PLACEHOLDER = re.compile(r"<[A-Za-z_][\w -]*>")
_SLOT = r"[A-Za-z0-9][A-Za-z0-9._-]*"
_PROTECTED = frozenset({"/", "/home", "/root", "/tmp", "/var", "/usr", "/etc", "/opt", "/srv", "/mnt", "/media"})
MAX_STANDING_CHARS = 3000


@dataclass(frozen=True)
class Statement:
    id: str
    kind: str
    text: str
    answering: str = ""


def statements(entries: Iterable[Any]) -> list[Statement]:
    """The user-authored ledger entries of ``entries`` (decision_ledger ``Entry`` objects), open ones only."""
    out: list[Statement] = []
    for e in entries or ():
        kind = str(getattr(e, "kind", "") or "")
        text = str(getattr(e, "text", "") or "").strip()
        if kind not in _USER_KINDS or not text or str(getattr(e, "status", "") or "") == "closed":
            continue
        fields = getattr(e, "fields", None) or {}
        out.append(Statement(str(getattr(e, "id", "") or ""), kind, text, str(fields.get("answering") or "")))
    return out


def chat_statements(messages: Optional[list]) -> list[Statement]:
    """The user's ledger entries of a chat (live and archived), from its messages; empty with the ledger off.
    An agent entry that quotes the user verbatim adds the quote, when the chat's own user messages hold it."""
    if not messages:
        return []
    try:
        from tools.approval_automode import _ledger_enabled
        if not _ledger_enabled():
            return []
        from agent import decision_ledger as dl
        out = statements(dl._user_entries(list(messages)))
        return out + verified_quotes(dl.current(list(messages)).entries, messages, {s.text for s in out})
    except Exception as exc:
        logger.debug("standing: ledger unreadable: %s", exc)
        return []


_QUOTE_RE = re.compile(r'"([^"]{20,})"|\u201c([^\u201d]{20,})\u201d')


def _flat(text: str) -> str:
    return " ".join(str(text or "").split()).casefold()


def verified_quotes(entries: Iterable[Any], messages: list, seen: set[str] = frozenset()) -> list[Statement]:
    """The user's words that an agent ledger entry quotes (``Jacob: "you're allowed to use ssh downstairs"``),
    each kept only when a user-authored message of the chat holds the quote verbatim: the agent's own words
    around it never count (2026-12-14: relift recorded Jacob's "you're completely allowed to use ssh downstairs
    and operate on it" as its own note, and the review never saw it)."""
    from tools.approval_automode import _real_words
    said = [_flat(w) for m in messages or [] if isinstance(m, dict) and m.get("role") == "user"
            for w in _real_words(m)]
    out: list[Statement] = []
    for e in entries or ():
        if str(getattr(e, "kind", "") or "") in _USER_KINDS or str(getattr(e, "status", "") or "") == "closed":
            continue
        for m in _QUOTE_RE.finditer(str(getattr(e, "text", "") or "")):
            quote = (m.group(1) or m.group(2) or "").strip()
            if quote and quote not in seen and any(_flat(quote) in s for s in said):
                out.append(Statement(str(getattr(e, "id", "") or ""), "QUOTE", quote))
                seen = {*seen, quote}
    return out


def chat_messages_of(agent: Any) -> Optional[list]:
    """The chat's own messages: the root chat's for a subagent."""
    try:
        from tools import approval_automode as A
        root = A.root_messages_of(agent)
        if isinstance(root, list):
            return root
        return A._messages_of(agent)
    except Exception:
        return None


def _expand(word: str, home: str) -> str:
    for head in ("~", "$HOME", "${HOME}"):
        if word == head or word.startswith(head + "/"):
            return posixpath.normpath(home + word[len(head):]) if home else ""
    return posixpath.normpath(word)


def _deep_enough(path: str, home: str) -> bool:
    """Not $HOME, a folder above it, a system folder, nor a folder right below $HOME or /."""
    if not path or not posixpath.isabs(path) or path in _PROTECTED:
        return False
    home = posixpath.normpath(home) if home else ""
    if home and (path == home or home.startswith(path.rstrip("/") + "/")):
        return False
    if home and path.startswith(home + "/"):
        return len(path[len(home) + 1:].split("/")) >= 2
    return len(path.strip("/").split("/")) >= 3


def owned_roots(stmts: Iterable[Statement], home: str) -> dict[str, str]:
    """Folder -> the ledger id of the user's words that gave it to this lane."""
    out: dict[str, str] = {}
    for s in stmts:
        for sentence in re.split(r"(?<=[.!?;])\s+|\n", s.text):
            if not _OWN_RE.search(sentence) or _NOT_RE.search(sentence):
                continue
            # the folder can sit in the sentence before ("~/x was empty. Everything there is yours")
            scope = s.text if not _PATH_RE.search(sentence) else sentence
            for word in _PATH_RE.findall(scope):
                path = _expand(word.rstrip(".,;:"), home)
                if _deep_enough(path, home):
                    out.setdefault(path, s.id)
    return out


def owned_root_of(path: str, roots: dict[str, str]) -> Optional[tuple[str, str]]:
    """``(root, ledger id)`` of the owned root strictly above ``path``, or None."""
    path = posixpath.normpath(path)
    for root, ident in sorted(roots.items(), key=lambda kv: -len(kv[0])):
        if path != root and path.startswith(root.rstrip("/") + "/"):
            return root, ident
    return None


def _pattern_regex(token: str) -> Optional[re.Pattern]:
    token = token.strip(".,;:()'\"`")
    if not _PLACEHOLDER.search(token):
        return None
    parts = _PLACEHOLDER.split(token)
    body = _SLOT.join(re.escape(p) for p in parts)
    if len(re.sub(r"<[^>]*>|[/._-]", "", token)) < 2:
        return None  # "<name>" alone would match anything
    return re.compile(r"(?:^|/)" + body.lstrip("/") + r"$")


def standing_patterns(stmts: Iterable[Statement]) -> list[tuple[re.Pattern, Statement, str]]:
    """``(regex, statement, pattern as written)`` for each placeholder pattern in a standing yes of the user."""
    out = []
    for s in stmts:
        text = s.text + ("\n" + s.answering if s.answering else "")
        if not (_STANDING_RE.search(text) and _CONSENT_RE.search(s.text)):
            continue
        for token in _PATTERN_RE.findall(text):
            rx = _pattern_regex(token)
            if rx is not None:
                out.append((rx, s, token.strip(".,;:()'\"`")))
    return out


def pattern_matches(targets: Iterable[str], stmts: Iterable[Statement]) -> list[tuple[str, Statement, str]]:
    """``(target, statement, pattern)`` for each target a standing pattern of the user matches."""
    pats = standing_patterns(stmts)
    out = []
    for t in targets:
        clean = t.rstrip("/")
        for rx, s, token in pats:
            if rx.search(clean) or rx.search(posixpath.basename(clean)):
                out.append((t, s, token))
                break
    return out


def standing_lines(stmts: Iterable[Statement]) -> list[str]:
    """``User`` lines for the user's ledger entries (rules, decisions, facts, approvals, answers), newest last.

    Every entry the user authored counts, not only those with standing words: "you're completely allowed to use
    ssh downstairs and operate on it" names a host for the work without "always" or "from now on"."""
    lines = []
    for s in stmts:
        q = f'; answering the assistant\'s question "{s.answering[:300]}"' if s.answering else ""
        how = (f"quoted verbatim in the agent's ledger note {s.id} and found in the user's message"
               if s.kind == "QUOTE" else f"kept by Hermes in the decision ledger as {s.id}{q}")
        lines.append(f"User: (said earlier in this chat, {how}) " + s.text[:600])
    kept, used = [], 0
    for line in reversed(lines):
        used += len(line)
        if used > MAX_STANDING_CHARS:
            break
        kept.append(line)
    return list(reversed(kept))

"""Exact-value redaction of secrets that transited a server-side vault fill (browser_vault).

Re-exported by ``agent.redact``; moved out of it unchanged.
"""

from __future__ import annotations

import threading

# ---------------------------------------------------------------------------
# Vault-value redaction registry (profile-scoped, bounded)
# ---------------------------------------------------------------------------
# Exact secret values that transited a server-side vault fill (browser_vault). Generic
# credential-shaped regexes cannot catch an arbitrary user password, so the fill path registers
# the exact bytes and every browser_* tool result (including browser_cdp Runtime.evaluate
# passthrough) is scrubbed against them before it can reach the model. Memory only: never
# persisted or logged. Keyed by profile home so a multiplex gateway never scrubs profile B's
# output with profile A's passwords (which would also confirm to B that the bytes exist), and
# bounded per profile: a fill-heavy session evicts its oldest entries rather than growing forever.
_VAULT_REDACTION_MAX_PER_PROFILE = 64
_VAULT_REDACTION_VALUES: dict = {}  # profile home → ordered {value: None}
_VAULT_REDACTION_LOCK = threading.Lock()
_REVISIONS: dict[str, object] = {}


def vault_revision():
    home = _vault_scope()
    with _VAULT_REDACTION_LOCK:
        return home, _REVISIONS.get(home)


def _vault_scope() -> str:
    from hermes_constants import get_hermes_home
    return str(get_hermes_home())


def register_vault_redaction_value(value) -> None:
    """Register an exact vault secret value for model-facing redaction.

    Called by the vault fill path BEFORE the injection happens, so no later browser tool result
    can echo the value back into model context. Also registers the form a text input normalizes
    it to (CR/LF stripped), since that is what the page holds.
    """
    if not isinstance(value, str) or not value:
        return
    normalized = value.replace("\r", "").replace("\n", "")
    with _VAULT_REDACTION_LOCK:
        home = _vault_scope()
        bucket = _VAULT_REDACTION_VALUES.setdefault(home, {})
        previous = tuple(bucket)
        for v in (value, normalized):
            if v:
                bucket.pop(v, None)  # re-registering refreshes recency
                bucket[v] = None
        while len(bucket) > _VAULT_REDACTION_MAX_PER_PROFILE:
            del bucket[next(iter(bucket))]
        if previous != tuple(bucket):
            _REVISIONS[home] = object()


def clear_vault_redaction_values() -> None:
    """Drop the current profile's registered values (profile teardown / explicit lock)."""
    with _VAULT_REDACTION_LOCK:
        home = _vault_scope()
        if _VAULT_REDACTION_VALUES.pop(home, None):
            _REVISIONS[home] = object()


def vault_prefix_start(text: str) -> int:
    """Index before a suffix which a later delta could complete into a vault value."""
    with _VAULT_REDACTION_LOCK:
        if not _VAULT_REDACTION_VALUES:
            return len(text)
        values = tuple(_VAULT_REDACTION_VALUES.get(_vault_scope(), ()))
    return exact_prefix_start(text, values)


def exact_prefix_start(text: str, values: tuple[str, ...]) -> int:
    cut = len(text)
    for value in values:
        # A word boundary alone is not enough: a registered secret can contain spaces.
        at = text.find(value[0], max(0, len(text) - len(value) + 1), cut)
        while at >= 0:
            if value.startswith(text[at:]):
                cut = at
                break
            at = text.find(value[0], at + 1, cut)
    return cut


def redact_registered_vault_values(text: str) -> str:
    """Exact-substring scrub of every vault secret value registered for the current profile."""
    if not isinstance(text, str) or not text:
        return text
    with _VAULT_REDACTION_LOCK:
        if not _VAULT_REDACTION_VALUES:
            return text
        bucket = _VAULT_REDACTION_VALUES.get(_vault_scope())
        values = sorted(bucket, key=len, reverse=True) if bucket else ()  # longest first: a substring never shadows its superstring
    for value in values:
        if value in text:
            text = text.replace(value, "«redacted-vault-secret»")
    return text

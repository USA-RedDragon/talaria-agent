"""Usage-anchored token accounting: the provider's real ``usage.prompt_tokens`` is the only
authoritative context size; the local ``bytes/4`` estimate covers ONLY messages appended since.

An anchor = provider usage at capture + a snapshot of the transcript position it priced:
``base_count`` (len(messages) at capture; the reply is not yet appended and is covered by
``completion_tokens``, so the delta walk skips an assistant row at that index), ``base_last_role``
and ``base_last_fp`` (content fingerprint of the last priced message; compaction, splices and
rewinds replace it → anchor fails closed → full estimation until the next real reading).

The fingerprint (not ``id()``) is the identity: the gateway re-reads the transcript from the DB
every turn and a resumed session runs in a fresh process, so object identity is never stable
across the surfaces where the estimate mattered most (#99421, #104462). The anchor also persists
on the session row (``model_config._usage_anchor``) so a restarted process can restore it; a
restored anchor is honored only while the durable transcript still matches its fingerprint.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any, Dict, List, Optional

from agent import phase_cpu

logger = logging.getLogger(__name__)

USAGE_ANCHOR_MODEL_CONFIG_KEY = "_usage_anchor"

# Identity of a priced message = the provider-visible fields that round-trip the session DB
# byte-for-byte. Display/persistence metadata (timestamps, row ids, display kinds) is rewritten
# on reload and would only ever fail the match closed.
_FINGERPRINT_KEYS = ("role", "content", "api_content", "tool_call_id", "tool_calls")
_PREFIX_ROWS = 4096
_PREFIX_BYTES = 2 * 1024 * 1024
_PREFIX_TEXT_BYTES = 16 * 1024 * 1024


def message_fingerprint(msg: Any) -> Optional[str]:
    """Stable digest of one transcript message over its provider-visible, persisted fields."""
    if not isinstance(msg, dict):
        return None
    payload = {k: msg.get(k) for k in _FINGERPRINT_KEYS if msg.get(k) is not None}
    try:
        raw = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=True, separators=(",", ":"))
    except (TypeError, ValueError):
        raw = repr(sorted(payload.items()))
    return hashlib.sha256(raw.encode("utf-8", "replace")).hexdigest()


def _cached_fingerprints(
    messages: list[dict[str, Any]], base_count: int, round_cache: dict, start: int, remaining: int, text_budget: int,
) -> tuple[list, int, int]:
    """Budget borrowed immutable content separately from detached structure, up to 1M tokens of wide text."""
    from sys import getsizeof

    from agent.codex_round import _retained_size, assembly_prefix_matcher, snapshot

    matches = assembly_prefix_matcher()
    previous = round_cache.get("usage_prefix", ())
    entries = previous[:start] if start else []
    fps = []
    for index, msg in enumerate(messages[start:min(base_count, _PREFIX_ROWS)], start):
        if type(msg) is not dict:
            phase_cpu.cache_event("usage_digest.skip_unsupported")
            break
        payload = {k: msg.get(k) for k in _FINGERPRINT_KEYS}
        try:
            if index < len(previous) and matches(previous[index][0], payload):
                saved, fp, retained = previous[index]
            else:
                saved = snapshot(payload)
                retained = _retained_size(saved) + 192
                fp = None
        except (TypeError, RecursionError):
            phase_cpu.cache_event("usage_digest.skip_unsupported")
            break
        content = saved["content"]
        borrowed = getsizeof(content) if type(content) is str else 0
        remaining -= retained - borrowed
        text_budget -= borrowed
        if remaining < 0 or text_budget < 0 or retained > _PREFIX_BYTES:
            phase_cpu.cache_event("usage_digest.skip_size")
            break
        if fp is None:
            fp = message_fingerprint(saved)
        entries.append((saved, fp, retained))
        fps.append((saved["role"], fp))
    else:
        if base_count > _PREFIX_ROWS:
            phase_cpu.cache_event("usage_digest.skip_items")
    round_cache["usage_prefix"] = entries
    return fps, remaining, text_budget


def _same_prefix(previous, messages):
    from agent.codex_round import assembly_prefix_matcher

    matches = assembly_prefix_matcher()
    for (saved, _, _), msg in zip(previous, messages):
        if type(msg) is not dict:
            return False
        for key, value in saved.items():
            current = msg.get(key)
            if value is not current and not matches(value, current):
                return False
    return True


def _priced_prefix_fingerprint(
    messages: list[dict[str, Any]], base_count: int, round_cache: Optional[dict] = None,
) -> Optional[str]:
    """Stable digest of the whole provider-priced prefix.

    The last priced message fingerprint proves only that one row survived at
    ``base_count - 1``. A compaction can preserve that row while rewriting the
    earlier prefix, so the anchor must also bind to the full priced prefix it
    represents.
    """
    if base_count <= 0 or len(messages) < base_count:
        return None
    start = 0
    fps = []
    remaining, text_budget = _PREFIX_BYTES, _PREFIX_TEXT_BYTES
    if type(round_cache) is dict:
        limits = _PREFIX_ROWS, _PREFIX_BYTES, _PREFIX_TEXT_BYTES
        saved = round_cache.get("usage_digest")
        previous = round_cache.get("usage_prefix", ())
        if saved is not None:
            if saved[0] != limits:
                phase_cpu.cache_event("usage_digest.invalidate_limits")
            elif len(previous) > base_count:
                phase_cpu.cache_event("usage_digest.invalidate_length")
            elif not _same_prefix(previous, messages):
                phase_cpu.cache_event("usage_digest.invalidate_revision")
            elif len(previous) == base_count:
                phase_cpu.cache_event("usage_digest.hit")
                return saved[1]
            else:
                start = len(previous)
                _, _, prefix, remaining, text_budget = saved
        phase_cpu.cache_event("usage_digest.miss")
        round_cache.pop("usage_digest", None)
        fps, remaining, text_budget = _cached_fingerprints(
            messages, base_count, round_cache, start, remaining, text_budget,
        )
    for msg in messages[start + len(fps):base_count]:
        fp = message_fingerprint(msg)
        if not fp:
            return None
        role = msg.get("role") if isinstance(msg, dict) else None
        fps.append((role, fp))
    raw = json.dumps(fps, separators=(",", ":"), ensure_ascii=True).encode("utf-8", "replace")
    if type(round_cache) is not dict:
        return hashlib.sha256(raw).hexdigest()
    if start:
        prefix = prefix.copy()
        prefix.update(b",")
        prefix.update(raw[1:-1])
    else:
        prefix = hashlib.sha256(raw[:-1])
    complete = prefix.copy()
    complete.update(b"]")
    digest = complete.hexdigest()
    if len(round_cache["usage_prefix"]) == base_count:
        round_cache["usage_digest"] = limits, digest, prefix, remaining, text_budget
    return digest


def capture_usage_anchor(
    prompt_tokens: Any, completion_tokens: Any, messages: list[dict[str, Any]], *, delegation_reminder_tokens: int = 0,
    round_cache: Optional[dict] = None,
) -> Optional[dict[str, Any]]:
    """Build a usage anchor from provider-reported usage, or None when usage is unusable."""
    try:
        pt = int(prompt_tokens or 0)
        ct = int(completion_tokens or 0)
    except (TypeError, ValueError):
        return None
    if pt <= 0 or not isinstance(messages, list) or not messages:
        return None  # some endpoints omit usage — caller keeps its anchor
    last = messages[-1]
    return {
        "prompt_tokens": pt,
        "completion_tokens": max(0, ct),
        "base_count": len(messages),
        "base_last_role": last.get("role") if isinstance(last, dict) else None,
        "base_last_fp": message_fingerprint(last),
        "base_prefix_fp": _priced_prefix_fingerprint(messages, len(messages), round_cache),
        **({"delegation_reminder_tokens": delegation_reminder_tokens} if delegation_reminder_tokens else {}),
    }


def _anchor_matches(
    messages: list[dict[str, Any]], anchor: dict[str, Any], round_cache: Optional[dict] = None,
) -> bool:
    try:
        base_count = int(anchor.get("base_count") or 0)
    except (TypeError, ValueError):
        return False
    if base_count <= 0 or len(messages) < base_count:
        return False
    base_msg = messages[base_count - 1]
    if not isinstance(base_msg, dict) or base_msg.get("role") != anchor.get("base_last_role"):
        return False
    fp = anchor.get("base_last_fp")
    if not isinstance(fp, str) or not fp or message_fingerprint(base_msg) != fp:
        return False
    prefix_fp = anchor.get("base_prefix_fp")
    return (
        isinstance(prefix_fp, str)
        and bool(prefix_fp)
        and _priced_prefix_fingerprint(messages, base_count, round_cache) == prefix_fp
    )


def anchored_context_tokens(
    messages: list[dict[str, Any]], anchor: Optional[dict[str, Any]], *, charge_stale_thinking: bool = True,
    delegation_reminder_tokens: Optional[int] = None, round_cache: Optional[dict] = None,
) -> Optional[int]:
    """Anchored prompt+completion tokens plus a rough estimate of ONLY the messages appended since;
    None when the anchor is missing or stale. The anchored response's own reply is skipped (already
    in completion_tokens). ``charge_stale_thinking`` is forwarded to the delta estimate.
    If projecting the next request (rather than displaying observed usage), replace the
    previous request's transient delegation reminder estimate with the current one."""
    if not isinstance(anchor, dict) or not isinstance(messages, list) or not _anchor_matches(messages, anchor, round_cache):
        return None
    from agent.model_metadata import estimate_messages_tokens_rough

    total = int(anchor["prompt_tokens"]) + int(anchor.get("completion_tokens") or 0)
    if delegation_reminder_tokens is not None:
        total += delegation_reminder_tokens - min(int(anchor["prompt_tokens"]), anchor.get("delegation_reminder_tokens", 0))
    from agent.todo_receipts import wire_receipts
    delta = wire_receipts(messages[int(anchor["base_count"]):])
    if delta and isinstance(delta[0], dict) and delta[0].get("role") == "assistant":
        delta = delta[1:]
    if delta:
        total += estimate_messages_tokens_rough(delta, charge_stale_thinking=charge_stale_thinking)
    return total


def _serialize(anchor: Any) -> Optional[dict[str, Any]]:
    if not isinstance(anchor, dict):
        return None
    try:
        pt, ct, base_count = (int(anchor.get(k) or 0) for k in ("prompt_tokens", "completion_tokens", "base_count"))
    except (TypeError, ValueError):
        return None
    fp, role = anchor.get("base_last_fp"), anchor.get("base_last_role")
    prefix_fp = anchor.get("base_prefix_fp")
    if (
        pt <= 0
        or base_count <= 0
        or not isinstance(fp, str)
        or not fp
        or not isinstance(prefix_fp, str)
        or not prefix_fp
    ):
        return None
    reminder = anchor.get("delegation_reminder_tokens")
    return {"prompt_tokens": pt, "completion_tokens": max(0, ct), "base_count": base_count,
            "base_last_role": role if isinstance(role, str) else None, "base_last_fp": fp,
            "base_prefix_fp": prefix_fp,
            **({"delegation_reminder_tokens": reminder} if type(reminder) is int and 0 < reminder <= pt else {})}


def persist_usage_anchor(agent: Any, anchor: Optional[dict[str, Any]]) -> None:
    """Write (or clear, ``None``) the session row's anchor blob. Best-effort: the row may not exist yet."""
    if getattr(agent, "_persist_disabled", False):
        return
    from agent.agent_init_session import agent_interface
    session_id = getattr(agent, "session_id", None)
    store = agent_interface(agent)
    patcher = (store.sessions.patch_model_config if store is not None
               else getattr(getattr(agent, "_session_db", None), "patch_session_model_config", None))
    if not session_id or not callable(patcher):
        return
    try:
        patcher(session_id, {USAGE_ANCHOR_MODEL_CONFIG_KEY: _serialize(anchor)})
    except Exception:
        logger.debug("usage anchor persist failed", exc_info=True)


def set_usage_anchor(agent: Any, anchor: Optional[dict[str, Any]], *, turn_base: bool = False,
                     defer: bool = False) -> None:
    """Install ``anchor`` on the agent (``None`` clears) and mirror it to the session row: now, or with
    ``defer`` at the session's next persist (:func:`flush_usage_anchor`). A clear is always written now."""
    agent._usage_anchor = anchor
    if turn_base or anchor is None:
        agent._turn_base_usage_anchor = anchor
    if defer and anchor is not None:
        agent._usage_anchor_unwritten = True
        return
    agent._usage_anchor_unwritten = False
    persist_usage_anchor(agent, anchor)


def flush_usage_anchor(agent: Any) -> None:
    """Write the anchor :func:`set_usage_anchor` deferred, once, if any."""
    if getattr(agent, "_usage_anchor_unwritten", False):
        agent._usage_anchor_unwritten = False
        persist_usage_anchor(agent, agent._usage_anchor)


def restore_usage_anchor(agent: Any, conversation_history: Optional[list[dict[str, Any]]]) -> None:
    """On a resumed session, adopt the persisted anchor when ``conversation_history`` still carries
    the priced prefix; otherwise clear the stale blob so it can never suppress compression."""
    if getattr(agent, "_usage_anchor", None) is not None or getattr(agent, "_persist_disabled", False):
        return
    from agent.agent_init_session import agent_interface
    session_id = getattr(agent, "session_id", None)
    store = agent_interface(agent)
    getter = (store.sessions.get_model_config_value if store is not None
              else getattr(getattr(agent, "_session_db", None), "get_session_model_config_value", None))
    if not session_id or not callable(getter) or not isinstance(conversation_history, list):
        return
    try:
        anchor = _serialize(getter(session_id, USAGE_ANCHOR_MODEL_CONFIG_KEY, None))
    except Exception:
        logger.debug("usage anchor load failed", exc_info=True)
        return
    if anchor is None:
        return
    if _anchor_matches(conversation_history, anchor):
        agent._usage_anchor = anchor
    else:
        persist_usage_anchor(agent, None)


def persisted_anchor_tokens(session_db: Any, session_id: Any, messages: Any, *, persistence: Any = None) -> Optional[int]:
    """Anchored token figure from the session row's persisted anchor, for callers without a live
    agent (gateway hygiene); None when absent, unreadable, or stale against ``messages``."""
    if not isinstance(messages, list):
        return None
    anchor = read_usage_anchor(session_db, session_id, persistence=persistence)
    return anchored_context_tokens(messages, anchor) if anchor else None


def read_usage_anchor(session_db: Any, session_id: Any, *, persistence: Any = None) -> Optional[dict[str, Any]]:
    """Read just the anchor; fingerprinting and estimation need no live store."""
    from agent.agent_init_session import writer_interface
    store = writer_interface(persistence, session_db)
    getter = (store.sessions.get_model_config_value if store is not None
              else getattr(session_db, "get_session_model_config_value", None))
    if not session_id or not callable(getter):
        return None
    try:
        return _serialize(getter(session_id, USAGE_ANCHOR_MODEL_CONFIG_KEY, None))
    except Exception:
        logger.debug("usage anchor load failed", exc_info=True)
        return None

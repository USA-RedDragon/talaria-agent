"""Provider family boundary: a chat on a model outside a protected family never reaches that family.

``security.provider_family_boundary`` (on by default) lists protected ``families`` (default ``[claude]``).
A chat whose own route is NOT in a protected family may not send any of its content to a route that is:
title generation, compaction summaries and digests, standing-rule extraction, goal checks, vision, MCP
sampling, memory helpers, subagent routes. A helper task whose configured route is in a protected family
runs on ``fallback_route`` (a non-protected route, e.g. the local judge) when one is set, else on the
chat's own route; and no fallback or error path ever lands on a protected family (clients are refused at
the single resolver, so a failed route can never be rescued by Claude).

The fence is per chat (``provider_fence`` on the chat's state, see ``denied_families``), defaulting from its
main model. A chat that is itself in the family is unaffected. A call with no known chat (nothing bound, no
``main_runtime``) is not restricted: every turn binds its chat first (``bind_chat``), and the background
threads a turn starts bind it again.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
from typing import Any, Iterator, Mapping, Optional

logger = logging.getLogger(__name__)

DEFAULT_FAMILIES: dict[str, dict[str, Any]] = {
    "claude": {
        # provider names: exact, or a prefix ending in "*"
        "providers": ["claude-*", "anthropic", "claude"],
        # a model id (after any "vendor/" prefix) starting with one of these
        "model_prefixes": ["claude"],
        "hosts": ["api.anthropic.com"],
    },
}

_CHAT: contextvars.ContextVar[Optional[dict[str, str]]] = contextvars.ContextVar("provider_family_chat", default=None)
_BY_SESSION: dict[str, dict[str, str]] = {}


def _settings() -> dict[str, Any]:
    try:
        from hermes_cli.config import load_config_readonly
        cfg = load_config_readonly()
        raw = (cfg.get("security") or {}).get("provider_family_boundary") if isinstance(cfg, dict) else None
    except Exception:
        logger.debug("provider_family_boundary config unreadable; using defaults", exc_info=True)
        raw = None
    return raw if isinstance(raw, dict) else {}


def enabled() -> bool:
    return _settings().get("enabled", True) is not False


def protected_families() -> dict[str, dict[str, Any]]:
    """name -> match rules for the families the boundary protects (default: claude)."""
    s = _settings()
    names = s.get("families", ["claude"])
    if isinstance(names, str):
        names = [names]
    custom = s.get("family_rules") if isinstance(s.get("family_rules"), dict) else {}
    out: dict[str, dict[str, Any]] = {}
    for name in names if isinstance(names, list) else []:
        key = str(name).strip().lower()
        rules = custom.get(key) if isinstance(custom.get(key), dict) else DEFAULT_FAMILIES.get(key)
        if key and rules:
            out[key] = rules
    return out


def _host(url: str) -> str:
    try:
        from utils import base_url_hostname
        return (base_url_hostname(url) or "").lower()
    except Exception:
        return ""


def family_of(provider: Any = "", model: Any = "", base_url: Any = "",
              families: Optional[Mapping[str, Mapping[str, Any]]] = None) -> Optional[str]:
    """The protected family a route belongs to, or None."""
    families = protected_families() if families is None else families
    prov = str(provider or "").strip().lower()
    mod = str(model or "").strip().lower()
    short = mod.rsplit("/", 1)[-1]
    host = _host(str(base_url or ""))
    for name, rules in families.items():
        for p in rules.get("providers") or []:
            p = str(p).strip().lower()
            if prov and (prov == p or (p.endswith("*") and prov.startswith(p[:-1]))):
                return name
        if short and any(short.startswith(str(x).lower()) for x in rules.get("model_prefixes") or []):
            return name
        if host and host in [str(h).lower() for h in rules.get("hosts") or []]:
            return name
    return None


def _identity(source: Any) -> Optional[dict[str, Any]]:
    """A chat's own route (and its optional fence) from an agent object or a main_runtime dict; None when it names
    no route."""
    def get(key: str) -> Any:
        return source.get(key) if isinstance(source, Mapping) else getattr(source, key, "")
    ident: dict[str, Any] = {}
    for k in ("provider", "model", "base_url", "api_mode"):
        v = get(k)
        ident[k] = v.strip() if isinstance(v, str) else ""
    key = get("api_key")
    if isinstance(key, str) and key:
        ident["api_key"] = key
    fence = get("provider_fence")
    if isinstance(fence, (list, tuple, set, frozenset)):
        ident["provider_fence"] = [str(f).strip().lower() for f in fence]
    return ident if (ident["provider"] or ident["model"] or ident["base_url"]) else None


def denied_families(chat: Optional[Mapping[str, Any]]) -> frozenset:
    """THE fence. The protected families that may not see ``chat`` (its route dict, as ``_identity`` builds it).

    The chat's state holds ``provider_fence``: the families allowed to see it. Unset, it follows the chat's own
    model: a Claude chat is seen by Claude only, so nothing is denied; any other chat denies every protected
    family. A profile sets ``provider_fence`` later (``[]`` = no protected family, ``["claude"]`` = Claude may see
    it). The chat's own family is never denied. Every check in this module and its callers goes through here."""
    if not chat or not enabled():
        return frozenset()
    fams = protected_families()
    if not fams:
        return frozenset()
    own = family_of(chat.get("provider"), chat.get("model"), chat.get("base_url"), fams)
    fence = chat.get("provider_fence")
    allowed = set(fence) if fence is not None else set()
    return frozenset(n for n in fams if n != own and n not in allowed)


@contextlib.contextmanager
def bind_chat(agent: Any) -> Iterator[None]:
    """Bind ``agent``'s own route and fence as the chat every helper call in this context serves."""
    ident = _identity(agent)
    token = _CHAT.set(ident)
    sid = str(getattr(agent, "session_id", "") or "")
    if ident and sid:
        _BY_SESSION[sid] = ident
    try:
        yield
    finally:
        _CHAT.reset(token)


def chat_route(main_runtime: Optional[Mapping[str, Any]] = None) -> Optional[dict[str, Any]]:
    """The chat the current call serves: an explicit runtime that names a provider (carrying the bound chat's fence,
    which a runtime dict does not hold), else the bound chat."""
    bound = _CHAT.get()
    if isinstance(main_runtime, Mapping) and str(main_runtime.get("provider") or "").strip():
        ident = _identity(main_runtime)
        if ident and "provider_fence" not in ident and bound and bound.get("provider_fence") is not None:
            ident["provider_fence"] = bound["provider_fence"]
        return ident
    return bound


def chat_for(obj: Any) -> Optional[dict[str, Any]]:
    """``obj``'s own route (an agent, compressor or runtime dict), with the bound chat's fence when it has none."""
    ident = _identity(obj)
    bound = _CHAT.get()
    if ident and "provider_fence" not in ident and bound and bound.get("provider_fence") is not None:
        ident["provider_fence"] = bound["provider_fence"]
    return ident


def restricted_chat(main_runtime: Optional[Mapping[str, Any]] = None) -> bool:
    """True when some protected family may not see the current chat."""
    return bool(denied_families(chat_route(main_runtime)))


def blocked(provider: Any = "", model: Any = "", base_url: Any = "",
            main_runtime: Optional[Mapping[str, Any]] = None) -> bool:
    """True when the current chat's fence denies this route."""
    denied = denied_families(chat_route(main_runtime))
    return bool(denied) and family_of(provider, model, base_url) in denied


def allowed_for_chat(provider: Any = "", model: Any = "", base_url: Any = "",
                     chat: Optional[Any] = None) -> bool:
    """Route check for a given chat object (an agent or runtime dict), without the bound context."""
    denied = denied_families(_identity(chat) if chat is not None else None)
    return not denied or family_of(provider, model, base_url) not in denied


def replacement_route(main_runtime: Optional[Mapping[str, Any]] = None) -> dict[str, str]:
    """Where a refused helper task goes: ``fallback_route`` when it names a non-protected route, else the chat's own."""
    fb = _settings().get("fallback_route")
    if isinstance(fb, dict) and (fb.get("provider") or fb.get("base_url")):
        route = {k: str(fb[k]).strip() for k in ("provider", "model", "base_url", "api_key", "api_mode")
                 if isinstance(fb.get(k), str) and fb[k].strip()}
        if family_of(route.get("provider"), route.get("model"), route.get("base_url")) not in denied_families(chat_route(main_runtime)):
            return route
        logger.warning("provider_family_boundary.fallback_route is in a protected family; using the chat's own route")
    chat = chat_route(main_runtime) or {}
    return {k: v for k, v in chat.items() if v and k != "provider_fence"}


def refuse_message(provider: Any, model: Any) -> str:
    return (f"provider family boundary: this chat's model is outside the {', '.join(protected_families()) or 'protected'} "
            f"family, so route {provider or '?'}:{model or '?'} is refused")

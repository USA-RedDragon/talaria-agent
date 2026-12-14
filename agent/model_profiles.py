"""Model profiles: per-chat model settings chosen by data, never by classifying a connection.

``model_profiles`` (config) is a list of ``{name, match: {providers: [...], models: [...]}, settings: {...}}``.
A chat takes the first profile whose ``match`` names its main provider id or main model id exactly (``"*"`` in
``providers`` matches every connection: the one profile shipped, "Default", is that, last, with no settings) (ids the user
configured; nothing here knows what a provider costs, where it runs or who made it). Settings resolve in this
order, per key: the chat's own override (``profile_overrides`` on the chat), then its profile, then the
instance default (the normal config). No profile matches: the instance default, unchanged.

Settings a profile holds (all optional):
  auxiliary:        {<task>: {provider, model, base_url, api_key}}  the helper's route; a task not listed runs on the
                    chat's own main route
  rule_extractor_routes: [<subagent route name>]                      same, for the standing-rule extractor
  subagent_routes:  [<route name>]                                     the only ``delegation...options`` the chat's
                    subagents may use (Auto offers these)
  fence: true                                                          the chat's content reaches only the allowed set
  allowed_providers: [<provider id>]                                   more providers the chat's content may reach

The hub's store (``$HERMES_HOME/model-profiles.json``, written by the subagent-routes plugin) adds profiles (after
the deployment's, before Default; never fenced), Default settings, a route overlay, and per chat a picked profile and
helper overrides (``chats[sid]``, found along the compression chain). A fenced deployment profile that matches a
chat always applies, whatever it picked, and no chat override reaches outside its fence.

A chat whose profile sets ``fence: true`` never reaches a provider outside its allowed set: its own main provider, the providers its
helper routes and subagent routes name, and ``allowed_providers``. Nothing falls back to another provider on error:
a helper that cannot run on the route its settings name fails.
"""

from __future__ import annotations

import contextlib
import contextvars
import copy
import json
import logging
from typing import Any, Iterator, Mapping, Optional

logger = logging.getLogger(__name__)

_CHAT: contextvars.ContextVar[Optional[dict[str, Any]]] = contextvars.ContextVar("model_profile_chat", default=None)


def _config() -> Mapping[str, Any]:
    try:
        from hermes_cli.config import load_config_readonly
        cfg = load_config_readonly()
        return cfg if isinstance(cfg, dict) else {}
    except Exception:
        logger.debug("model_profiles: config unreadable", exc_info=True)
        return {}


STORE_FILE = "model-profiles.json"
_STORE_CACHE: dict[str, tuple[tuple[int, int, int], dict[str, Any]]] = {}


def _store() -> dict[str, Any]:
    """The hub's profile store, ``$HERMES_HOME/model-profiles.json`` (written by the subagent-routes plugin; read
    here only). Missing or unreadable = empty. Cached per file on (mtime_ns, size, inode)."""
    try:
        from hermes_constants import get_hermes_home
        path = get_hermes_home() / STORE_FILE
        st = path.stat()
    except (OSError, ValueError):
        return {}
    key, stamp = str(path), (st.st_mtime_ns, st.st_size, st.st_ino)
    hit = _STORE_CACHE.get(key)
    if hit and hit[0] == stamp:
        return hit[1]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("model_profiles: %s is unreadable; using no hub profiles", path)
        data = {}
    data = data if isinstance(data, dict) else {}
    _STORE_CACHE[key] = (stamp, data)
    return data


def _profile(entry: Mapping[str, Any], source: str, pid: Any = None) -> dict[str, Any]:
    match = entry.get("match") if isinstance(entry.get("match"), Mapping) else {}
    st = copy.deepcopy(entry.get("settings")) if isinstance(entry.get("settings"), Mapping) else {}
    if source == "hub":
        st.pop("fence", None)  # fences come only from the deployment config
    return {"id": str(pid if pid is not None else entry.get("name")), "name": entry.get("name"), "source": source,
            "match": dict(match), "settings": st, "fence": st.get("fence") is True}


def all_profiles(cfg: Optional[Mapping[str, Any]] = None) -> list[dict[str, Any]]:
    """Every profile in match order: the deployment's ``model_profiles`` (read-only, id = name), the hub's store
    profiles, then Default (the deployment's Default entry with the store's ``default.settings`` over it)."""
    cfg = cfg if cfg is not None else _config()
    store = _store()
    entries = cfg.get("model_profiles")
    entries = [e for e in entries if isinstance(e, Mapping)] if isinstance(entries, list) else []
    out = [_profile(e, "deployment") for e in entries if e.get("name") != "Default"]
    hub = store.get("profiles")
    for e in hub if isinstance(hub, list) else []:
        if isinstance(e, Mapping) and e.get("id"):
            out.append(_profile(e, "hub", e["id"]))
    default = next((e for e in entries if e.get("name") == "Default"), None)
    store_default = store.get("default") if isinstance(store.get("default"), Mapping) else {}
    if default is not None or store_default.get("settings"):
        base = dict(default or {"name": "Default", "match": {"providers": ["*"]}})
        extra = store_default.get("settings") if isinstance(store_default.get("settings"), Mapping) else {}
        base["settings"] = {**(base.get("settings") or {}), **{k: v for k, v in extra.items() if k != "fence"}}
        out.append(_profile(base, "default"))
    return out


def _names(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [value]
    return [str(v).strip() for v in value if str(v or "").strip()] if isinstance(value, (list, tuple)) else []


def identity(source: Any) -> Optional[dict[str, Any]]:
    """A chat's main route (+ its override) from an agent object or a runtime dict; None when it names no route."""
    def get(key: str) -> Any:
        return source.get(key) if isinstance(source, Mapping) else getattr(source, key, None)
    ident: dict[str, Any] = {}
    for k in ("provider", "model", "base_url", "api_key", "api_mode"):
        v = get(k)
        if isinstance(v, str) and v.strip():
            ident[k] = v.strip()
    if str(ident.get("provider") or "").lower() == "custom":
        # A named custom provider runs as the bare class ``custom``: the chat's provider id is the name
        # the user configured, so profiles, fences and logs say ``local-judge``, never ``custom``.
        from hermes_cli.runtime_provider_custom import session_provider_identity
        named = session_provider_identity("custom", get("requested_provider"), ident.get("base_url"), ident.get("model"))
        named = named.removeprefix("custom:")
        if named and named.lower() != "custom":
            ident["resolved_provider"], ident["provider"] = ident["provider"], named
    ov = get("profile_overrides")
    if isinstance(ov, Mapping):
        ident["profile_overrides"] = dict(ov)
    sid = get("session_id")
    if isinstance(sid, str) and sid.strip():
        ident["session_id"] = sid.strip()
    return ident if (ident.get("provider") or ident.get("model")) else None


def _lineage(session_id: str) -> list[str]:
    """The chat's session ids across context compression, newest first (the session store's compression chain)."""
    try:
        from persistence_assembly import open_persistence_reader, profile_scope, store_exists
        scope = profile_scope()
        if not store_exists(scope):
            return [session_id]
        with open_persistence_reader(scope.profile_dir) as store:
            chain = [str(s) for s in store.lineage.lineage(session_id)]
    except Exception:
        logger.debug("model_profiles: no compression lineage for %s", session_id, exc_info=True)
        return [session_id]
    return list(reversed(chain)) if session_id in chain else [session_id]


def chat_entry(chat: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """The chat's entry in the store (``chats[sid]``: picked profile, overrides), found by its session id, else by
    walking its compression chain from the tip; {} when it has none."""
    sid = str((chat or {}).get("session_id") or "")
    chats = _store().get("chats")
    if not sid or not isinstance(chats, Mapping) or not chats:
        return {}
    for cand in [sid] if sid in chats else _lineage(sid):
        entry = chats.get(cand)
        if isinstance(entry, Mapping):
            return dict(entry)
    return {}


def profile_for(chat: Optional[Mapping[str, Any]], cfg: Optional[Mapping[str, Any]] = None) -> Optional[dict[str, Any]]:
    """The chat's profile; None = instance default. A fenced deployment profile whose ``match`` names the chat's main
    provider or model always applies; else the profile the chat picked (store ``chats[sid].profile``); else the first
    profile (deployment, hub, Default) whose ``match`` names it."""
    if not chat:
        return None
    profiles = all_profiles(cfg)
    fenced_ = next((p for p in profiles if p["source"] == "deployment" and p["fence"] and _matches(p, chat)), None)
    if fenced_ is not None:
        return fenced_
    picked = chat_entry(chat).get("profile")
    if picked:
        hit = next((p for p in profiles if str(picked) in _pick_ids(p)), None)
        if hit is not None:
            return hit
    return next((p for p in profiles if _matches(p, chat)), None)


def _pick_ids(profile: Mapping[str, Any]) -> set[str]:
    """The ids a chat's pick may name this profile by: its own, and the plugin's ``d_<name>`` (deployment) and
    ``default`` (Default)."""
    ids = {str(profile["id"])}
    if profile["source"] == "deployment":
        ids.add(f"d_{profile['name']}")
    elif profile["source"] == "default":
        ids.add("default")
    return ids


def _matches(profile: Mapping[str, Any], chat: Mapping[str, Any]) -> bool:
    match = profile.get("match") or {}
    prov, model = str(chat.get("provider") or "").lower(), str(chat.get("model") or "").lower()
    provs = [p.lower() for p in _names(match.get("providers"))]
    mods = [m.lower() for m in _names(match.get("models"))]
    return ("*" in provs or bool(prov and prov in provs) or bool(model and model in mods)
            or bool(prov and model and f"{prov}/{model}" in mods))


def settings(chat: Optional[Mapping[str, Any]], cfg: Optional[Mapping[str, Any]] = None) -> Optional[dict[str, Any]]:
    """The chat's profile settings with its own overrides on top (per key; per task for ``auxiliary``); None when
    no profile applies, so the caller keeps the instance default."""
    profile = profile_for(chat, cfg)
    if profile is None:
        return None
    base = copy.deepcopy(profile.get("settings") or {})
    over = (chat or {}).get("profile_overrides") or {}
    for key, value in over.items():
        if key == "auxiliary" and isinstance(value, Mapping):
            base["auxiliary"] = {**(base.get("auxiliary") or {}), **{t: dict(r) for t, r in value.items()}}
        elif key in ("subagent_routes", "allowed_providers"):
            base[key] = _names(base.get(key)) + [n for n in _names(value) if n not in _names(base.get(key))]
        else:
            base[key] = copy.deepcopy(value)
    _apply_chat_overrides(base, chat, cfg)
    base["_name"] = profile.get("name")
    return base


def _apply_chat_overrides(base: dict[str, Any], chat: Mapping[str, Any], cfg: Optional[Mapping[str, Any]]) -> None:
    """The chat's own helper routes from the store (``chats[sid].overrides.auxiliary``, per task). On a fenced chat an
    override whose provider is outside the set allowed without it is ignored: an override never widens a fence."""
    over = (chat_entry(chat).get("overrides") or {}).get("auxiliary")
    if not isinstance(over, Mapping) or not over:
        return
    allowed = _allowed_set(base, chat, cfg if cfg is not None else _config()) if base.get("fence") is True else None
    aux = dict(base.get("auxiliary") or {})
    for task, route in over.items():
        if not isinstance(route, Mapping):
            continue
        if allowed is not None and str(route.get("provider") or "").strip().lower() not in allowed:
            logger.info("model_profiles: chat override for %s on %r ignored: outside the chat's fence", task,
                        route.get("provider"))
            continue
        aux[str(task)] = dict(route)
    base["auxiliary"] = aux


ROUTE_OVERLAY_FIELDS = ("title", "description", "provider", "model", "base_url", "auto", "helper")
ROUTE_CONNECTION_FIELDS = ("provider", "model", "base_url")


def route_options(cfg: Optional[Mapping[str, Any]] = None) -> dict[str, dict[str, Any]]:
    """``{name: option}``: ``delegation.backends.model_map.options`` with the store's ``routes`` over them by name
    (the editable fields, never a deployment route's provider/model/base_url; ``deleted: true`` removes a route; a
    new name adds one, after the config's)."""
    cfg = cfg if cfg is not None else _config()
    backends = (cfg.get("delegation") or {}).get("backends") or {}
    opts = ((backends.get("model_map") or {}).get("options") or []) if isinstance(backends, Mapping) else []
    out = {str(o.get("name")): dict(o) for o in opts if isinstance(o, Mapping) and o.get("name")}
    overlay = _store().get("routes")
    for name, edit in (overlay.items() if isinstance(overlay, Mapping) else []):
        if not isinstance(edit, Mapping):
            continue
        if edit.get("deleted") is True:
            out.pop(str(name), None)
            continue
        deployed = str(name) in out  # a deployment route's connection is set in the deployment config only
        route = out.setdefault(str(name), {"name": str(name)})
        route.update({k: copy.deepcopy(edit[k]) for k in ROUTE_OVERLAY_FIELDS
                      if k in edit and not (deployed and k in ROUTE_CONNECTION_FIELDS)})
    return out


def _route_options(cfg: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return route_options(cfg)


def allowed_providers(chat: Optional[Mapping[str, Any]], cfg: Optional[Mapping[str, Any]] = None) -> Optional[frozenset]:
    """Provider ids the chat's content may reach; None when no profile applies (no limit)."""
    cfg = cfg if cfg is not None else _config()
    st = settings(chat, cfg)
    if st is None or st.get("fence") is not True:
        return None
    return _allowed_set(st, chat, cfg)


def _allowed_set(st: Mapping[str, Any], chat: Mapping[str, Any], cfg: Mapping[str, Any]) -> frozenset:
    out = {str(chat.get("provider") or "").lower(), str(chat.get("resolved_provider") or "").lower()}
    for route in (st.get("auxiliary") or {}).values():
        if isinstance(route, Mapping) and route.get("provider"):
            out.add(str(route["provider"]).lower())
    opts = _route_options(cfg)
    for name in _names(st.get("subagent_routes")) + _names(st.get("rule_extractor_routes")):
        if name in opts and opts[name].get("provider"):
            out.add(str(opts[name]["provider"]).lower())
    out.update(p.lower() for p in _names(st.get("allowed_providers")))
    out.discard("")
    return frozenset(out)


def main_route_refusal(chat: Optional[Mapping[str, Any]], cfg: Optional[Mapping[str, Any]] = None) -> Optional[str]:
    """Why this chat's own main route is refused, else None. A fenced profile that names its providers
    says where its chats run: a chat it matched by model id alone, on a provider it does not name (the
    instance default carrying another model's id), is refused, not fenced onto that provider."""
    cfg = cfg if cfg is not None else _config()
    profile = profile_for(chat, cfg)
    if profile is None or (profile.get("settings") or {}).get("fence") is not True:
        return None
    match = profile.get("match") or {}
    provs = [p.lower() for p in _names(match.get("providers"))]
    if not provs or "*" in provs:
        return None
    own = {str(chat.get(k) or "").lower() for k in ("provider", "resolved_provider")} - {""}
    if own & set(provs):
        return None
    return (f"Model {chat.get('model') or '?'} belongs to the profile {profile.get('name')!r}, which runs on "
            f"{', '.join(provs)}; this chat's provider is {chat.get('provider') or '?'}. Nothing was sent. "
            f"Pick one of those providers for this model.")


@contextlib.contextmanager
def bind_chat(agent: Any) -> Iterator[None]:
    token = _CHAT.set(identity(agent))
    try:
        yield
    finally:
        _CHAT.reset(token)


def chat_route(main_runtime: Optional[Mapping[str, Any]] = None) -> Optional[dict[str, Any]]:
    """The chat the current call serves: an explicit runtime naming a provider (with the bound chat's override), else
    the bound chat."""
    bound = _CHAT.get()
    if isinstance(main_runtime, Mapping) and str(main_runtime.get("provider") or "").strip():
        ident = identity(main_runtime)
        for key in ("profile_overrides", "session_id"):
            if ident and bound and key not in ident and key in bound:
                ident[key] = bound[key]
        return ident
    return bound


def fenced(main_runtime: Optional[Mapping[str, Any]] = None) -> bool:
    return allowed_providers(chat_route(main_runtime)) is not None


def route_allowed(provider: Any, chat: Any = None, main_runtime: Optional[Mapping[str, Any]] = None) -> bool:
    """THE check every helper, subagent route and fallback goes through: may this chat's content reach ``provider``?
    "auto" and an empty provider name no provider, so a fenced chat never resolves through an auto chain."""
    ident = identity(chat) if chat is not None else chat_route(main_runtime)
    allowed = allowed_providers(ident)
    if allowed is None:
        return True
    return str(provider or "").strip().lower() in allowed


def helper_route(task: str, main_runtime: Optional[Mapping[str, Any]] = None) -> Optional[dict[str, str]]:
    """The route a fenced chat's helper ``task`` runs on: the setting that resolution names, else the chat's own main
    route. None when no profile applies (the instance default decides)."""
    chat = chat_route(main_runtime)
    st = settings(chat)
    if st is None:
        return None
    route = (st.get("auxiliary") or {}).get(task)
    if not (isinstance(route, Mapping) and (route.get("provider") or route.get("base_url"))) and st.get("fence") is not True:
        return None
    if isinstance(route, Mapping) and (route.get("provider") or route.get("base_url")):
        return {k: str(route[k]).strip() for k in ("provider", "model", "base_url", "api_key", "api_mode")
                if isinstance(route.get(k), str) and route[k].strip()}
    return {k: str(chat[k]) for k in ("provider", "model", "base_url", "api_key", "api_mode") if chat.get(k)}


def configures_helper(task: str, chat: Any = None) -> bool:
    """True when the chat's profile or override names a route for ``task`` (else the task stays on the main model)."""
    st = settings(identity(chat) if chat is not None else chat_route())
    return bool(st and isinstance((st.get("auxiliary") or {}).get(task), Mapping))


def extractor_routes(names: list[str]) -> Optional[list[str]]:
    """Route names for the rule extractor under the current chat's profile; None = the instance default's ``names``."""
    st = settings(chat_route())
    if st is None or "rule_extractor_routes" not in st:
        return None
    return _names(st.get("rule_extractor_routes"))


def subagent_route_allowed(label: Any, provider: Any, chat: Any, own_model: bool = False) -> Optional[str]:
    """None when the chat's subagents may use this route, else the reason. ``own_model``: the task named no route, so
    it runs on the chat's own model (a listed route is only needed to pick another one); the provider check stays."""
    ident = identity(chat)
    st = settings(ident)
    if st is None:
        return None
    names = _names(st.get("subagent_routes")) if "subagent_routes" in st else None
    if names is not None and not own_model and str(label or "").split(" ")[0] not in names:
        return f"route {label} is not one of this chat's subagent routes ({', '.join(names) or 'none'})"
    if own_model and not str(provider or "").strip():  # no credentials resolved: the child inherits the chat's own
        return None
    if not route_allowed(provider, chat=ident):
        return f"provider {provider} may not see this chat"
    return None
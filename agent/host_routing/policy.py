from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import groupby
from threading import Event
from urllib.parse import urlsplit

from hermes_cli.model_normalize import _normalize_provider_alias, _strip_matching_provider_prefix
from hermes_constants import openrouter_variant_base

from .base import HostRoutingError, HostRuleUnsupported, HostTarget, NoEligibleHost, RequestContext, RuleSlice
from .registry import new_host_routing_adapter, resolve_host_routing_connection
from .sdk import seal_chat_client
from .store import HostRuleStore


_ROUTE_BODY = frozenset({"model", "modelId", "models", "route", "plugins", "routing", "providerOptions"})
_ROUTE_HEADERS = frozenset({"host", "authorization", "proxy-authorization", "x-api-key", "openai-organization", "openai-project"})
_VIRTUAL_MODELS = frozenset({"openrouter/auto", "openrouter/free", "openrouter/pareto-code"})


def _alternate_spelling(candidate: str, model: str, connection_id: str, provider: str | None) -> bool:
    if candidate.casefold() == model.casefold():
        return True
    if _strip_matching_provider_prefix(candidate, connection_id).casefold() == model.casefold():
        return True
    provider = provider or "openrouter"
    stripped = _strip_matching_provider_prefix(candidate, provider)
    return (stripped.casefold() == model.casefold()
            or (provider == "openrouter" and (openrouter_variant_base(stripped) or "").casefold() == model.casefold()))


def _alias_targets(models: set[str], provider: str | None) -> set[str]:
    if not models:
        return set()
    from hermes_cli.config import load_config_readonly
    from hermes_cli.model_switch import _load_direct_aliases

    aliases = _load_direct_aliases(load_config_readonly())
    names = {model.lower() for model in models}
    if provider:
        names.update(_strip_matching_provider_prefix(model, provider).lower() for model in models)
    return {entry.model for name in names if (entry := aliases.get(name)) and isinstance(entry.model, str)}


def _matching_rules(rules, models, *, connection_id=None, provider=None) -> list[dict]:
    if not rules:
        return []
    candidates = {model for model in models if isinstance(model, str) and model}
    entries = [(rule, entry) for rule in rules.values()
               for entry in rule["targets"] + rule.get("bindings", [])]
    exact = {entry["model"] for _, entry in entries if entry["model"] in candidates}
    unresolved = (candidates - exact) | _alias_targets(candidates - exact, provider)
    matching = []
    bound = []
    for rule, entry in entries:
        model = entry["model"]
        if model not in exact and not any(_alternate_spelling(candidate, model, entry["connection_id"], provider)
                                           for candidate in unresolved):
            continue
        if entry["connection_id"] == connection_id and rule not in bound:
            bound.append(rule)
        if rule not in matching:
            matching.append(rule)
    return bound or matching


def _indeterminate_model(models) -> bool:
    return any(isinstance(model, str) and (model.casefold() in _VIRTUAL_MODELS or "@preset/" in model.casefold())
               for model in models)


def has_host_rule(*models: str | None) -> bool:
    rules = HostRuleStore().read()["rules"]
    return bool(rules and (_indeterminate_model(models) or _matching_rules(rules, models)))


def _target_groups(targets):
    return groupby(targets, key=lambda target: (target.connection_id, target.model))


def auto_host_route(model: str | None, resolve):
    rules = HostRuleStore().read()["rules"]
    if rules and _indeterminate_model((model,)):
        raise HostRuleUnsupported("The virtual route cannot prove the exact model release. No request was sent.")
    matches = _matching_rules(rules, (model,))
    if not matches:
        return None
    if len(matches) != 1:
        raise NoEligibleHost()
    rule = matches[0]
    targets = [HostTarget(**entry) for entry in rule["targets"]]
    targets = targets if rule["try_next"] else targets[:1]
    from hermes_cli.auth import AuthError
    from providers import get_provider_profile

    for (connection_id, candidate_model), group in _target_groups(targets):
        if candidate_model != model:
            continue
        profile = get_provider_profile(connection_id)
        if profile is None or profile.name != connection_id:
            continue
        subset = tuple(group)
        try:
            declared = resolve_host_routing_connection(connection_id, profile.base_url, profile.api_mode)
            expected, _, _ = declared.model_pin(model)
            rule_slice = RuleSlice(subset, rule["try_next"], tuple(rule["formats"]))
            context = RequestContext(model, expected, declared.api_mode, legacy=legacy_preferences(model))
            if not new_host_routing_adapter(declared).plan(rule_slice, context):
                continue
            runtime = resolve(connection_id, model)
            resolved = resolve_host_routing_connection(runtime.get("provider", ""), runtime.get("base_url", ""),
                                                       runtime.get("api_mode", ""))
            if not runtime.get("api_key") or resolved != declared:
                continue
            return {**runtime, "requested_provider": "auto"}
        except (AuthError, HostRoutingError):
            continue
    raise NoEligibleHost()


def legacy_preferences(model: str, agent=None) -> tuple[Mapping, ...]:
    from hermes_cli.config import load_config_readonly
    from hermes_constants import resolve_per_model_provider_routing

    config = load_config_readonly().get("provider_routing") or {}
    if not isinstance(config, Mapping):
        raise NoEligibleHost()
    names = {"only": "providers_allowed", "ignore": "providers_ignored", "order": "providers_order",
        "sort": "provider_sort", "require_parameters": "provider_require_parameters", "data_collection": "provider_data_collection"}
    per_model = resolve_per_model_provider_routing(model, config.get("models"))
    current = {key: value for key, value in config.items() if key != "models"}
    frozen = {}
    for key, name in names.items():
        value = getattr(agent, name, None)
        if isinstance(value, (bool, list, tuple, str)):
            frozen[key] = value
    return ({**current, **per_model}, {**frozen, **per_model})


def wire_models(kwargs: Mapping | None) -> tuple:
    if not isinstance(kwargs, Mapping):
        return ()
    body = kwargs.get("extra_body")
    body = body if isinstance(body, Mapping) else {}
    models = []
    for fields in (kwargs, body):
        models.extend((fields.get("model"), fields.get("modelId")))
        if isinstance(fields.get("models"), (list, tuple)):
            models.extend(fields["models"])
    return tuple(models)


def refuse_legacy_fallback(*models: str | None) -> None:
    if has_host_rule(*models):
        raise NoEligibleHost()


_AUX_RULE_WATCHERS: ContextVar[tuple[tuple[str, Event], ...]] = ContextVar("aux_rule_watchers", default=())


@contextmanager
def watch_auxiliary_host_rule(task: str):
    seen = Event()
    token = _AUX_RULE_WATCHERS.set((*_AUX_RULE_WATCHERS.get(), (task, seen)))
    try:
        yield seen
    finally:
        _AUX_RULE_WATCHERS.reset(token)


def note_auxiliary_host_rule(task: str | None) -> None:
    for watched, seen in _AUX_RULE_WATCHERS.get():
        if watched == task:
            seen.set()


def refuse_legacy_replay(exc: Exception, *models: str | None, ruled: bool = False) -> None:
    if isinstance(exc, HostRoutingError):
        raise exc
    if ruled or getattr(exc, "_host_routing_attempted", False) is True or has_host_rule(*models):
        raise HostRoutingError("The allowed host route failed. No other model or connection was tried.") from exc


def refuse_unconverted(surface: str, *models: str | None) -> None:
    if has_host_rule(*models):
        raise HostRuleUnsupported(f"Host rules are not supported on {surface}. No request was sent.")


def _checked_body(kwargs: dict) -> Mapping:
    body = kwargs.get("extra_body") or {}
    headers = kwargs.get("extra_headers") or {}
    if (not isinstance(body, Mapping) or _ROUTE_BODY.intersection(body)
            or _ROUTE_BODY.intersection(kwargs.keys() - {"model", "modelId"})
            or kwargs.get("extra_query") or not isinstance(headers, Mapping)
            or any(str(name).lower() in _ROUTE_HEADERS for name in headers)):
        raise HostRuleUnsupported("The request contains another model or routing override. No request was sent.")
    return body


def prepare_wire(client, kwargs: dict, *, provider: str, endpoint: str, mode: str,
                 model: str | None = None, legacy=None, automatic: bool = False) -> tuple:
    wire_model = kwargs.get("model") or kwargs.get("modelId")
    model = model or wire_model
    rules = HostRuleStore().read()["rules"]
    if not rules:
        return client, kwargs
    candidates = (model, *wire_models(kwargs))
    if _indeterminate_model(candidates):
        raise HostRuleUnsupported("The virtual route cannot prove the exact model release. No request was sent.")
    model_provider = _normalize_provider_alias(provider) if isinstance(provider, str) else None
    try:
        if urlsplit(str(endpoint or "")).hostname == "openrouter.ai":
            model_provider = "openrouter"
    except ValueError:
        pass
    if not _matching_rules(rules, candidates, provider=model_provider):
        return client, kwargs
    connection = resolve_host_routing_connection(provider, endpoint, mode)
    adapter = new_host_routing_adapter(connection)
    expected, _, _ = connection.model_pin(model)
    if expected != model and expected == wire_model and adapter.capabilities(model, mode).selector_scope != "none":
        candidates = (model, *wire_models({key: item for key, item in kwargs.items() if key != "model"}))
    matches = _matching_rules(rules, candidates, connection_id=connection.connection_id, provider=model_provider)
    if not matches:
        return client, kwargs
    if len(matches) != 1:
        raise NoEligibleHost()
    rule = matches[0]
    body = _checked_body(kwargs)
    targets = tuple(HostTarget(**entry) for entry in rule["targets"])
    if automatic:
        targets = targets if rule["try_next"] else targets[:1]
        groups = [tuple(group) for scope, group in _target_groups(targets)
                  if scope == (connection.connection_id, model)]
        targets = groups[0] if groups else ()
        if len(groups) > 1:
            preflight = RequestContext(model, expected, mode, legacy=legacy_preferences(model))
            for group in groups:
                try:
                    if adapter.plan(RuleSlice(group, True, tuple(rule["formats"])), preflight):
                        targets = group
                        break
                except NoEligibleHost:
                    continue
            else:
                raise NoEligibleHost()
    else:
        targets = tuple(target for target in targets if target.connection_id == connection.connection_id)
        targets = targets if rule["try_next"] else targets[:1]
        targets = tuple(target for target in targets if target.model == model)
    if not targets:
        raise NoEligibleHost()
    context = RequestContext(model=model, wire_model=wire_model, surface=mode,
        legacy=legacy() if legacy else legacy_preferences(model), body=body)
    attempts = adapter.plan(RuleSlice(targets, rule["try_next"], tuple(rule["formats"])), context)
    if len(attempts) != 1:
        raise NoEligibleHost()
    attempt = attempts[0]
    return seal_chat_client(client, attempt.endpoint), attempt.apply(kwargs)


def prepare_agent_wire(agent, client, kwargs: dict) -> tuple:
    model = getattr(agent, "model", None) or kwargs.get("model")
    primary = getattr(agent, "_primary_runtime", None)
    if getattr(agent, "_fallback_activated", False) is True and isinstance(primary, Mapping) and primary.get("model") != model:
        refuse_unconverted("legacy model fallback", primary.get("model"))
    return prepare_wire(client, kwargs, provider=getattr(agent, "provider", ""),
        endpoint=getattr(agent, "base_url", ""), mode=getattr(agent, "api_mode", ""),
        model=model, legacy=lambda: legacy_preferences(model, agent),
        automatic=getattr(agent, "requested_provider", None) == "auto")

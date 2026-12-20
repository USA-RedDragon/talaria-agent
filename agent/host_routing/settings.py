from dataclasses import asdict
import time

from .base import HostRoutingError, HostTarget, NoEligibleHost, RequestContext, RoutingConnection, RuleSlice
from .policy import legacy_preferences
from .registry import new_host_routing_adapter, resolve_host_routing_connection
from .store import HostRuleStore, RevisionConflict, validate_identifier, validate_rule


_SURFACE = "chat_completions"


def _settings_connection(connection_id: str, model: str) -> RoutingConnection:
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from providers import get_provider_profile

    profile = get_provider_profile(connection_id)
    if profile is not None and profile.name == connection_id:
        registered = resolve_host_routing_connection(connection_id, profile.base_url, profile.api_mode)
        if new_host_routing_adapter(registered).capabilities(model, registered.api_mode).selector_scope != "none":
            try:
                runtime = resolve_runtime_provider(requested=connection_id, target_model=model)
            except (RuntimeError, ValueError, OSError):
                pass
            else:
                resolved = resolve_host_routing_connection(runtime["provider"], runtime["base_url"], runtime["api_mode"])
                if resolved.connection_id == connection_id:
                    return resolved
    return RoutingConnection(connection_id, "unsupported", "", _SURFACE)


def registered_discovery(connection_id: str):
    from providers import get_provider_profile

    profile = get_provider_profile(connection_id)
    if profile is not None and profile.name == connection_id:
        return profile.host_routing_discovery
    return None


def _catalog_projection(connection, caps, model: str, refresh: bool) -> dict:
    discover = registered_discovery(connection.connection_id) if caps.selector_scope != "none" else None
    if discover is None:
        hosts = [{"selector": None, "reported_format": None, "input_per_token": None, "output_per_token": None}]
        return {"catalog_status": "not_applicable", "observed_at": None,
                "hosts": hosts if caps.selector_scope == "connection" else []}
    wire_model, _, _ = connection.model_pin(model)
    snapshot = discover(wire_model, refresh)
    if snapshot is None:
        return {"catalog_status": "unavailable", "observed_at": None, "hosts": []}
    return {"catalog_status": "fresh" if snapshot.fresh else "stale", "observed_at": snapshot.observed_at,
            "hosts": [asdict(host) for host in snapshot.hosts]}


def read_host_rules(connection_id: str | None, model: str | None, refresh: bool) -> dict:
    state = HostRuleStore().read()
    rows = []
    if connection_id is not None or model is not None:
        validate_identifier(connection_id, "connection_id")
        validate_identifier(model, "model")
        connection = _settings_connection(connection_id, model)
        caps = new_host_routing_adapter(connection).capabilities(model, connection.api_mode)
        rows.append({"connection_id": connection_id, "model": model, "surface": connection.api_mode,
            **asdict(caps), **_catalog_projection(connection, caps, model, refresh)})
    return {**state, "capabilities": rows}


def _check_viable(rule) -> None:
    groups = {}
    for entry in rule["targets"]:
        groups.setdefault(entry["connection_id"], []).append(HostTarget(**entry))
    if len({(entry["connection_id"], entry["model"]) for entry in rule["targets"]}) > 16:
        raise ValueError("Too many host-rule connection and model pairs")
    for connection_id, targets in groups.items():
        if not rule["try_next"]:
            targets = targets[:1]
        for model in dict.fromkeys(target.model for target in targets):
            connection = _settings_connection(connection_id, model)
            subset = tuple(target for target in targets if target.model == model)
            adapter = new_host_routing_adapter(connection)
            wire_model, _, _ = connection.model_pin(model)
            caps = adapter.capabilities(model, connection.api_mode)
            discover = registered_discovery(connection_id) if caps.selector_scope != "none" else None
            known_endpoints = None
            if discover is not None:
                snapshot = discover(wire_model, False)
                known_endpoints = tuple((host.selector, host.reported_format)
                    for host in snapshot.hosts) if snapshot is not None and snapshot.fresh else ()
            try:
                attempts = adapter.plan(RuleSlice(subset, rule["try_next"], tuple(rule["formats"])),
                    RequestContext(model, wire_model, connection.api_mode, legacy=legacy_preferences(model),
                                   known_endpoints=known_endpoints))
            except HostRoutingError:
                continue
            if attempts:
                return
    raise NoEligibleHost()


def write_host_rule(payload: dict) -> dict:
    if payload.keys() != {"release_id", "expected_revision", "rule"}:
        raise ValueError("A write requires release_id, expected_revision, and rule")
    release_id, revision, rule = payload["release_id"], payload["expected_revision"], payload["rule"]
    validate_identifier(release_id, "release_id")
    if type(revision) is not int or revision < 0:
        raise ValueError("Invalid expected_revision")
    store = HostRuleStore()
    current = store.read()["revision"]
    if revision != current:
        raise RevisionConflict(revision, current)
    if rule is not None:
        validate_rule(rule)
        _check_viable(rule)
    return store.write(release_id, rule, expected_revision=revision)


_LAST_CATALOG_ATTEMPT: dict[tuple[str, str], float] = {}


def refresh_one_saved_catalog() -> None:
    from providers import get_provider_profile

    rules = HostRuleStore().read()["rules"]
    pairs = {(target["connection_id"], target["model"]) for rule in rules.values() for target in rule["targets"]}
    for key in _LAST_CATALOG_ATTEMPT.keys() - pairs:
        del _LAST_CATALOG_ATTEMPT[key]
    now = time.monotonic()
    for connection_id, model in sorted(pairs, key=lambda key: (_LAST_CATALOG_ATTEMPT.get(key, float("-inf")), key)):
        key = (connection_id, model)
        if now - _LAST_CATALOG_ATTEMPT.get(key, float("-inf")) < 300:
            continue
        discover = registered_discovery(connection_id)
        if discover is None:
            continue
        profile = get_provider_profile(connection_id)
        connection = resolve_host_routing_connection(connection_id, profile.base_url, profile.api_mode)
        if new_host_routing_adapter(connection).capabilities(model, connection.api_mode).selector_scope == "none":
            continue
        _LAST_CATALOG_ATTEMPT[key] = now
        wire_model, _, _ = connection.model_pin(model)
        discover(wire_model, False)
        return

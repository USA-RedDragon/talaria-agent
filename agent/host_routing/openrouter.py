from collections.abc import Mapping

from .base import (
    HostCapabilities,
    HostRuleUnsupported,
    NoEligibleHost,
    RequestContext,
    RoutingConnection,
    RuleSlice,
    WireAttempt,
)

from .catalog import HOST_SLUG, OPENROUTER_CATALOG_SOURCE, read_openrouter_catalog


def _strings(value) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)) or not all(isinstance(item, str) for item in value):
        raise NoEligibleHost()
    return tuple(item.strip().lower() for item in value)


def _scope_covers(prefix: str, slug: str) -> bool:
    return slug == prefix or slug.startswith(prefix + "/")


def _intersect_slugs(approved: str, restrictions: tuple[str, ...]) -> list[str]:
    if not restrictions or any(_scope_covers(slug, approved) for slug in restrictions):
        return [approved]
    return [slug for slug in restrictions if _scope_covers(approved, slug)]


def _narrow_selectors(targets, preferences, try_next: bool, known_endpoints, formats) -> list[str]:
    only = [_strings(pref.get("only")) for pref in preferences]
    ignored = tuple(dict.fromkeys(slug for pref in preferences for slug in _strings(pref.get("ignore"))))
    if any(not HOST_SLUG.fullmatch(slug) for slugs in (*only, ignored) for slug in slugs):
        raise NoEligibleHost()
    selected = []
    for target in targets if try_next else targets[:1]:
        if not target.selector or not HOST_SLUG.fullmatch(target.selector):
            continue
        matches = [target.selector]
        for restrictions in only:
            matches = [subset for slug in matches for subset in _intersect_slugs(slug, restrictions)]
        matches = list(dict.fromkeys(slug for slug in matches if not any(_scope_covers(skip, slug) for skip in ignored)))
        if known_endpoints is not None:
            matches = [slug for slug in matches if any(
                _scope_covers(slug, tag) and (not formats or reported in formats)
                and not any(_scope_covers(skip, tag) for skip in ignored)
                for tag, reported in known_endpoints
            )]
        if not try_next and len(matches) != 1:
            raise NoEligibleHost()
        selected.extend(matches)
    return list(dict.fromkeys(selected))


def _restrict_formats(formats: tuple[str, ...], preferences) -> tuple[str, ...]:
    for pref in preferences:
        required = _strings(pref.get("quantizations"))
        if not required:
            continue
        formats = tuple(item for item in formats if item in required) if formats else required
        if not formats:
            raise NoEligibleHost()
    return formats


class OpenRouterHostRouting:
    def __init__(self, connection: RoutingConnection):
        self.connection = connection

    def capabilities(self, model: str, surface: str) -> HostCapabilities:
        if surface != "chat_completions" or model.startswith("openrouter/") or ":" in model:
            return HostCapabilities("none", False, False)
        return HostCapabilities("provider_slug_scope", True, True, OPENROUTER_CATALOG_SOURCE)

    def plan(self, rule_slice: RuleSlice, request_context: RequestContext) -> tuple[WireAttempt, ...]:
        if self.capabilities(request_context.model, request_context.surface).selector_scope == "none":
            raise HostRuleUnsupported("OpenRouter cannot pin hosts for this request route. No request was sent.")
        expected_model, built_in_only, built_in_ignore = self.connection.model_pin(request_context.model)
        if request_context.wire_model != expected_model:
            raise HostRuleUnsupported("This OpenRouter model rewrites its route. No request was sent.")
        body_preferences = request_context.body.get("provider", {})
        if not isinstance(body_preferences, Mapping):
            raise NoEligibleHost()
        preferences = (*request_context.legacy, body_preferences, {"only": built_in_only, "ignore": built_in_ignore})
        try_next = rule_slice.try_next and all(pref.get("allow_fallbacks") is not False for pref in preferences)
        formats = _restrict_formats(rule_slice.formats, preferences)
        known = request_context.known_endpoints
        if known is None:
            snapshot = read_openrouter_catalog(expected_model)
            if snapshot is None or not snapshot.fresh:
                raise NoEligibleHost()
            known = tuple((host.selector, host.reported_format) for host in snapshot.hosts)
        slugs = _narrow_selectors(rule_slice.targets, preferences, try_next, known, formats)
        if not slugs:
            raise NoEligibleHost()
        provider = {"only": slugs, "allow_fallbacks": len(slugs) > 1}
        if len(slugs) > 1:
            provider["order"] = slugs.copy()
        if formats:
            provider["quantizations"] = list(formats)
        prices = {}
        for pref in preferences:
            caps = pref.get("max_price")
            if caps is None:
                continue
            if not isinstance(caps, Mapping):
                raise NoEligibleHost()
            for unit, limit in caps.items():
                if type(limit) not in (int, float) or not 0 <= limit < float("inf"):
                    raise NoEligibleHost()
                prices[unit] = min(prices.get(unit, limit), limit)
        if prices:
            provider["max_price"] = prices
        ignored = list(dict.fromkeys(slug for pref in preferences for slug in _strings(pref.get("ignore"))))
        if ignored:
            provider["ignore"] = ignored
        for key in ("require_parameters", "zdr", "enforce_distillable_text"):
            if any(pref.get(key) is True for pref in preferences):
                provider[key] = True
        if any(pref.get("data_collection") == "deny" for pref in preferences):
            provider["data_collection"] = "deny"
        return (WireAttempt(request_context.wire_model, self.connection.endpoint,
            headers={"X-OpenRouter-Cache": "false"}, body={"provider": provider},
            excluded_body=frozenset({"session_id"})),)

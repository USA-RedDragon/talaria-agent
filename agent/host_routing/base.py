from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol


class HostRoutingError(RuntimeError):
    pass


class HostRuleUnsupported(HostRoutingError):
    pass


class NoEligibleHost(HostRoutingError):
    def __init__(self):
        super().__init__("No allowed host can run this model. No request was sent to an unapproved host.")


class UnknownHostRoutingDriver(HostRuleUnsupported):
    pass


@dataclass(frozen=True)
class RoutingConnection:
    connection_id: str
    routing_driver: str
    endpoint: str
    api_mode: str
    routing_endpoint: str = ""
    display_name: str = "This connection"
    model_pins: tuple[tuple[str, str, tuple[str, ...]], ...] = ()

    def model_pin(self, model: str) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
        for logical, wire, selectors in self.model_pins:
            if model == logical:
                exclusions = tuple(dict.fromkeys(
                    slug for other, shared, pins in self.model_pins if shared == wire and other != logical
                    for slug in pins if other != shared and logical == wire
                ))
                return wire, selectors, exclusions
        return model, (), ()


@dataclass(frozen=True)
class HostCapabilities:
    selector_scope: str
    weight_formats: bool
    ordered_group: bool
    catalog_source: str | None = None


@dataclass(frozen=True)
class HostTarget:
    connection_id: str
    model: str
    selector: str | None


@dataclass(frozen=True)
class RuleSlice:
    targets: tuple[HostTarget, ...]
    try_next: bool
    formats: tuple[str, ...]


@dataclass(frozen=True)
class RequestContext:
    model: str
    wire_model: str
    surface: str
    legacy: Mapping[str, Any] = field(default_factory=dict)
    body: Mapping[str, Any] = field(default_factory=dict)
    known_endpoints: tuple[tuple[str, str | None], ...] | None = None


@dataclass(frozen=True)
class WireAttempt:
    model: str
    endpoint: str
    headers: Mapping[str, str] = field(default_factory=dict)
    body: Mapping[str, Any] = field(default_factory=dict)
    excluded_body: frozenset[str] = frozenset()

    def apply(self, kwargs: dict) -> dict:
        extra_body = {key: value for key, value in (kwargs.get("extra_body") or {}).items()
                      if key not in self.excluded_body}
        extra_body.update(self.body)
        kwargs = {**kwargs, "model": self.model}
        if extra_body or "extra_body" in kwargs:
            kwargs["extra_body"] = extra_body
        if self.headers:
            prohibited = {name.lower() for name in self.headers}
            kwargs["extra_headers"] = {
                **{name: value for name, value in (kwargs.get("extra_headers") or {}).items()
                   if name.lower() not in prohibited}, **self.headers,
            }
        return kwargs


class HostRoutingAdapter(Protocol):
    def capabilities(self, model: str, surface: str) -> HostCapabilities: ...

    def plan(self, rule_slice: RuleSlice, request_context: RequestContext) -> tuple[WireAttempt, ...]: ...

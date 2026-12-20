from .base import (
    HostCapabilities,
    HostRuleUnsupported,
    NoEligibleHost,
    RequestContext,
    RoutingConnection,
    RuleSlice,
    WireAttempt,
)


class FixedConnectionRouting:
    def __init__(self, connection: RoutingConnection):
        self.connection = connection

    def capabilities(self, model: str, surface: str) -> HostCapabilities:
        return HostCapabilities("connection", False, False, "connection_registration")

    def plan(self, rule_slice: RuleSlice, request_context: RequestContext) -> tuple[WireAttempt, ...]:
        if rule_slice.formats:
            raise HostRuleUnsupported("The selected connection cannot enforce weight formats. No request was sent.")
        if request_context.model != request_context.wire_model:
            raise HostRuleUnsupported("The selected connection rewrites this model. No request was sent.")
        targets = rule_slice.targets if rule_slice.try_next else rule_slice.targets[:1]
        if not any(target.selector is None for target in targets):
            raise NoEligibleHost()
        return (WireAttempt(request_context.wire_model, self.connection.endpoint),)

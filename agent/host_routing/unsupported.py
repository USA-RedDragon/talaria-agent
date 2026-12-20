from .base import HostCapabilities, HostRuleUnsupported, RequestContext, RoutingConnection, RuleSlice, WireAttempt


class UnsupportedHostRouting:
    def __init__(self, connection: RoutingConnection):
        self.connection = connection

    def capabilities(self, model: str, surface: str) -> HostCapabilities:
        return HostCapabilities("none", False, False)

    def plan(self, rule_slice: RuleSlice, request_context: RequestContext) -> tuple[WireAttempt, ...]:
        if rule_slice.targets:
            raise HostRuleUnsupported(
                f"{self.connection.display_name} does not support this host rule on the selected connection. "
                "No request was sent.")
        return ()

from functools import lru_cache
from urllib.parse import urlsplit

from .base import HostRoutingAdapter, RoutingConnection, UnknownHostRoutingDriver
from .fixed import FixedConnectionRouting
from .openrouter import OpenRouterHostRouting
from .unsupported import UnsupportedHostRouting


def _fixed_endpoint(connection: RoutingConnection) -> bool:
    if not connection.endpoint or connection.endpoint != connection.routing_endpoint:
        return False
    try:
        url = urlsplit(connection.endpoint)
    except ValueError:
        return False
    return (url.scheme == "https" and bool(url.hostname) and not url.username
            and not url.password and not url.query and not url.fragment)


@lru_cache(maxsize=256)
def new_host_routing_adapter(connection: RoutingConnection) -> HostRoutingAdapter:
    match connection.routing_driver:
        case "openrouter":
            if (connection.endpoint == connection.routing_endpoint == "https://openrouter.ai/api/v1"
                    and connection.api_mode == "chat_completions"):
                return OpenRouterHostRouting(connection)
        case "fixed":
            if connection.api_mode == "chat_completions" and _fixed_endpoint(connection):
                return FixedConnectionRouting(connection)
        case "unsupported":
            pass
        case _:
            raise UnknownHostRoutingDriver("Unknown host routing driver. No request was sent.")
    return UnsupportedHostRouting(connection)


def resolve_host_routing_connection(provider: str, endpoint: str, api_mode: str) -> RoutingConnection:
    from providers import get_provider_profile

    profile = get_provider_profile(provider) if isinstance(provider, str) and provider else None
    return RoutingConnection(
        connection_id=profile.name if profile else provider,
        routing_driver=profile.routing_driver if profile else "unsupported",
        endpoint=str(endpoint or "").rstrip("/"),
        api_mode=api_mode,
        routing_endpoint=profile.base_url.rstrip("/") if profile else "",
        display_name=(profile.display_name or profile.name) if profile else "This connection",
        model_pins=tuple((model, wire, selectors) for model, (wire, selectors) in profile.host_routing_model_pins.items())
        if profile else (),
    )

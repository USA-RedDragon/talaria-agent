import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

import httpx

from hermes_constants import get_routing_process_hermes_home
from utils import atomic_write_bytes

from .store import WEIGHT_FORMATS


OPENROUTER_CATALOG_SOURCE = "openrouter_public"
CATALOG_MAX_AGE = 3600
_CATALOG_REFRESH_AGE = 300
_MAX_CATALOG_BYTES = 1_048_576
_CATALOG_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*/[A-Za-z0-9][A-Za-z0-9_.-]*")
HOST_SLUG = re.compile(r"(?=.{1,128}\Z)[a-z0-9][a-z0-9_-]*(?:/[a-z0-9][a-z0-9_-]*)*")


@dataclass(frozen=True)
class CatalogHost:
    selector: str
    reported_format: str | None
    input_per_token: str | None = None
    output_per_token: str | None = None


@dataclass(frozen=True)
class CatalogSnapshot:
    observed_at: int
    hosts: tuple[CatalogHost, ...]

    @property
    def fresh(self) -> bool:
        return 0 <= time.time() - self.observed_at < CATALOG_MAX_AGE


def _cache_path(model: str) -> Path:
    tag = hashlib.sha256(model.encode("utf-8")).hexdigest()
    return get_routing_process_hermes_home() / "cache" / "model-host-catalog" / f"openrouter-{tag}.json"


def _price(value) -> str | None:
    if not isinstance(value, str) or not value or len(value) > 32:
        return None
    try:
        parsed = Decimal(value)
    except InvalidOperation:
        return None
    return value if parsed.is_finite() and parsed >= 0 else None


def _normalized_host(selector, weight, input_price=None, output_price=None) -> CatalogHost | None:
    if not isinstance(selector, str) or not HOST_SLUG.fullmatch(selector):
        return None
    reported = weight.lower() if isinstance(weight, str) and weight.lower() in WEIGHT_FORMATS else None
    return CatalogHost(selector, reported, _price(input_price), _price(output_price))


def _parse_openrouter_public(model: str, payload) -> tuple[CatalogHost, ...]:
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict) or data.get("id") != model or not isinstance(data.get("endpoints"), list):
        raise ValueError("OpenRouter returned a different or malformed model catalog")
    hosts = []
    for row in data["endpoints"]:
        if not isinstance(row, dict) or row.get("is_private") is True or row.get("private") is True:
            continue
        pricing = row.get("pricing")
        pricing = pricing if isinstance(pricing, dict) else {}
        host = _normalized_host(row.get("tag"), row.get("quantization"), pricing.get("prompt"), pricing.get("completion"))
        if host is not None:
            hosts.append(host)
    return tuple(sorted(dict.fromkeys(hosts), key=lambda host: (host.selector, host.reported_format or "")))


def read_openrouter_catalog(model: str) -> CatalogSnapshot | None:
    if not isinstance(model, str) or not _CATALOG_MODEL.fullmatch(model):
        return None
    try:
        with _cache_path(model).open("rb") as stream:
            data = json.loads(stream.read(_MAX_CATALOG_BYTES + 1))
        if not isinstance(data, dict) or type(data.get("observed_at")) is not int or not isinstance(data.get("hosts"), list):
            return None
        hosts = tuple(_normalized_host(row.get("selector"), row.get("reported_format"),
            row.get("input_per_token"), row.get("output_per_token")) for row in data["hosts"] if isinstance(row, dict))
        return CatalogSnapshot(data["observed_at"], tuple(host for host in hosts if host is not None))
    except (OSError, TypeError, UnicodeError, ValueError):
        return None


def _fetch_openrouter_catalog(model: str) -> tuple[CatalogHost, ...]:
    with httpx.Client(timeout=3, follow_redirects=False, trust_env=False) as client:
        with client.stream("GET", f"https://openrouter.ai/api/v1/models/{model}/endpoints") as response:
            if response.status_code == 404:
                return ()
            response.raise_for_status()
            raw = bytearray()
            for data in response.iter_bytes():
                raw.extend(data)
                if len(raw) > _MAX_CATALOG_BYTES:
                    raise ValueError("OpenRouter host catalog is too large")
            return _parse_openrouter_public(model, json.loads(raw))


def discover_openrouter_catalog(model: str, refresh: bool = False) -> CatalogSnapshot | None:
    if not _CATALOG_MODEL.fullmatch(model):
        return None
    cached = read_openrouter_catalog(model)
    if cached is not None and 0 <= time.time() - cached.observed_at < _CATALOG_REFRESH_AGE and not refresh:
        return cached
    try:
        snapshot = CatalogSnapshot(int(time.time()), _fetch_openrouter_catalog(model))
    except (httpx.HTTPError, UnicodeError, ValueError):
        return cached
    path = _cache_path(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(path, json.dumps(asdict(snapshot)).encode("utf-8"), mode=0o600, fsync_dir=True)
    return snapshot

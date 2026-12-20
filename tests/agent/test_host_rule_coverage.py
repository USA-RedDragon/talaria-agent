from types import SimpleNamespace

import httpx
from openai import OpenAI
import pytest

from agent.host_routing.base import HostRoutingError
from tests.agent.test_model_host_routing import MODEL, _send, _write_rule, wire


@pytest.mark.parametrize("spelling", [MODEL.upper(), f"{MODEL}:nitro", f"{MODEL}:floor", f"openrouter:{MODEL}",
                                     f"openrouter/{MODEL}"])
def test_unverified_openrouter_routing_spellings_cannot_bypass_a_rule(wire, spelling):
    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    try:
        _send(wire, {}, model=spelling)
    except HostRoutingError:
        pass
    assert captured == []


@pytest.mark.parametrize("suffix", ["free", "batch", "thinking", "extended"])
def test_distinct_sku_is_not_joined_by_stripping_its_suffix(wire, suffix):
    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    _send(wire, {}, model=f"{MODEL}:{suffix}")
    assert captured[0][1]["model"] == f"{MODEL}:{suffix}"
    assert "provider" not in captured[0][1]


def test_deepinfra_image_api_refuses_ruled_model(wire, monkeypatch):
    from plugins.image_gen import deepinfra

    store, captured, transport = wire
    _write_rule(store, "deepinfra")
    monkeypatch.setattr(deepinfra, "get_secret", lambda *_: "test-key")
    monkeypatch.setattr(deepinfra, "_live_models", lambda: [{"id": MODEL}])

    def client(**kwargs):
        return OpenAI(**kwargs, max_retries=0, http_client=httpx.Client(transport=transport))

    monkeypatch.setattr(deepinfra, "import_openai", lambda *_: (SimpleNamespace(OpenAI=client), None))
    result = deepinfra.DeepInfraImageGenProvider().generate("private input")
    assert captured == []
    assert result["error_type"] == "host_rule_refused"

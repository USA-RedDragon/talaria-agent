from types import SimpleNamespace

import httpx
from openai import OpenAI

from tests.agent.test_model_host_routing import MODEL, _write_rule, wire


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

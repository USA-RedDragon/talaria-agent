import sys
from contextlib import nullcontext
from types import SimpleNamespace

import httpx
import pytest
from openai import OpenAI

from agent.host_routing.base import HostRoutingError
from tests.agent.test_model_host_routing import MODEL, _write_rule, wire


@pytest.mark.parametrize("provider", ["openai", "groq", "deepinfra", "mistral", "xai", "elevenlabs"])
def test_cloud_transcription_refuses_before_audio_upload(wire, monkeypatch, tmp_path, provider):
    import requests
    from tools import transcription_cloud as cloud, transcription_tools as stt

    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"private audio")
    monkeypatch.setattr(stt, "_resolve_provider_key", lambda *_: "test-key")
    monkeypatch.setattr(stt, "_resolve_stt_language", lambda *args, **kwargs: None)
    monkeypatch.setattr("hermes_cli.config.get_env_value", lambda name, *args: "test-key" if name == "XAI_API_KEY" else "")
    monkeypatch.setattr(cloud, "_resolve_openai_audio_client_config", lambda: ("test-key", "https://fixture.invalid/v1"))

    def record(request):
        captured.append((str(request.url), request.content))
        return httpx.Response(200, json={"text": "fixture"})

    def sdk_client(**kwargs):
        kwargs.update(max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(record)))
        return OpenAI(**kwargs)

    def requests_send(url, *, data, files, **_):
        captured.append((url, data, files["file"][1].read()))
        return httpx.Response(200, json={"text": "fixture"})

    def mistral_send(**kwargs):
        captured.append((kwargs["model"], kwargs["file"]["content"].read()))
        return SimpleNamespace(text="fixture")

    monkeypatch.setattr("openai.OpenAI", sdk_client)
    monkeypatch.setattr(requests, "post", requests_send)
    monkeypatch.setattr(cloud, "_lazy_ensure_quietly", lambda *_: None)
    mistral = SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(complete=mistral_send)))
    monkeypatch.setitem(sys.modules, "mistralai.client", SimpleNamespace(Mistral=lambda **_: nullcontext(mistral)))
    result = getattr(cloud, f"_transcribe_{provider}")(str(audio), MODEL)
    assert captured == []
    assert result["success"] is False
    assert "No request was sent" in result["error"]


@pytest.mark.parametrize("provider", ["openai", "xai", "elevenlabs"])
def test_realtime_transcription_refuses_before_websocket(wire, monkeypatch, provider):
    from tools import transcription_streaming as stt

    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    creds = ("test-key", "https://fixture.invalid/v1")
    if provider == "openai":
        session = stt.OpenAIRealtimeSession(*creds, MODEL, None, None)
    elif provider == "xai":
        session = stt.XAIStreamingSession(*creds, MODEL, None)
    else:
        monkeypatch.setattr(stt, "ELEVENLABS_REALTIME_MODEL", MODEL)
        session = stt.ElevenLabsRealtimeSession(*creds, None)

    def open_ws(url, **_):
        captured.append(url)
        return SimpleNamespace(close=lambda: None)

    monkeypatch.setattr("websockets.sync.client.connect", open_ws)
    monkeypatch.setattr(session, "_loop", lambda _: {})
    try:
        session._session()
    except HostRoutingError:
        pass
    assert captured == []

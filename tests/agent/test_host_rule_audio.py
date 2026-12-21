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


@pytest.mark.parametrize("provider", ["openai", "deepinfra", "managed-openai", "elevenlabs", "mistral", "minimax",
                                      "gemini", "stream-openai", "stream-elevenlabs", "stream-gemini"])
def test_speech_synthesis_refuses_before_disclosing_text(wire, monkeypatch, tmp_path, provider):
    import requests
    from tools import tts_streaming, tts_tool, tts_tool_openai, tts_tool_providers

    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    model = MODEL
    output = str(tmp_path / "output.mp3")
    text = "private speech script"
    config = {name: {"model": model, "model_id": model, "api_key": "test-key"}
              for name in ("openai", "deepinfra", "elevenlabs", "mistral", "minimax", "gemini")}
    monkeypatch.setattr(tts_tool, "_resolve_provider_key", lambda *_: "test-key")
    monkeypatch.setattr(tts_streaming, "_gemini_key", lambda: "test-key")
    monkeypatch.setattr(tts_streaming, "_resolve_key", lambda *_: "test-key")
    monkeypatch.setattr(tts_tool_openai, "_resolve_openai_audio_client_config",
                        lambda: ("test-key", "https://fixture.invalid", provider == "managed-openai"))

    def sdk_send(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace(stream_to_file=lambda *_: None, audio_data="YQ==")

    def streaming_send(**kwargs):
        captured.append(kwargs)
        return nullcontext(SimpleNamespace(headers={}, iter_bytes=lambda: iter([b"a"])))

    def elevenlabs_send(**kwargs):
        captured.append(kwargs)
        return iter([b"a"])

    def post(url, **kwargs):
        captured.append((url, kwargs["json"]))
        response = httpx.Response(400, json={"error": {"message": "fixture"}}, request=httpx.Request("POST", url))
        return nullcontext(response) if provider == "stream-gemini" else response

    speech = SimpleNamespace(create=sdk_send, complete=sdk_send,
                             with_streaming_response=SimpleNamespace(create=streaming_send))
    sdk = SimpleNamespace(audio=SimpleNamespace(speech=speech),
                          text_to_speech=SimpleNamespace(convert=elevenlabs_send))
    monkeypatch.setattr(tts_tool, "_import_openai_client", lambda: lambda **_: sdk)
    monkeypatch.setattr("openai.OpenAI", lambda **_: sdk)
    monkeypatch.setattr(tts_tool, "_import_elevenlabs", lambda: lambda **_: sdk)
    monkeypatch.setattr(tts_tool, "_import_mistral_client", lambda: lambda **_: nullcontext(sdk))
    monkeypatch.setattr(requests, "post", post)
    error = None
    try:
        if provider in ("openai", "managed-openai"):
            tts_tool_openai._generate_openai_tts(text, output, config)
        elif provider == "deepinfra":
            tts_tool_openai._generate_deepinfra_tts(text, output, config)
        elif provider.startswith("stream-"):
            name = provider.removeprefix("stream-")
            streamer = {"openai": tts_streaming.OpenAIStreamer, "elevenlabs": tts_streaming.ElevenLabsStreamer,
                        "gemini": tts_streaming.GeminiStreamer}[name]
            list(streamer(config, config[name]).stream(text))
        else:
            suffix = "_tts" if provider in ("mistral", "minimax", "gemini") else ""
            getattr(tts_tool_providers, f"_generate_{provider}{suffix}")(text, output, config)
    except (RuntimeError, httpx.HTTPError) as exc:
        error = exc
    assert captured == []
    assert isinstance(error, HostRoutingError)


@pytest.mark.asyncio
async def test_qq_voice_adapter_refuses_to_upload_audio_to_a_ruled_model(wire, tmp_path):
    from plugins.platforms.qqbot.adapter import QQAdapter

    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    audio = tmp_path / "qq-sample.wav"
    audio.write_bytes(b"fixture private audio")

    def record(request):
        captured.append((str(request.url), request.content))
        return httpx.Response(200, json={"text": "fixture"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(record)) as client:
        adapter = SimpleNamespace(_http_client=client, _log_tag="fixture", _resolve_stt_config=lambda: {
            "base_url": "https://fixture.invalid/v1", "api_key": "test-key", "model": MODEL, "timeout": 2})
        result = await QQAdapter._call_stt(adapter, str(audio))
    assert captured == []
    assert result is None

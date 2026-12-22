import pytest


@pytest.mark.parametrize("provider,mode", [
    ("nous", "chat_completions"),
    ("openai-codex", "codex_responses"),
    ("xai-oauth", "codex_responses"),
])
def test_auxiliary_main_fallback_preserves_session_oauth_credentials(monkeypatch, provider, mode):
    import httpx
    import openai

    from agent import auxiliary_client as aux

    endpoint = "https://session-route.example/v1"
    runtime = {"provider": provider, "model": "session-model", "api_key": "synthetic-session-key",
               "base_url": endpoint, "api_mode": mode}
    ambient_reselections = []

    def ambient_creds(*args, **kwargs):
        ambient_reselections.append(True)
        return "synthetic-ambient-key", "https://ambient.example/v1"

    def ambient_nous(*args, **kwargs):
        key, url = ambient_creds()
        return openai.OpenAI(api_key=key, base_url=url), "ambient-model"

    def build_client(**kwargs):
        return openai.OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(
            lambda request: pytest.fail(f"unexpected network dispatch: {request.url}"),
        )))

    monkeypatch.setattr(aux, "_try_nous", ambient_nous)
    monkeypatch.setattr(aux, "_resolve_codex_credential_and_base", ambient_creds)
    monkeypatch.setattr(aux, "_resolve_xai_oauth_for_aux", ambient_creds)
    monkeypatch.setattr(aux, "_create_openai_client", build_client)
    monkeypatch.setattr(aux, "_is_provider_unhealthy", lambda *args, **kwargs: False)
    client, model, _ = aux._try_main_agent_model_fallback("custom", task="goal_judge", main_runtime=runtime)
    try:
        assert not ambient_reselections
        assert model == "session-model"
        raw = getattr(client, "_real_client", client)
        assert str(raw.base_url).rstrip("/") == endpoint
        assert raw.api_key == "synthetic-session-key"
        assert (isinstance(client, aux.CodexAuxiliaryClient)) is (mode == "codex_responses")
    finally:
        if client is not None:
            getattr(client, "_real_client", client).close()


def test_goal_auto_does_not_discover_global_route_if_session_main_is_unavailable(monkeypatch):
    from agent import auxiliary_client as aux
    from agent.auxiliary_unavailable import AuxiliaryClientUnavailable

    attempts = []

    def unavailable(provider, model, **kwargs):
        attempts.append((provider, model))
        return None, None

    monkeypatch.setattr(aux, "_get_cached_client", unavailable)
    monkeypatch.setattr(aux, "resolve_provider_client", unavailable)
    with pytest.raises(AuxiliaryClientUnavailable):
        aux.call_llm("goal_judge", provider="auto", main_runtime={"provider": "openrouter", "model": "session-model"},
                     messages=[{"role": "user", "content": "fixture"}])
    assert attempts == [("openrouter", "session-model")]


def test_goal_does_not_retry_pinned_nous_route_with_ambient_auth(monkeypatch):
    import httpx
    import openai

    from agent import auxiliary_client as aux

    endpoint = "https://session-route.example/v1"
    runtime = {"provider": "nous", "model": "session-model", "api_key": "synthetic-session-key",
               "base_url": endpoint, "api_mode": "chat_completions"}
    attempts = []
    refreshes = []

    def denied(request):
        attempts.append((request.url.host, request.headers.get("authorization")))
        return httpx.Response(401, json={"error": {"message": "fixture expired"}})

    client = openai.OpenAI(api_key=runtime["api_key"], base_url=endpoint, max_retries=0,
                           http_client=httpx.Client(transport=httpx.MockTransport(denied)))
    monkeypatch.setattr(aux, "_get_cached_client", lambda *args, **kwargs: (client, "session-model"))
    monkeypatch.setattr(aux, "_refresh_nous_auxiliary_client",
                        lambda **kwargs: (refreshes.append(True), None))
    try:
        with pytest.raises(openai.AuthenticationError):
            aux.call_llm("goal_judge", provider="nous", model="session-model", base_url=endpoint,
                         api_key=runtime["api_key"], main_runtime=runtime,
                         messages=[{"role": "user", "content": "fixture"}])
        assert attempts == [("session-route.example", "Bearer synthetic-session-key")]
        assert not refreshes
    finally:
        client.close()

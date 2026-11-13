"""Tests for Ollama num_ctx context length detection and injection.

Covers:
  agent/model_metadata.py — query_ollama_num_ctx()
  run_agent.py — _ollama_num_ctx detection + extra_body injection
"""

from unittest.mock import patch, MagicMock

import pytest


from agent.model_metadata import query_ollama_num_ctx, query_ollama_supports_vision


# ═══════════════════════════════════════════════════════════════════════
# Level 1: query_ollama_num_ctx — Ollama API interaction
# ═══════════════════════════════════════════════════════════════════════


def _mock_httpx_client(show_response_data, status_code=200, loaded=None):
    """Create a mock httpx.Client context manager that returns given /api/show data, and an
    /api/ps that lists *loaded* (``[(name, context_length)]``)."""
    mock_resp = MagicMock(status_code=status_code)
    mock_resp.json.return_value = show_response_data
    ps_resp = MagicMock(status_code=200)
    ps_resp.json.return_value = {"models": [{"name": n, "context_length": c} for n, c in (loaded or [])]}
    mock_client = MagicMock()
    mock_client.post.return_value = mock_resp
    mock_client.get.return_value = ps_resp
    mock_ctx = MagicMock()
    mock_ctx.__enter__ = MagicMock(return_value=mock_client)
    mock_ctx.__exit__ = MagicMock(return_value=False)
    return mock_ctx, mock_client


class TestQueryOllamaNumCtx:
    """Test the Ollama /api/show context length query."""

    def test_returns_the_served_window_not_model_info(self):
        """The loaded window (/api/ps), not the GGUF maximum: Ollama's /v1 ignores options.num_ctx."""
        show_data = {
            "model_info": {"llama.context_length": 131072},
            "parameters": "",
        }
        mock_ctx, _ = _mock_httpx_client(show_data, loaded=[("llama3.1:8b", 65536)])

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"):
            # httpx is imported inside the function — patch the module import
            import httpx
            with patch.object(httpx, "Client", return_value=mock_ctx):
                result = query_ollama_num_ctx("llama3.1:8b", "http://localhost:11434/v1")

        assert result == 65536

    def test_prefers_explicit_num_ctx_from_modelfile(self):
        """If the Modelfile sets num_ctx explicitly, that should take priority."""
        show_data = {
            "model_info": {"llama.context_length": 131072},
            "parameters": "num_ctx 32768\ntemperature 0.7",
        }
        mock_ctx, _ = _mock_httpx_client(show_data)

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"):
            import httpx
            with patch.object(httpx, "Client", return_value=mock_ctx):
                result = query_ollama_num_ctx("custom-model", "http://localhost:11434")

        assert result == 32768




    def test_strips_provider_prefix(self):
        """Should strip 'local:' prefix from model name before querying."""
        show_data = {
            "model_info": {"qwen2.context_length": 32768},
            "parameters": "",
        }
        mock_ctx, mock_client = _mock_httpx_client(show_data, loaded=[("qwen2.5:7b", 32768)])

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"):
            import httpx
            with patch.object(httpx, "Client", return_value=mock_ctx):
                result = query_ollama_num_ctx("local:qwen2.5:7b", "http://localhost:11434/v1")

        # Verify the post was called with stripped name (no "local:" prefix)
        call_args = mock_client.post.call_args_list[0]
        assert call_args.kwargs["json"]["name"] == "qwen2.5:7b"
        assert result == 32768




class TestQueryOllamaSupportsVision:
    """Test Ollama /api/show vision capability detection."""

    def test_returns_true_when_capabilities_include_vision(self):
        show_data = {"capabilities": ["completion", "vision"]}
        mock_ctx, _ = _mock_httpx_client(show_data)

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"):
            import httpx
            with patch.object(httpx, "Client", return_value=mock_ctx):
                result = query_ollama_supports_vision("gemma4:e2b", "http://localhost:11434/v1")

        assert result is True


    def test_falls_back_to_model_info_vision_block_count(self):
        show_data = {"model_info": {"gemma3.vision.block_count": 27}}
        mock_ctx, _ = _mock_httpx_client(show_data)

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"):
            import httpx
            with patch.object(httpx, "Client", return_value=mock_ctx):
                result = query_ollama_supports_vision("llava", "http://localhost:11434")

        assert result is True

    def test_returns_none_for_non_ollama_server(self):
        with patch("agent.model_metadata.detect_local_server_type", return_value="vllm"):
            result = query_ollama_supports_vision("llava", "http://localhost:8000/v1")
        assert result is None


# ═══════════════════════════════════════════════════════════════════════
# Level 3: init-order — compressor window must clamp to effective num_ctx
# (#57275 residual claim 3 / #60103 init-order half)
# ═══════════════════════════════════════════════════════════════════════


def _build_agent(cfg, probed_ctx, base_url="http://localhost:11434/v1", server_type="ollama"):
    import agent.context_compressor as cc_mod
    with (
        patch("agent.agent_init_ollama.detect_local_server_type", return_value=server_type),
        patch("model_tools.get_tool_definitions", return_value=[]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("hermes_cli.config.load_config", return_value=cfg),
        patch("hermes_cli.config.load_config_readonly", return_value=cfg),
        patch(
            "agent.model_metadata.get_model_context_length",
            return_value=probed_ctx,
        ),
        patch.object(
            cc_mod, "get_model_context_length", return_value=probed_ctx,
        ),
    ):
        from run_agent import AIAgent
        return AIAgent(
            model="gemma3:27b",
            api_key="ollama",
            base_url=base_url,
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )


class TestCompressorClampsToNumCtx:
    """A config setting ONLY model.ollama_num_ctx (no model.context_length)
    must not leave the compressor targeting the probed model window while
    requests run at the smaller served num_ctx."""

    def test_num_ctx_only_config_clamps_compressor_window(self):
        agent = _build_agent(
            {"agent": {}, "model": {"ollama_num_ctx": 65536}}, probed_ctx=262144
        )
        assert agent._ollama_num_ctx == 65536
        # The compressor must target the served window, not the probed 256K —
        # otherwise its trigger sits far above what the server accepts and
        # compaction never fires (#57275 claim 3).
        assert agent.context_compressor.context_length == 65536
        assert agent.context_compressor.threshold_tokens < 65536

    def test_larger_num_ctx_does_not_inflate_compressor_window(self):
        agent = _build_agent(
            {"agent": {}, "model": {"ollama_num_ctx": 131072}}, probed_ctx=65536
        )
        # num_ctx above the resolved window must not RAISE the compressor
        # window: the clamp is one-directional.
        assert agent.context_compressor.context_length == 65536


class TestServedNumCtxSatisfiesTheFloor:
    """#100437: the 64K floor judges the window a local Ollama server actually serves. A Modelfile
    or model.ollama_num_ctx at 64K+ is usable even when the GGUF metadata advertises 40K, so
    construction must succeed; the compressor still targets the smaller probed window."""

    def test_explicit_num_ctx_above_the_floor_admits_a_small_metadata_window(self):
        agent = _build_agent({"agent": {}, "model": {"ollama_num_ctx": 65536}}, probed_ctx=40960)
        assert agent._ollama_num_ctx == 65536
        assert agent.context_compressor.context_length == 40960  # one-directional clamp unchanged

    def test_served_window_counts_only_for_a_local_endpoint(self):
        """Only a local server honours num_ctx; a stale override must not admit a hosted 40K model."""
        with pytest.raises(ValueError, match="below the minimum"):
            _build_agent({"agent": {}, "model": {"ollama_num_ctx": 65536}}, probed_ctx=40960,
                         base_url="https://openrouter.ai/api/v1")


class TestFloorRefusalNamesTheLocalServerHonestly:
    """#87075: a local OpenAI-compatible server without /api/show (llama.cpp, vLLM) that serves a
    sub-64K window must get server-agnostic guidance — raise the server's context or set
    model.ollama_num_ctx — while a hosted route keeps the model.context_length advice."""

    def test_local_refusal_names_server_flag_and_num_ctx_key(self):
        with pytest.raises(ValueError) as exc:
            _build_agent({"agent": {}, "model": {}}, probed_ctx=32768, base_url="http://127.0.0.1:8422/v1")
        msg = str(exc.value)
        assert "model.ollama_num_ctx" in msg

    def test_hosted_refusal_keeps_context_length_advice(self):
        with pytest.raises(ValueError, match="model.context_length") as exc:
            _build_agent({"agent": {}, "model": {}}, probed_ctx=32768, base_url="https://openrouter.ai/api/v1")
        assert "ollama_num_ctx" not in str(exc.value)


# ═══════════════════════════════════════════════════════════════════════
# Level 4: model.ollama_num_ctx belongs to the self-hosted route only.
# A config that pins num_ctx for its local Ollama must not clamp a hosted
# or process-backed model the same session (or another chat) runs on.
# ═══════════════════════════════════════════════════════════════════════

_OLLAMA_URL = "http://ollama.example.internal:11434/v1"
_HOSTED_URL = "https://llm.example.com/v1"
_WINDOWS = {_OLLAMA_URL: 262144, _HOSTED_URL: 1_000_000}
_PIN_CFG = {"agent": {}, "model": {"ollama_num_ctx": 131072}}


def _window_for(model, base_url="", *args, **kwargs):
    return _WINDOWS.get((base_url or "").rstrip("/"), 262144)


def _server_type_for(base_url, api_key=""):
    return "ollama" if (base_url or "").rstrip("/") == _OLLAMA_URL else None


@pytest.fixture
def route_env():
    import agent.context_compressor as cc_mod
    from contextlib import ExitStack
    with ExitStack() as stack:
        for target, kwargs in (
            ("model_tools.get_tool_definitions", {"return_value": []}),
            ("model_tools.check_toolset_requirements", {"return_value": {}}),
            ("hermes_cli.config.load_config", {"return_value": _PIN_CFG}),
            ("hermes_cli.config.load_config_readonly", {"return_value": _PIN_CFG}),
            ("agent.model_metadata.get_model_context_length", {"side_effect": _window_for}),
            ("agent.agent_init_ollama.detect_local_server_type", {"side_effect": _server_type_for}),
            ("agent.agent_init_ollama.query_ollama_num_ctx", {"return_value": None}),
        ):
            stack.enter_context(patch(target, **kwargs))
        stack.enter_context(patch("agent.process_bootstrap.OpenAI"))
        stack.enter_context(patch.object(cc_mod, "get_model_context_length", side_effect=_window_for))
        yield


def _make_agent(base_url, model, **kwargs):
    from run_agent import AIAgent
    return AIAgent(
        model=model, provider="custom", api_key="sk-test", base_url=base_url,
        quiet_mode=True, skip_context_files=True, skip_memory=True, **kwargs,
    )


def _wire_options(agent):
    from agent.chat_completion_helpers import _build_api_kwargs_for_mode
    kwargs = _build_api_kwargs_for_mode(agent, [{"role": "user", "content": "hi"}], [])
    return (kwargs.get("extra_body") or {}).get("options")


def _assert_on_ollama(agent):
    assert agent._ollama_num_ctx == 131072
    assert agent.context_compressor.context_length == 131072
    assert _wire_options(agent) == {"num_ctx": 131072}


def _assert_on_hosted(agent):
    assert agent._ollama_num_ctx is None
    assert agent.context_compressor.context_length == 1_000_000
    assert _wire_options(agent) is None


class TestNumCtxPinIsScopedToTheSelfHostedRoute:
    def test_pin_applies_on_the_ollama_route(self, route_env):
        _assert_on_ollama(_make_agent(_OLLAMA_URL, "qwen3:32b"))

    def test_pin_neither_sent_nor_capping_on_a_hosted_route(self, route_env):
        ollama = _make_agent(_OLLAMA_URL, "qwen3:32b")
        hosted = _make_agent(_HOSTED_URL, "big-model")
        _assert_on_ollama(ollama)
        _assert_on_hosted(hosted)

    def test_process_provider_is_not_a_num_ctx_route(self):
        """``process://`` routes count as local endpoints (unqualified host) but never serve num_ctx."""
        from types import SimpleNamespace
        from agent.agent_init_ollama import _route_serves_num_ctx
        from agent.model_metadata import is_local_endpoint
        url = "process://claude-subscription"
        assert is_local_endpoint(url)
        assert not _route_serves_num_ctx(SimpleNamespace(base_url=url, api_key=""))

    def test_hosted_ollama_cloud_is_not_a_num_ctx_route(self):
        from types import SimpleNamespace
        from agent.agent_init_ollama import _route_serves_num_ctx
        with patch("agent.agent_init_ollama.detect_local_server_type", return_value="ollama") as probe:
            assert not _route_serves_num_ctx(SimpleNamespace(base_url="https://ollama.com/v1", api_key=""))
        probe.assert_not_called()

    def test_switch_from_ollama_to_hosted_and_back(self, route_env):
        agent = _make_agent(_OLLAMA_URL, "qwen3:32b")
        _assert_on_ollama(agent)
        agent.switch_model("big-model", "custom", api_key="sk-test", base_url=_HOSTED_URL,
                           api_mode="chat_completions")
        _assert_on_hosted(agent)
        agent.switch_model("qwen3:32b", "custom", api_key="sk-test", base_url=_OLLAMA_URL,
                           api_mode="chat_completions")
        _assert_on_ollama(agent)

    def test_switch_from_hosted_onto_ollama_picks_up_the_pin(self, route_env):
        agent = _make_agent(_HOSTED_URL, "big-model")
        _assert_on_hosted(agent)
        agent.switch_model("qwen3:32b", "custom", api_key="sk-test", base_url=_OLLAMA_URL,
                           api_mode="chat_completions")
        _assert_on_ollama(agent)

    def test_fallback_to_hosted_and_primary_restore(self, route_env):
        from agent.error_classifier import FailoverReason
        agent = _make_agent(_OLLAMA_URL, "qwen3:32b", fallback_model={
            "provider": "custom", "model": "big-model", "base_url": _HOSTED_URL, "api_key": "sk-test",
        })
        assert agent._try_activate_fallback(FailoverReason.rate_limit)
        _assert_on_hosted(agent)
        agent._rate_limited_until = 0
        assert agent._restore_primary_runtime()
        _assert_on_ollama(agent)


"""Init-time local-server (Ollama) num_ctx detection and the compressor clamp to it."""

from __future__ import annotations

from agent.agent_runtime_helpers import _ra
from agent.model_metadata import (
    _infer_provider_from_url, _is_ollama_server, detect_local_server_type, query_ollama_num_ctx,
)
from agent.process_transport import is_local_server


def _route_serves_num_ctx(agent) -> bool:
    """True when the active route is a self-hosted server Hermes recognizes (Ollama, llama.cpp,
    vLLM, LM Studio). ``model.ollama_num_ctx`` describes that server's window; a hosted API
    (Ollama Cloud included) or a ``process://`` provider in the same config must never be clamped
    to it."""
    if not agent.base_url or _infer_provider_from_url(agent.base_url) is not None:
        return False
    _key = agent.api_key if isinstance(agent.api_key, str) else ""
    try:
        return detect_local_server_type(agent.base_url, api_key=_key or "") is not None
    except Exception:
        return False


def _configure_ollama_num_ctx(agent, _model_cfg, _config_context_length):
    # num_ctx is the window the server serves: model.ollama_num_ctx if set, else model.context_length
    # (the user's word wins over any probe), else the window Ollama reports it serves. Never the
    # GGUF maximum: Ollama's /v1 ignores options.num_ctx, so a larger value was never allocated.
    agent._ollama_num_ctx: int | None = None
    _override = _model_cfg.get("ollama_num_ctx") if isinstance(_model_cfg, dict) else None
    if _override is not None:
        try:
            _pinned = int(_override)
        except (TypeError, ValueError):
            _pinned = None
            _ra().logger.debug("Invalid ollama_num_ctx config value: %r", _override)
        if _pinned is not None and _route_serves_num_ctx(agent):
            agent._ollama_num_ctx = _pinned
        elif _pinned is not None:
            _ra().logger.debug(
                "model.ollama_num_ctx=%d ignored for %s at %s: not a self-hosted inference server",
                _pinned, agent.model, agent.base_url or agent.provider,
            )
            return
    if agent._ollama_num_ctx is None and (is_local_server(agent.base_url, agent.provider) or _route_serves_num_ctx(agent)):
        try:
            # api_key may be a callable (Entra token provider); detection needs a string.
            _key = agent.api_key if isinstance(agent.api_key, str) else ""
            if _config_context_length:
                # An explicit model.context_length is the window on an Ollama route, larger or
                # smaller than a probe would say: the user's word wins, so no probe (it may load
                # the model) and the compressor clamp below cannot undercut it.
                if _is_ollama_server(agent.base_url, _key or ""):
                    agent._ollama_num_ctx = _config_context_length
            else:
                _detected = query_ollama_num_ctx(agent.model, agent.base_url, api_key=_key or "")
                if _detected and _detected > 0:
                    agent._ollama_num_ctx = _detected
        except Exception as exc:
            _ra().logger.debug("Local server num_ctx detection failed: %s", exc)
    if agent._ollama_num_ctx and not getattr(agent, "quiet_mode", True):
        # Name the real source: a config override is honoured on any local server, /api/show is Ollama-only.
        _ra().logger.info(
            "Local server num_ctx: will request %d tokens (%s)",
            agent._ollama_num_ctx,
            "model.ollama_num_ctx" if _override is not None else
            "model.context_length" if _config_context_length else "the window Ollama serves",
        )


def _clamp_compressor_to_ollama_num_ctx(agent):
    # Recalibrate the compressor to the served window: every request runs at num_ctx, so a
    # trigger derived from the probed model window could sit above it and never fire.
    # A config that sets only model.ollama_num_ctx (without model.context_length) previously left the
    # compressor targeting the probed window while the server truncated/rejected at num_ctx — the compaction
    # trigger could sit several times ABOVE the real served window and never fire. Clamp the compressor's
    # window to the effective num_ctx so threshold math operates on the context the server actually serves.
    # (Overlaps #60103's silent-clamp dead zone; this is the init-order half.)
    _cc_window = getattr(agent.context_compressor, "context_length", 0) or 0
    if agent._ollama_num_ctx and agent._ollama_num_ctx > 0 and _cc_window and agent._ollama_num_ctx < _cc_window:
        _ra().logger.info(
            "Compressor window clamped to Ollama num_ctx: %d -> %d",
            _cc_window, agent._ollama_num_ctx,
        )
        agent.context_compressor.update_model(
            model=agent.model, context_length=agent._ollama_num_ctx, base_url=agent.base_url,
            api_key=getattr(agent, "api_key", ""), provider=agent.provider, api_mode=agent.api_mode,
        )


def refresh_ollama_num_ctx(agent) -> None:
    """Re-resolve num_ctx for the route a live agent was just moved to (``/model``, fallback).

    Construction resolves it once; without this the previous route's value kept being sent and
    kept clamping the compressor of a hosted model, and a session moved onto Ollama sent none.
    """
    try:
        from hermes_cli.config import load_config_readonly
        _model_cfg = (load_config_readonly() or {}).get("model", {})
    except Exception:
        _model_cfg = {}
    _configure_ollama_num_ctx(agent, _model_cfg, getattr(agent, "_config_context_length", None))
    if getattr(agent, "context_compressor", None) is not None:
        _clamp_compressor_to_ollama_num_ctx(agent)

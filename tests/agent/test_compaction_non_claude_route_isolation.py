"""A chat whose main model is not Claude summarises only on its own routes, never on a Claude route.

The realistic trap: the instance default (``model.provider`` in config) is Anthropic and an Anthropic
key is available, while this chat runs on a local Ollama model (or an OpenRouter non-Claude model)
and ``auxiliary.compression`` names no model. When the chat's summary call fails, every fallback the
compressor and the auxiliary client walk (main-model retry, main-agent-model net, discovery chain,
stall retry) must stay on the chat's own provider.

Only the lowest client constructors are faked (``OpenAI`` in the auxiliary client and
``build_anthropic_client``), so the real route resolution runs; every endpoint contacted is recorded.
Synthetic data only.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import openai
import pytest

from tests.fixtures.legacy_seed import create_session, owner_store

SID = "20261213_150000_routeiso"
CLAUDE = "claude-sonnet-4-5"
OLLAMA_URL = "http://127.0.0.1:11434/v1"
OPENROUTER_URL = "https://openrouter.ai/api/v1"
SUMMARY = "## Active Task\nKeep porting the parser."


def _instance_config(**compression):
    """The instance default is Claude on Anthropic; the chat below runs on something else."""
    return {
        "model": {"default": CLAUDE, "provider": "anthropic"},
        "auxiliary": {"compression": dict(compression)} if compression else {},
        "compression": {"protect_first_n": 2, "protect_last_n": 4},
    }


class _Contacts:
    """Every endpoint a client was built for and every request actually sent."""

    def __init__(self, fail_hosts):
        self.built: list[tuple[str, str]] = []
        self.sent: list[tuple[str, str, str]] = []
        self.fail_hosts = tuple(fail_hosts)

    def anthropic_touched(self):
        return [c for c in self.built + [(k, u) for k, u, _ in self.sent]
                if c[0] == "anthropic" or "anthropic" in str(c[1]).lower()] + [
            s for s in self.sent if "claude" in s[2].lower()]

    def openai_cls(self):
        contacts = self

        class _Completions:
            def __init__(self, base_url):
                self._base_url = base_url

            def create(self, **kwargs):
                model = str(kwargs.get("model") or "")
                contacts.sent.append(("openai", self._base_url, model))
                if any(h in self._base_url for h in contacts.fail_hosts):
                    request = httpx.Request("POST", self._base_url + "/chat/completions")
                    raise openai.InternalServerError(
                        "upstream overloaded", response=httpx.Response(503, request=request), body=None)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=SUMMARY, tool_calls=None,
                                                                     reasoning_content=None),
                                             finish_reason="stop")],
                    model=model, usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15))

        class _FakeOpenAI:
            def __init__(self, api_key=None, base_url=None, **kwargs):
                self.api_key, self.base_url = api_key, str(base_url or "")
                contacts.built.append(("openai", self.base_url))
                self.chat = SimpleNamespace(completions=_Completions(self.base_url))

            def close(self):
                pass

        return _FakeOpenAI

    def build_anthropic(self, token, base_url, *args, **kwargs):
        self.built.append(("anthropic", str(base_url)))
        contacts = self

        class _Messages:
            def create(self, **kw):
                contacts.sent.append(("anthropic", str(base_url), str(kw.get("model") or "")))
                raise AssertionError("a non-Claude chat's summary reached Anthropic")

            stream = create

        return SimpleNamespace(messages=_Messages(), close=lambda: None)


@pytest.fixture(autouse=True)
def _fresh_aux_state():
    from agent import auxiliary_client as ac
    ac.shutdown_cached_clients()
    ac._reset_aux_unhealthy_cache()
    yield
    ac.shutdown_cached_clients()
    ac._reset_aux_unhealthy_cache()


@pytest.fixture
def db(tmp_path):
    database = owner_store(tmp_path)
    create_session(database, SID, "cli", model="qwen3:32b")
    yield database
    database.close()


def _long_chat(rounds=30):
    msgs = [{"role": "user", "content": "Port the parser to the new tokenizer."},
            {"role": "assistant", "content": "Starting."}]
    for i in range(rounds):
        msgs += [{"role": "user", "content": f"step {i}: " + "token stream detail " * 40},
                 {"role": "assistant", "content": f"done step {i}: " + "parser note " * 40}]
    return msgs


def _run(db, *, chat, config, fail_hosts, compress):
    """Build a real AIAgent for ``chat`` under ``config`` and run ``compress(agent)``; return the contacts."""
    from run_agent import AIAgent

    contacts = _Contacts(fail_hosts)
    env = {"ANTHROPIC_API_KEY": "sk-ant-synthetic-test-key", "OPENROUTER_API_KEY": "sk-or-synthetic"}
    with patch.dict(os.environ, env), \
         patch("hermes_cli.config.load_config_readonly", return_value=json.loads(json.dumps(config))), \
         patch("hermes_cli.config.load_config", return_value=json.loads(json.dumps(config))), \
         patch("model_tools.get_tool_definitions", return_value=[]), \
         patch("model_tools.check_toolset_requirements", return_value={}), \
         patch("agent.process_bootstrap.OpenAI"), \
         patch("agent.auxiliary_client.OpenAI", contacts.openai_cls()), \
         patch("agent.anthropic_adapter.build_anthropic_client", side_effect=contacts.build_anthropic), \
         patch("agent.context_compressor.get_model_context_length", return_value=131_072), \
         patch("agent.model_metadata.get_model_context_length", return_value=131_072), \
         patch("agent.auxiliary_client.time.sleep"):
        agent = AIAgent(api_key=chat["api_key"], base_url=chat["base_url"], model=chat["model"],
                        provider=chat["provider"], quiet_mode=True, persistence=db, session_id=SID,
                        skip_context_files=True, skip_memory=True)
        agent.compression_in_place = True
        compress(agent)
    return contacts


OLLAMA_CHAT = {"provider": "custom", "model": "qwen3:32b", "base_url": OLLAMA_URL, "api_key": "ollama"}
OPENROUTER_CHAT = {"provider": "openrouter", "model": "qwen/qwen3-235b-a22b", "base_url": OPENROUTER_URL,
                   "api_key": "sk-or-synthetic"}


def _auto(agent):
    agent._compress_context(_long_chat(), None, approx_tokens=120_000, task_id="t")


def _manual(agent):
    from agent.conversation_compression_manual import CompressRequest, compress_now
    compress_now(agent, _long_chat(), CompressRequest(), task_id="t")


CHATS = [(OLLAMA_CHAT, "127.0.0.1:11434"), (OPENROUTER_CHAT, "openrouter.ai")]
CHAT_IDS = ["ollama", "openrouter"]
CONFIGS = {
    "aux-unset": _instance_config(),
    "aux-auto": _instance_config(provider="auto"),
    "main-model-listed": _instance_config(main_model_providers=["custom", "openrouter"]),
}


@pytest.mark.parametrize("compress", [_auto, _manual], ids=["auto", "manual"])
@pytest.mark.parametrize("config", list(CONFIGS.values()), ids=list(CONFIGS))
@pytest.mark.parametrize("chat,host", CHATS, ids=CHAT_IDS)
def test_failed_summary_never_falls_back_to_claude(db, chat, host, config, compress):
    contacts = _run(db, chat=chat, config=config, fail_hosts=[host], compress=compress)
    assert contacts.sent, "the summary was never attempted on the chat's own route"
    assert all(host in url for _, url, _ in contacts.sent), contacts.sent
    assert not contacts.anthropic_touched(), contacts.anthropic_touched()


@pytest.mark.parametrize("chat,host", CHATS, ids=CHAT_IDS)
def test_healthy_summary_stays_on_the_chats_own_route(db, chat, host):
    contacts = _run(db, chat=chat, config=_instance_config(), fail_hosts=[], compress=_auto)
    assert contacts.sent and all(host in url for _, url, _ in contacts.sent), contacts.sent
    assert {m for _, _, m in contacts.sent} == {chat["model"]}
    assert not contacts.anthropic_touched()


# --------------------------------------------------------------------------- fenced chat, Claude in every chain
#
# The instance mirrors a real self-hosted layout: Claude is the default, the main fallback chain and the
# compression fallback chain both name Claude, and a profile fences chats on the local model. A fenced chat's
# allowed set is its own provider; every rung that names Claude must be refused.

JUDGE_URL = "http://judge.invalid:11434/v1"
JUDGE_MODEL = "qwen3-35b-a3b"
CLAUDE_FALLBACK = [{"provider": "anthropic", "model": CLAUDE}]


def _fenced_config(**extra):
    cfg = _instance_config(fallback_chain=list(CLAUDE_FALLBACK))
    cfg.update({
        "providers": {"local-judge": {"api": JUDGE_URL, "default_model": JUDGE_MODEL, "models": [JUDGE_MODEL]}},
        "fallback_providers": list(CLAUDE_FALLBACK),
        "model_profiles": [
            {"name": "Open models", "match": {"providers": ["local-judge"], "models": [JUDGE_MODEL]},
             "settings": {"fence": True}},
            {"name": "Default", "match": {"providers": ["*"]}, "settings": {}}],
    })
    cfg.update(extra)
    return cfg


FENCED_CHAT = {"provider": "custom", "model": JUDGE_MODEL, "base_url": JUDGE_URL, "api_key": "no-key",
               "requested_provider": "local-judge"}


def _fenced_run(db, compress, config=None, fail_hosts=("judge.invalid",)):
    from run_agent import AIAgent

    def _named(agent):
        agent.requested_provider = FENCED_CHAT["requested_provider"]
        compress(agent)
    return _run(db, chat=FENCED_CHAT, config=config or _fenced_config(), fail_hosts=list(fail_hosts),
                compress=_named)


def _hygiene(agent):
    agent._compress_context(_long_chat(), "", approx_tokens=120_000, task_id="t", trigger="gateway_hygiene")


def _in_a_turn(agent):
    """Compaction inside run_conversation, where the turn binds the chat's identity."""
    from agent import model_profiles as mp
    with mp.bind_chat(agent):
        agent._compress_context(_long_chat(), None, approx_tokens=120_000, task_id="t")


@pytest.mark.parametrize("compress", [_auto, _manual, _hygiene, _in_a_turn],
                         ids=["auto", "manual", "gateway-hygiene", "in-turn"])
def test_fenced_chat_never_reaches_claude_through_any_fallback(db, compress):
    contacts = _fenced_run(db, compress)
    assert contacts.sent, "the summary was never attempted on the chat's own route"
    assert all("judge.invalid" in url for _, url, _ in contacts.sent), contacts.sent
    assert not contacts.anthropic_touched(), contacts.anthropic_touched()


def test_positive_control_unfenced_chat_with_claude_fallback_does_reach_claude(db):
    """Proves the recorder sees a Claude contact: without a fence, the configured Claude chain is legal."""
    cfg = _fenced_config(model_profiles=[{"name": "Default", "match": {"providers": ["*"]}, "settings": {}}])
    contacts = _fenced_run(db, _auto, config=cfg)
    assert contacts.anthropic_touched(), (contacts.built, contacts.sent)


JUDGE_FALLBACK = {"provider": "local-judge", "model": "qwen3-8b"}


@pytest.mark.parametrize("bound", [False, True], ids=["outside-turn", "in-turn"])
def test_fenced_chat_stall_retry_skips_claude_and_pins_its_own_next_entry(db, bound):
    """A stalled summary retries once on the first usable ``auxiliary.compression.fallback_chain`` entry.
    For a fenced chat a Claude entry is not usable: the one retry must go to the next allowed entry, never
    be spent on a route the fence refuses, whether or not a turn bound the chat (hygiene, /compress and
    idle compaction run outside a turn)."""
    import contextlib
    import time

    from agent.context_compressor import _SUMMARY_ROUTE_PIN
    from agent.conversation_compression import _retry_compression_on_fallback_chain

    pinned: list = []
    cfg = _fenced_config()
    cfg["auxiliary"]["compression"]["fallback_chain"] = list(CLAUDE_FALLBACK) + [JUDGE_FALLBACK]

    def _worker(fence):
        route = _SUMMARY_ROUTE_PIN.get() or {}
        pinned.append(route.get("label"))
        return [{"role": "user", "content": "compacted"}], "prompt"

    def _stall(agent):
        from agent import model_profiles as mp
        with (mp.bind_chat(agent) if bound else contextlib.nullcontext()):
            _retry_compression_on_fallback_chain(
                worker=_worker, messages=[{"role": "user", "content": "x"}], system_prompt_fallback="p",
                idle_timeout_seconds=5.0, total_ceiling_seconds=10.0,
                precommit_deadline_monotonic=time.monotonic() + 10.0, telemetry_agent=agent,
                escalate_deterministic=True)

    contacts = _fenced_run(db, _stall, config=cfg)
    assert pinned == ["fallback_chain[1](local-judge)"], pinned
    assert not contacts.anthropic_touched()


@pytest.mark.parametrize("bound", [False, True], ids=["outside-turn", "in-turn"])
def test_fenced_chat_pinned_stall_retry_never_reaches_claude(db, bound):
    """The stall retry itself: the summary call runs with the stall route pinned, as
    ``_run_pinned_compression_retry`` does, whether or not a turn bound the chat."""
    import contextlib
    from agent.context_compressor import pin_summary_route
    from agent.conversation_compression import resolve_compression_fallback_route

    def _retry(agent):
        from agent import model_profiles as mp
        with (mp.bind_chat(agent) if bound else contextlib.nullcontext()):
            route = resolve_compression_fallback_route()
            if route is None:
                return
            with pin_summary_route(route), contextlib.suppress(Exception):
                agent.context_compressor._call_summary_llm(
                    [{"role": "system", "content": "s"}, {"role": "user", "content": "summarise"}], 0.0)

    contacts = _fenced_run(db, _retry)
    assert not contacts.anthropic_touched(), contacts.anthropic_touched()


@pytest.mark.parametrize("chat,host", CHATS, ids=CHAT_IDS)
def test_stall_retry_routes_never_name_claude(db, chat, host):
    """The stall retry pins ``auxiliary.compression.fallback_chain[0]``; with none configured it pins
    nothing but the deterministic summary, which makes no provider call at all."""
    from agent.conversation_compression import _stall_retry_routes

    def _check(agent):
        routes = _stall_retry_routes(True)
        assert [r.get("deterministic") for r in routes] == [True], routes
        assert not any("anthropic" in json.dumps(r).lower() or "claude" in json.dumps(r).lower() for r in routes)

    contacts = _run(db, chat=chat, config=_instance_config(), fail_hosts=[host], compress=_check)
    assert not contacts.anthropic_touched()

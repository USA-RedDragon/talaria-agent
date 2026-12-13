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


def _run(db, *, chat, config, fail_hosts, compress, windows=None):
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
         patch("agent.context_compressor.get_model_context_length", side_effect=windows or (lambda *a, **k: 131_072)), \
         patch("agent.model_metadata.get_model_context_length", side_effect=windows or (lambda *a, **k: 131_072)), \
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


def _fenced_run(db, compress, config=None, fail_hosts=("judge.invalid",), windows=None):
    from run_agent import AIAgent

    def _named(agent):
        agent.requested_provider = FENCED_CHAT["requested_provider"]
        compress(agent)
    return _run(db, chat=FENCED_CHAT, config=config or _fenced_config(), fail_hosts=list(fail_hosts),
                compress=_named, windows=windows)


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


# --------------------------------------------------------------------------- the production layout
#
# Shaped like a real instance: ``auxiliary.compression`` names a Claude pool and a Haiku model, the Claude
# pools summarise on their own main model (``main_model_providers``), ``main_model_when_larger`` is on, and the
# Claude pool is also the main and compression fallback. A profile fences chats on the local model. Every
# provider name that reaches the client chokepoint behind the fence (``_resolve_provider_client_impl``) is
# recorded, so a Claude route is caught even though no Claude pool client exists in the test.

POOL = "claude-pool"
HAIKU = "claude-haiku-5-5"
POOL_FALLBACK = [{"provider": POOL, "model": HAIKU}]


def _production_config(fenced=True):
    cfg = _fenced_config()
    cfg["model"] = {"default": "claude-opus-5-5", "provider": POOL}
    cfg["auxiliary"] = {"compression": {
        "provider": POOL, "model": HAIKU, "main_model_when_larger": True,
        "main_model_providers": [POOL, "claude-jaam"], "fallback_chain": list(POOL_FALLBACK)},
        "rule_extractor": {"provider": POOL, "model": HAIKU}}
    cfg["fallback_providers"] = list(POOL_FALLBACK)
    cfg["delegation"] = {"backends": {"model_map": {"options": [
        {"name": "haiku", "provider": POOL, "model": HAIKU}]}}}
    cfg["compression"] = {**cfg["compression"], "rule_extractor_routes": ["haiku"]}
    if not fenced:
        cfg["model_profiles"] = [{"name": "Default", "match": {"providers": ["*"]}, "settings": {}}]
    return cfg


def _windows(model, *args, **kwargs):
    """The local chat model has the larger window; Haiku's is smaller."""
    return 1_000_000 if "qwen" in str(model).lower() else 200_000


def _production_run(db, compress, *, fenced=True, fail=True):
    from agent import auxiliary_client as ac

    reached: list[str] = []
    real = ac._resolve_provider_client_impl

    def _record(provider, *args, **kwargs):
        reached.append(str(provider))
        return real(provider, *args, **kwargs)

    with patch.object(ac, "_resolve_provider_client_impl", side_effect=_record):
        contacts = _fenced_run(db, compress, config=_production_config(fenced),
                               fail_hosts=("judge.invalid",) if fail else (), windows=_windows)
    claude = [p for p in reached if "claude" in p.lower() or "anthropic" in p.lower()]
    return contacts, reached, claude


def _digest(agent):
    import contextlib
    with contextlib.suppress(Exception):
        agent.context_compressor._call_summary_llm(
            [{"role": "user", "content": "digest this chunk"}], 0.0, digest=True)


def _rule_extractor(agent):
    from agent import model_profiles as mp
    from agent import rule_extractor as rx
    with mp.bind_chat(agent):
        rx.extract(SID, [{"role": "user", "content": "Never deploy on Fridays."}])


PRODUCTION_PATHS = [_auto, _manual, _hygiene, _in_a_turn, _digest, _rule_extractor]
PRODUCTION_IDS = ["auto", "manual", "gateway-hygiene", "in-turn", "digest", "rule-extractor"]


@pytest.mark.parametrize("fail", [True, False], ids=["summary-fails", "summary-ok"])
@pytest.mark.parametrize("compress", PRODUCTION_PATHS, ids=PRODUCTION_IDS)
def test_fenced_chat_never_reaches_the_claude_pool_compression_route(db, compress, fail):
    contacts, reached, claude = _production_run(db, compress, fail=fail)
    assert not claude, reached
    assert not contacts.anthropic_touched(), contacts.anthropic_touched()
    assert all("judge.invalid" in url for _, url, _ in contacts.sent), contacts.sent


def test_fenced_chat_stall_retry_never_pins_the_claude_pool(db):
    import time
    from agent.context_compressor import _SUMMARY_ROUTE_PIN
    from agent.conversation_compression import _retry_compression_on_fallback_chain

    pinned: list = []

    def _stall(agent):
        _retry_compression_on_fallback_chain(
            worker=lambda fence: pinned.append((_SUMMARY_ROUTE_PIN.get() or {}).get("label")) or (
                [{"role": "user", "content": "compacted"}], "p"),
            messages=[{"role": "user", "content": "x"}], system_prompt_fallback="p", idle_timeout_seconds=5.0,
            total_ceiling_seconds=10.0, precommit_deadline_monotonic=time.monotonic() + 10.0,
            telemetry_agent=agent, escalate_deterministic=True)

    _contacts, reached, claude = _production_run(db, _stall)
    assert pinned == ["deterministic fallback summary"], pinned
    assert not claude, reached


def test_unfenced_larger_window_chat_summarises_on_its_own_provider(db):
    """``main_model_when_larger``: a non-Claude chat whose window beats the compression model's summarises on
    its own model, with no profile needed. The Claude pool is a plugin provider absent here, so the probe's
    lookup of the compression model is stood in (its window comes from ``_windows``)."""
    from agent.conversation_compression_feasibility import ensure_compression_feasibility_checked
    from agent.model_metadata import MINIMUM_CONTEXT_LENGTH

    def _probed_then_auto(agent):
        ensure_compression_feasibility_checked(agent, MINIMUM_CONTEXT_LENGTH)
        _auto(agent)

    pool = SimpleNamespace(base_url="process://claude-pool", api_key="")
    with patch("agent.auxiliary_client.get_text_auxiliary_client", return_value=(pool, HAIKU)):
        contacts, reached, claude = _production_run(db, _probed_then_auto, fenced=False, fail=False)
    assert contacts.sent and all("judge.invalid" in url for _, url, _ in contacts.sent), contacts.sent
    assert {m for _, _, m in contacts.sent} == {JUDGE_MODEL}
    assert not claude, reached


def test_positive_control_unfenced_failure_does_reach_the_claude_pool(db):
    """Without a fence the configured Claude pool fallback is legal and the recorder sees it."""
    _contacts, reached, claude = _production_run(db, _auto, fenced=False, fail=True)
    assert claude, reached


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

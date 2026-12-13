"""A chat whose main model is not Claude never sends anything to a Claude provider, under any failure.

Jacob's instance: ``local-judge`` (Qwen) is a named custom provider; the profile ``Open models`` fences chats
that run on it. An unlocked Qwen chat once ran on the instance default ``claude-pool`` with the Qwen model id,
and the fence then listed ``claude-pool`` as the chat's own provider. No endpoint is contacted.
"""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import model_profiles as mp

URL = 'http://judge.invalid:11434/v1'
MODEL = 'qwen3.6-35b-a3b-iq4xs'
CFG = {
    'providers': {'local-judge': {'api': URL, 'default_model': MODEL, 'models': [MODEL]}},
    'model_profiles': [
        {'name': 'Open models', 'match': {'providers': ['local-judge'], 'models': [MODEL]},
         'settings': {'fence': True}},
        {'name': 'Default', 'match': {'providers': ['*']}, 'settings': {}}],
}
QWEN = {'provider': 'custom', 'requested_provider': 'local-judge', 'base_url': URL, 'model': MODEL}
MISROUTED = {'provider': 'claude-pool', 'requested_provider': 'claude-pool', 'model': MODEL}


@pytest.fixture(autouse=True)
def home(monkeypatch):
    from hermes_constants import get_hermes_home
    profile = get_hermes_home()
    profile.mkdir(parents=True, exist_ok=True)
    (profile / 'config.yaml').write_text(json.dumps(CFG))
    monkeypatch.setattr('hermes_cli.config.load_config_readonly', lambda: CFG)


def test_a_named_custom_chat_matches_its_profile_by_the_configured_name():
    only_by_name = {'model_profiles': [
        {'name': 'Open', 'match': {'providers': ['local-judge']}, 'settings': {'fence': True}},
        {'name': 'Default', 'match': {'providers': ['*']}, 'settings': {}}]}
    ident = mp.identity(SimpleNamespace(**QWEN))
    assert ident['provider'] == 'local-judge', ident
    assert mp.profile_for(ident, only_by_name)['name'] == 'Open'
    assert {'local-judge', 'custom'} <= mp.allowed_providers(ident, {**CFG, **only_by_name})


def test_a_fenced_chat_on_a_claude_provider_is_refused_with_a_clear_error():
    refusal = mp.main_route_refusal(mp.identity(SimpleNamespace(**MISROUTED)))
    assert refusal and 'claude-pool' in refusal and MODEL in refusal and 'Open models' in refusal, refusal
    assert mp.main_route_refusal(mp.identity(SimpleNamespace(**QWEN))) is None
    claude = {'provider': 'claude-pool', 'model': 'claude-sonnet-5-5'}
    assert mp.main_route_refusal(mp.identity(SimpleNamespace(**claude))) is None


def test_a_model_only_request_for_a_configured_model_runs_on_the_provider_that_serves_it():
    from gateway.platforms.api_server import APIServerAdapter
    from gateway.config import PlatformConfig
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    kwargs = {'provider': 'claude-pool', 'api_key': 'k', 'base_url': 'process://claude-pool'}
    model, *_ = adapter._select_agent_runtime(
        kwargs, 'claude-sonnet-5-5', requested_model=MODEL, requested_provider=None, route=None,
        session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None)
    assert model == MODEL
    assert kwargs['requested_provider'] == 'local-judge' and kwargs['base_url'].startswith(URL), kwargs


def test_a_qwen_model_that_no_entry_serves_is_refused_not_sent_to_the_default_claude_provider():
    from gateway.platforms.api_server import APIServerAdapter
    from gateway.config import PlatformConfig
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    kwargs = {'provider': 'claude-pool', 'api_key': 'k', 'base_url': 'process://claude-pool'}
    with patch('hermes_cli.runtime_provider_custom.find_custom_provider_identity_by_model', return_value=None), \
            pytest.raises(RuntimeError, match='claude-pool'):
        adapter._select_agent_runtime(
            kwargs, 'claude-sonnet-5-5', requested_model=MODEL, requested_provider=None, route=None,
            session_model=None, confirmed_runtime_lock=False, gateway_session_key=None, session_id=None)


class _Down(ConnectionError):
    pass


def _first_call_fails(monkeypatch, cfg):
    monkeypatch.setattr('hermes_cli.config.load_config_readonly', lambda: cfg)
    from providers import register_provider
    from providers.base import ProviderProfile
    import agent.auxiliary_client as aux
    from run_agent import AIAgent

    class Pool(ProviderProfile):
        def fallback_route(self, *, model):
            return {'provider': 'claude-credits', 'model': model}

    register_provider(Pool(name='claude-pool'))
    register_provider(ProviderProfile(name='claude-credits'))
    with patch('model_tools.get_tool_definitions', return_value=[]), \
            patch('model_tools.check_toolset_requirements', return_value={}), \
            patch('agent.process_bootstrap.OpenAI'):
        agent = AIAgent(api_key='k', base_url=URL, quiet_mode=True, skip_context_files=True, skip_memory=True,
                        fallback_model=[{'provider': 'claude-pool', 'model': 'claude-sonnet-5-5'},
                                        {'provider': 'claude-credits', 'model': 'claude-sonnet-5-5'},
                                        {'provider': 'anthropic', 'model': 'claude-sonnet-5-5'}])
    agent.provider, agent.requested_provider, agent.model, agent.base_url = 'custom', 'local-judge', MODEL, URL
    agent.client = MagicMock()
    agent.client.chat.completions.create.side_effect = _Down('judge is down')
    agent._cached_system_prompt, agent._use_prompt_caching = 'You are helpful.', False
    agent.tool_delay, agent.compression_enabled, agent.save_trajectories = 0, False, False
    reached = []
    real = aux._resolve_provider_client_impl
    with patch.object(aux, '_resolve_provider_client_impl',
                      side_effect=lambda provider, *a, **k: reached.append(provider) or (None, None)), \
            patch('agent.turn_recovery.interruptible_backoff_sleep', return_value=False), \
            patch('time.sleep', return_value=None):
        result = agent.run_conversation('hello')
    assert real
    return agent, reached, result


def test_an_unlocked_qwen_chat_whose_first_call_fails_never_reaches_a_claude_provider(monkeypatch):
    agent, reached, result = _first_call_fails(monkeypatch, CFG)
    print('RESULT', repr(result), reached)
    assert reached == [], reached
    assert agent.provider == 'custom' and agent.model == MODEL


def test_positive_control_without_the_fence_the_failed_call_does_reach_claude(monkeypatch):
    _agent, reached, _ = _first_call_fails(monkeypatch, {'model_profiles': [CFG['model_profiles'][1]]})
    assert 'claude-pool' in reached, reached

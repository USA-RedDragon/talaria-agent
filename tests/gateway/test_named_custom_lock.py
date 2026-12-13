"""A named custom provider keeps its configured name through resolution and the model lock.

Jacob's ``local-judge`` entry resolves to the bare billing class ``custom``; the name only survives in
``requested_provider``. The API resolver dropped it, so a confirmed lock on ``local-judge`` compared
against ``custom`` and failed every turn. No endpoint is contacted.
"""
import json
from types import SimpleNamespace

import pytest

URL = 'http://judge.invalid:11434/v1'
MODEL = 'qwen3.6-35b-a3b-iq4xs'
CONFIG = {'providers': {'local-judge': {'api': URL, 'default_model': MODEL}}}


@pytest.fixture
def home(monkeypatch):
    from gateway import run
    from hermes_constants import get_hermes_home
    profile = get_hermes_home()
    profile.mkdir(parents=True, exist_ok=True)
    (profile / 'config.yaml').write_text(json.dumps(CONFIG))
    monkeypatch.setattr(run, '_hermes_home', profile)
    return profile


def test_the_api_resolver_keeps_the_configured_provider_name(home):
    from gateway.platforms.api_server import _resolve_request_runtime_agent_kwargs
    runtime = _resolve_request_runtime_agent_kwargs('local-judge', target_model=MODEL)
    assert runtime['base_url'].startswith(URL)
    assert runtime['requested_provider'] == 'local-judge', runtime


def test_the_runner_resolver_keeps_the_configured_provider_name(home):
    from gateway.run import _resolve_runtime_agent_kwargs_for_provider
    runtime = _resolve_runtime_agent_kwargs_for_provider('local-judge', target_model=MODEL)
    assert runtime['requested_provider'] == 'local-judge', runtime


def test_override_merge_carries_the_requested_provider():
    from gateway.platforms.api_server import _apply_runtime_agent_overrides
    kwargs = {'provider': 'anthropic', 'requested_provider': 'anthropic'}
    _apply_runtime_agent_overrides(kwargs, {'provider': 'custom', 'requested_provider': 'local-judge'})
    assert kwargs == {'provider': 'custom', 'requested_provider': 'local-judge'}


def test_a_lock_on_a_named_custom_provider_settles_on_its_own_runtime(api, home):
    """The production turn path builds the agent without ``_hermes_api_runtime``."""
    agent = SimpleNamespace(provider='custom', requested_provider='local-judge', base_url=URL, model=MODEL)
    runtime = api._turn_runtime_metadata(
        agent, route={'provider': 'local-judge', 'model': MODEL},
        requested_runtime={'provider': 'local-judge', 'model': MODEL},
        route_source='session_model_lock', confirmed_runtime_lock=True)
    assert runtime['provider'] == 'local-judge', runtime


def test_a_lock_still_fails_when_another_endpoint_served_the_turn(api, home):
    agent = SimpleNamespace(provider='custom', requested_provider='custom', base_url='http://other.invalid/v1',
                            model=MODEL)
    with pytest.raises(RuntimeError, match='confirmed model lock runtime mismatch'):
        api._turn_runtime_metadata(
            agent, route={'provider': 'local-judge', 'model': MODEL},
            requested_runtime={'provider': 'local-judge', 'model': MODEL},
            route_source='session_model_lock', confirmed_runtime_lock=True)

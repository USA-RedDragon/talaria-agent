import pytest

from agent.anthropic_adapter import build_anthropic_kwargs
from agent.bedrock_adapter import bedrock_static_context_length
from agent.context_pin import advertised_context_length
from agent.reasoning_timeouts import get_reasoning_stale_timeout_floor


@pytest.mark.parametrize(("slug", "window"), [
    ("claude-opus-6-0", 1_000_000),
    ("claude-haiku-6.0", 1_000_000),
    ("claude-sonnet-4-7-20261222", 1_000_000),
    ("claude-sonnet-4-6[1m]", 1_000_000),
    ("claude-opus-4-20250514", 200_000),
    ("claude-haiku-4.5", 200_000),
])
def test_anthropic_offline_context_rule_is_shared_with_bedrock(slug, window, monkeypatch):
    monkeypatch.setattr("agent.model_metadata._load_model_metadata_disk_cache", dict)
    assert advertised_context_length(f"anthropic/{slug}") == window
    assert bedrock_static_context_length(f"us.anthropic.{slug}") == window


@pytest.mark.parametrize(("model", "cap"), [
    ("claude-opus-4-50", 128_000),
    ("claude-opus-4-9", 128_000),
    ("us.anthropic.claude-opus-4-20250514-v1:0", 32_000),
    ("anthropic/claude-sonnet-4.6[1m]", 64_000),
])
def test_anthropic_output_ceiling_uses_parsed_version(model, cap):
    kwargs = build_anthropic_kwargs(model, [{"role": "user", "content": "hi"}], None, None, None)
    assert kwargs["max_tokens"] == cap


@pytest.mark.parametrize(("model", "floor"), [
    ("claude-opus-6-0", 240),
    ("us.anthropic.claude-opus-5-6-v1:0", 240),
    ("claude-opus-4-6-thinking", 240),
    ("anthropic/claude-sonnet-4-6[1m]", 180),
    ("claude-3-opus-20240229", None),
])
def test_anthropic_reasoning_timeout_tracks_family(model, floor):
    assert get_reasoning_stale_timeout_floor(model) == floor

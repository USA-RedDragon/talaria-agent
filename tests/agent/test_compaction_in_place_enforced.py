"""compression.in_place=false is refused: compaction never ends a chat's session for a new id."""

import logging
from types import SimpleNamespace

import pytest

from agent import compaction_settings
from agent.agent_init import _parse_compression_config


@pytest.fixture(autouse=True)
def _fresh_warning(monkeypatch):
    monkeypatch.setattr(compaction_settings, "_IN_PLACE_REFUSED_WARNED", False)


@pytest.mark.parametrize("cfg", [None, {}, {"in_place": True}, {"in_place": "yes"}])
def test_in_place_is_on_by_default_and_when_asked(cfg, caplog):
    with caplog.at_level(logging.WARNING):
        assert compaction_settings.compaction_in_place(cfg) is True
    assert "refused" not in caplog.text


@pytest.mark.parametrize("value", [False, "false", "no", 0, "off"])
def test_a_configured_false_is_refused_and_logged_once(value, caplog):
    with caplog.at_level(logging.WARNING):
        assert compaction_settings.compaction_in_place({"in_place": value}) is True
        assert compaction_settings.compaction_in_place({"in_place": value}) is True
    assert caplog.text.count("compression.in_place=false is refused") == 1


def test_the_agent_settings_stay_in_place_when_the_config_says_false():
    agent = SimpleNamespace(model="m", provider="openrouter", api_mode="chat_completions", quiet_mode=True)
    assert _parse_compression_config(agent, {"compression": {"in_place": False}}).in_place is True
    assert _parse_compression_config(agent, {}).in_place is True

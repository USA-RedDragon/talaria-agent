"""gateway.replay_buffer_events: the replay ring's event count cap per session."""

import pytest

from tui_gateway import event_replay
from tui_gateway.event_replay import events_since, is_truncated, reset_replay_state


@pytest.fixture(autouse=True)
def _clean():
    reset_replay_state()
    yield
    reset_replay_state()


def _config(monkeypatch, cfg):
    import hermes_cli.config

    monkeypatch.setattr(hermes_cli.config, "load_config", lambda: cfg)


def _reply(sid, deltas):
    for i in range(deltas):
        event_replay._stamp_event({"jsonrpc": "2.0", "method": "event", "params": {
            "type": "message.delta", "session_id": sid, "payload": {"text": f"chunk {i:05d} "}}})


def test_default_keeps_upstreams_count_cap(monkeypatch):
    _config(monkeypatch, {})
    _reply("s1", 5000)
    assert len(events_since("s1", 0)) == event_replay._REPLAY_BUFFER_MAX
    assert is_truncated("s1", 0)


def test_zero_replays_a_long_reply_from_its_start(monkeypatch):
    # A 60 KB reply is about 5000 deltas: far under the byte cap, far over 512 events.
    _config(monkeypatch, {"gateway": {"replay_buffer_events": 0}})
    _reply("s1", 5000)
    events = events_since("s1", 0)
    assert len(events) == 5000
    assert events[0]["payload"]["text"] == "chunk 00000 "
    assert not is_truncated("s1", 0)


def test_zero_still_bounded_by_bytes(monkeypatch):
    _config(monkeypatch, {"gateway": {"replay_buffer_events": 0}})
    monkeypatch.setattr(event_replay, "_REPLAY_BUFFER_BYTES_MAX", 4096)
    _reply("s1", 1000)
    events = events_since("s1", 0)
    assert 0 < len(events) < 1000
    assert is_truncated("s1", 0)


def test_a_larger_count_cap(monkeypatch):
    _config(monkeypatch, {"gateway": {"replay_buffer_events": 2000}})
    _reply("s1", 3000)
    events = events_since("s1", 0)
    assert len(events) == 2000
    assert events[0]["payload"]["text"] == "chunk 01000 "


@pytest.mark.parametrize("bad", [-1, "many", True, None])
def test_bad_values_keep_the_default(monkeypatch, bad):
    _config(monkeypatch, {"gateway": {"replay_buffer_events": bad}})
    _reply("s1", 600)
    assert len(events_since("s1", 0)) == event_replay._REPLAY_BUFFER_MAX


def test_unreadable_config_keeps_the_default(monkeypatch):
    import hermes_cli.config

    def boom():
        raise OSError("no config")

    monkeypatch.setattr(hermes_cli.config, "load_config", boom)
    _reply("s1", 600)
    assert len(events_since("s1", 0)) == event_replay._REPLAY_BUFFER_MAX


def test_config_is_read_once(monkeypatch):
    reads = []

    def load():
        reads.append(1)
        return {"gateway": {"replay_buffer_events": 0}}

    import hermes_cli.config

    monkeypatch.setattr(hermes_cli.config, "load_config", load)
    _reply("s1", 50)
    assert len(reads) == 1

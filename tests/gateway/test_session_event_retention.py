import json

from gateway.session_events import SessionEvents


def test_settlement_retires_only_its_generation_and_keeps_replay(monkeypatch):
    from tui_gateway import event_replay

    monkeypatch.setattr(event_replay, '_replay_events_config', 4)
    events = SessionEvents()
    with events.lock:
        events.execution = {'execution_generation': 7, 'admission_id': 'a'}
        events.origin = {'replay_epoch': 'carrier', 'seq': 91}
        observed = []
        events.observers.add(lambda frame: observed.append(frame['params']))
        for kind, payload in [('tool.start', {'tool_id': 'child', 'name': 'delegate_task'}),
                              ('tool.progress', {'tool_id': 'child', 'message': 'working'}),
                              ('message.delta', {'text': 'quoted 🐈' * 1000})]:
            events.publish('chat', payload, event_type=kind)
            events.note_turn(7, kind, payload)
            events.note_progress(7, kind, payload)
            events.note_reply(7, kind, payload)
        events.retire_turn(6)
        assert events.turn_for(7) and events.progress_for(7) and events.reply_for(7)
        events.retire_turn(7)
        assert not events.turn_for(7) and not events.progress_for(7) and not events.reply_for(7)
        events.origin = None
        events.execution = {}
        events.publish('chat', {'quote': 'abc', 'text': 'steer'}, event_type='session.updated')
        for cursor in range(5):
            replay = events.since(events.epoch, cursor)
            assert not replay['snapshot_required']
            assert json.dumps(replay['events']) == json.dumps(observed[cursor:])
        events.publish('chat', {})
        assert events.since(events.epoch, 0)['snapshot_required']
        assert events.since('carrier', 1)['snapshot_required']
        assert events.since(events.epoch, 1)['events'] == observed[1:]
        events.release()


def test_spill_keeps_order_status_and_shortening_across_repeated_reads(monkeypatch):
    from tui_gateway import event_replay

    monkeypatch.setattr(SessionEvents, 'TURN_BYTES', 12_000)
    monkeypatch.setattr(event_replay, '_replay_events_config', 0)
    events = SessionEvents()
    with events.lock:
        def emit(kind, payload):
            events.publish('chat', payload, event_type=kind)
            events.note_turn(1, kind, payload)

        emit('thinking.delta', {'text': 'old'})
        emit('tool.progress', {'tool_id': 'child', 'message': 'old'})
        for i in range(12):
            emit('tool.complete', {'tool_id': str(i), 'result': '🐈' * 9000})
        spill = events._turn['spill']
        assert spill and not spill.closed
        assert len(events.turn_for(1)) == 14
        emit('thinking.delta', {'text': 'new'})
        emit('tool.progress', {'tool_id': 'child', 'message': 'new'})
        emit('message.delta', {'text': 'foo'})
        emit('message.delta', {'text': 'bar'})
        frames = events.turn_for(1)
        assert [f['seq'] for f in frames] == [*range(3, 17), 18]
        assert all(f['payload']['result'] == '🐈' * 4096 + '\n[... shortened]' for f in frames[:12])
        assert frames[-1]['payload'] == {'text': 'foobar'}
        assert events.turn_for(1) == frames
        replay = events.since(events.epoch, 0)['events']
        assert len(replay) == 18 and replay[2]['payload']['result'] == '🐈' * 9000
        assert sum(len(raw) for _, raw, _ in event_replay._replay_buffers[events._key]) < 12_000
        events.retire_turn(1)
        assert spill.closed
        assert events.since(events.epoch, 2)['events'] == replay[2:]
        events.release()


def test_frozen_turn_survives_later_spill_and_retirement(monkeypatch):
    events = SessionEvents()
    monkeypatch.setattr(SessionEvents, 'TURN_HOT_FRAMES', 1)
    with events.lock:
        events.note_turn(1, 'tool.start', {'tool_id': 'first'})
        events.note_turn(1, 'message.delta', {'text': 'one'})
        frozen = events.freeze_turn(1)
        events.note_turn(1, 'message.delta', {'text': 'two'})
        events.note_turn(1, 'tool.start', {'tool_id': 'second'})
        events.retire_turn(1)
    assert [f['payload'] for f in events.project_turn(frozen)] == [{'tool_id': 'first'}, {'text': 'one'}]


def test_spill_failure_preserves_prefix_and_tail_without_retrying_every_delta(monkeypatch):
    from gateway import session_events

    calls = []

    def unavailable(*args, **kwargs):
        calls.append(1)
        raise OSError('full')

    events = SessionEvents()
    monkeypatch.setattr(SessionEvents, 'TURN_HOT_FRAMES', 1)
    monkeypatch.setattr(session_events.tempfile, 'TemporaryFile', unavailable)
    with events.lock:
        for n in range(5):
            events.note_turn(1, 'tool.start', {'tool_id': str(n)})
        assert [f['payload']['tool_id'] for f in events.turn_for(1)] == ['0', '1', '2', '3', '4']
        assert len(calls) == 1

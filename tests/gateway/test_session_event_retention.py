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

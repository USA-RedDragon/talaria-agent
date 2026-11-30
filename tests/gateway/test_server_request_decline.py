"""A viewer that cannot show a server request (the Talaria hub has no sudo card) answers it with an error.
That settles the request at once when no other attached viewer is left to answer, instead of holding the
tool call for the 120 s timeout; while another viewer can still answer, the request stays open for it."""
import threading
import time

from gateway.session_events import SessionEvents


class _Peer:
    def __init__(self):
        self.frames = []

    def write(self, frame):
        self.frames.append(frame)
        return True

    def close(self):
        pass


def _wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def _ask(events):
    from gateway.session_sudo_prompt import ask_sudo
    out = {}
    worker = threading.Thread(target=lambda: out.setdefault('value', ask_sudo(events, 's1', 'sudo true')))
    started = time.monotonic()
    worker.start()
    return worker, out, started


def _request(peer):
    _wait_for(lambda: any(f.get('method') == 'sudo' for f in peer.frames))
    return next(f for f in peer.frames if f.get('method') == 'sudo')


def _decline(request_id):
    return {'jsonrpc': '2.0', 'id': request_id, 'error': {'code': -32601, 'message': 'not supported'}}


def test_the_only_viewer_declining_settles_the_request_at_once():
    from gateway.session_server_requests import resolve
    events, hub = SessionEvents(), _Peer()
    events.fanout.attach(hub)
    worker, out, started = _ask(events)
    request = _request(hub)
    assert resolve(_decline(request['id']), transport=hub)
    worker.join(5)
    assert out['value'] == ''
    assert time.monotonic() - started < 3


def test_a_decline_leaves_the_request_to_a_viewer_that_can_answer():
    from gateway.session_server_requests import resolve
    events, hub, tui = SessionEvents(), _Peer(), _Peer()
    events.fanout.attach(hub)
    events.fanout.attach(tui)
    worker, out, _ = _ask(events)
    request = _request(hub)
    assert resolve(_decline(request['id']), transport=hub)
    worker.join(0.6)
    assert worker.is_alive()
    assert resolve({'jsonrpc': '2.0', 'id': request['id'], 'result': {'value': 'pw'}}, transport=tui)
    worker.join(5)
    assert out['value'] == 'pw'


def test_every_viewer_declining_settles_it():
    from gateway.session_server_requests import resolve
    events, hub, other = SessionEvents(), _Peer(), _Peer()
    events.fanout.attach(hub)
    events.fanout.attach(other)
    worker, out, started = _ask(events)
    request = _request(hub)
    assert resolve(_decline(request['id']), transport=hub)
    assert resolve(_decline(request['id']), transport=other)
    worker.join(5)
    assert out['value'] == '' and time.monotonic() - started < 3

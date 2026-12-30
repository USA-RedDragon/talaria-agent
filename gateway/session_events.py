"""Authority-local subscription ordering over the existing bounded transports/replay."""
import asyncio
from collections import deque
from contextlib import asynccontextmanager
from copy import deepcopy
import json
import logging
import mmap
import tempfile
import threading
import time
import uuid
import weakref

from agent.phase_cpu import phase
from tui_gateway import event_replay
from tui_gateway.transport import FanoutTransport


@asynccontextmanager
async def async_locked(lock, *, on_wait=None):
    """Wait off-loop, then take the lock where its non-awaiting critical section runs."""
    def wait_for_holder():
        with lock:
            pass

    while not lock.acquire(blocking=False):
        if on_wait is not None:
            on_wait()  # release any transient writer reservation before blocking
        await asyncio.to_thread(wait_for_holder)
    try:
        yield
    finally:
        lock.release()


class SessionEvents:
    def __init__(self):
        self.lock = threading.RLock()
        self.fanout = FanoutTransport()
        # A private lifetime key prevents two profiles (or legacy TUI owners)
        # with the same persisted ID from reading each other's replay.
        self._key = uuid.uuid4().hex
        # Nothing but this object can name the key, so its ring and counters go when it does (a
        # retired or replaced LiveSession), instead of waiting for the shared cache's FIFO cap.
        weakref.finalize(self, event_replay.release_key, self._key, blocking=False).atexit = False
        self.epoch = uuid.uuid4().hex
        self.sequence = 0
        self._public_id = None
        self.execution = {}
        # Synchronous same-thread recipients (API run projections): unlike fanout peers they
        # cannot lose a frame to a detach that races the writer thread.
        self.observers = set()
        # Set by the authority that attaches transports: retires the subscription of a
        # peer whose bounded backlog overflowed, so it cannot linger looking subscribed.
        self.on_overflow = None
        # The running execution's open tool calls and its last frame time; a hosted room's info
        # poll reports them so the room shows which tool a member is in (``progress_for``).
        self._progress = None
        # The running execution's reply text so far, in its current segment (``note_reply``); a resume
        # hands it with the snapshot so a viewer that joins mid-reply needs no replay of its deltas.
        self._reply = None
        # The running execution's frames so far (``note_turn``), deltas joined: a resume hands them so a
        # viewer that joins mid-turn shows the whole turn (its tool calls and the reply so far) however
        # far the turn ran past what the bounded replay ring holds.
        self._turn = None
        # gateway.restart_turn_handoff_per_turn: on a gateway that released the profile but still runs this
        # session's turn, every published frame is also handed to this callable (``gateway.turn_carry``), which
        # writes it for the next gateway to relay to its viewers.
        self.mirror = None
        # gateway.restart_turn_handoff_per_turn: set by the next gateway (``turn_carry._relay_one``, under ``lock``) while
        # it publishes a frame the carrier published first: ``{'replay_epoch', 'seq'}`` of the carrier's frame, which goes
        # out as the frame's ``carried_from``. A client that moved its socket from the carrier drops the frames it got
        # there already.
        self.origin = None

    TURN_BYTES = 4 << 20
    TURN_RESULT_KEEP = 4096
    TURN_HOT_BYTES = 64 << 10
    TURN_HOT_FRAMES = 256

    def note_turn(self, generation, event_type, payload):
        turn = self._turn
        if turn is None or turn['generation'] != generation:
            if turn is not None:
                self.retire_turn(turn['generation'])
            turn = self._turn = {'generation': generation, 'frames': [], 'bytes': 0, 'spill': None, 'offset': 0}
        frames = turn['frames']
        payload = deepcopy(payload) if isinstance(payload, dict) else {}
        last = frames[-1] if frames else None
        text = payload.get('text')
        if (event_type in ('message.delta', 'reasoning.delta') and last is not None and last['type'] == event_type
                and isinstance(text, str) and isinstance(last['payload'].get('text'), str)):
            last['payload'] = {**last['payload'], **payload, 'text': last['payload']['text'] + text}
            last['seq'] = self.sequence
            last['size'] += len(text)
            turn['bytes'] += len(text)
        else:
            size = len(repr(payload))
            frames.append({**self.execution, 'type': event_type, 'session_id': self._public_id, 'payload': payload,
                           'replay_epoch': self.epoch, 'seq': self.sequence, 'size': size})
            turn['bytes'] += size
        if len(frames) > 1 and (len(frames) > self.TURN_HOT_FRAMES
                                or turn['bytes'] > min(self.TURN_BYTES, self.TURN_HOT_BYTES)):
            self._spill(turn)

    @staticmethod
    def _spill(turn):
        frames = turn['frames']
        if time.monotonic() < turn.get('retry_at', 0):
            return
        try:
            if turn['spill'] is None:
                turn['spill'] = tempfile.TemporaryFile(buffering=0)
            spill = turn['spill']
            spill.seek(turn['offset'])
            batch = json.dumps(frames[:-1], ensure_ascii=False, separators=(',', ':'))
            data = (batch + '\n').encode('utf-8', 'surrogatepass')
            if spill.write(data) != len(data):
                raise OSError('short turn spill')
            turn['offset'] += len(data)
        except OSError:
            turn['retry_at'] = time.monotonic() + 30
            logging.getLogger(__name__).warning('Could not spill turn frames', exc_info=True)
            return
        turn['frames'] = [frames[-1]]
        turn['bytes'] = frames[-1]['size']

    @staticmethod
    def _turn_frames(turn):
        prefix, tail = turn
        if prefix is not None:
            with prefix:
                for line in iter(prefix.readline, b''):
                    yield from json.loads(line.decode('utf-8', 'surrogatepass'))
        yield from tail

    def freeze_turn(self, generation):
        """Pin the append-only prefix and snapshot the mutable tail under the sequence lock."""
        turn = self._turn
        if turn is None or turn['generation'] != generation:
            return None
        prefix = (mmap.mmap(turn['spill'].fileno(), turn['offset'], access=mmap.ACCESS_READ)
                  if turn['offset'] else None)
        tail = turn['frames'].copy()
        tail[-1] = tail[-1].copy()
        return prefix, tail

    def turn_for(self, generation):
        return self.project_turn(self.freeze_turn(generation))

    def project_turn(self, turn):
        if turn is None:
            return []
        frames = {}
        statuses = {}
        results = deque()
        total = 0
        for i, frame in enumerate(self._turn_frames(turn)):
            kind = frame['type']
            if kind in ('thinking.delta', 'tool.progress'):
                key = (kind, frame['payload'].get('tool_id') if kind == 'tool.progress' else None)
                if key in statuses:
                    total -= frames.pop(statuses[key])['size']
                statuses[key] = i
            frames[i] = frame
            total += frame['size']
            while total > self.TURN_BYTES and results:
                index = results.popleft()
                old = frames[index]
                payload = {k: v[:self.TURN_RESULT_KEEP] + '\n[... shortened]'
                           if isinstance(v, str) and len(v) > self.TURN_RESULT_KEEP else v
                           for k, v in old['payload'].items()}
                size = len(repr(payload))
                total += size - old['size']
                frames[index] = {**old, 'payload': payload, 'size': size}
            if kind == 'tool.complete':
                results.append(i)
        return [{k: v for k, v in f.items() if k != 'size'} for f in frames.values()]

    def note_reply(self, generation, event_type, payload):
        """Record one execution frame's effect on the reply text (the caller holds ``lock`` across the
        frame's ``publish`` and this, so the text matches the stream's sequence at every point)."""
        reply = self._reply
        if reply is None or reply['generation'] != generation:
            reply = self._reply = {'generation': generation, 'text': ''}
        text = payload.get('text') if isinstance(payload, dict) else None
        if event_type == 'message.delta' and isinstance(text, str):
            reply['text'] += text
        elif event_type in ('message.delta', 'message.interim', 'message.start', 'message.complete',
                            'tool.start', 'tool.generating'):
            # A segment boundary: the next text is a new reply box.
            reply['text'] = ''

    def reply_for(self, generation):
        """The reply text *generation* has streamed in its current segment, '' when none (caller holds ``lock``)."""
        reply = self._reply
        return reply['text'] if reply is not None and reply['generation'] == generation else ''

    def note_progress(self, generation, event_type, payload):
        """Record one execution frame (the caller holds ``lock`` and passed the generation fence)."""
        progress = self._progress
        if progress is None or progress['generation'] != generation:
            progress = self._progress = {'generation': generation, 'tools': {}}
        payload = payload if isinstance(payload, dict) else {}
        tool_id = str(payload.get('tool_id') or '')
        if event_type == 'tool.start':
            progress['tools'][tool_id] = str(payload.get('name') or '') or 'tool'
        elif event_type == 'tool.complete':
            progress['tools'].pop(tool_id, None)
        progress['at'] = time.time()

    def progress_for(self, generation):
        """``{"tool", "progress_at"}`` for *generation*'s execution: the newest open tool call
        (absent between tools) and its last frame time; ``{}`` before its first frame."""
        with self.lock:
            progress = self._progress
            if progress is None or progress['generation'] != generation:
                return {}
            tools = list(progress['tools'].values())
            return {'progress_at': progress['at'], **({'tool': tools[-1]} if tools else {})}

    def retire_turn(self, generation):
        if self._turn is not None and self._turn['generation'] == generation:
            if self._turn['spill'] is not None:
                self._turn['spill'].close()
            self._turn = None
        if self._reply is not None and self._reply['generation'] == generation:
            self._reply = None
        if self._progress is not None and self._progress['generation'] == generation:
            self._progress = None

    def release(self):
        """The session ended with no viewer left (it may stay resumable): free its replay frames
        now. A later publish or attach finds them gone and starts a new epoch, as after eviction."""
        with self.lock:
            event_replay.release_key(self._key)

    def watermark(self):
        with self.lock:
            if self.sequence and not event_replay.latest_seq(self._key):
                # The shared bounded cache evicted this session. Never reuse a
                # sequence in the old epoch, even if publication resumes later.
                self.epoch = uuid.uuid4().hex
                self.sequence = 0
            return self.epoch, self.sequence

    def publish(self, session_id, payload, *, event_type="message.complete", execution=None):
        if event_type in {"message.start", "message.complete", "tool.start", "tool.complete"}:
            with phase("turn.post.hub_publish"):
                return self._publish(session_id, payload, event_type, execution)
        with phase("gateway.events.fanout"):
            return self._publish(session_id, payload, event_type, execution)

    def _publish(self, session_id, payload, event_type, execution):
        # ``execution`` stamps this frame alone; the shared stamp is read without the lock elsewhere.
        with self.lock:
            self.watermark()
            frame = {'jsonrpc': '2.0', 'method': 'event', 'params': {
                **(self.execution if execution is None else execution), 'type': event_type, 'session_id': self._key,
                'payload': deepcopy(payload), 'replay_epoch': self.epoch}}
            if self.origin is not None:
                frame['params']['carried_from'] = dict(self.origin)
            event_replay._stamp_event(frame)
            if frame['params']['seq'] <= self.sequence:
                # Another publisher may evict us after watermark's lookup.
                self.epoch = uuid.uuid4().hex
                frame['params']['replay_epoch'] = self.epoch
            # The ring froze the frame under its private lookup key; live recipients see the
            # canonical ID here and ``since`` restores it on the thawed replay copies.
            frame['params']['session_id'] = session_id
            self._public_id = session_id
            self.sequence = frame['params']['seq']

            def overflow(transport):
                # The peer's socket is healthy; only its event subscription ended. Same
                # shape as the client's own synthetic gap so one consumer handles both.
                if self.on_overflow is not None:
                    self.on_overflow(transport)
                return {'jsonrpc': '2.0', 'method': 'event', 'params': {
                    'type': 'session.replay_gap', 'session_id': session_id,
                    'payload': {'replay_epoch': self.epoch, 'latest_seq': self.sequence}}}
            delivered = self.fanout.write(frame, overflow=overflow)
            if self.mirror is not None:
                try:
                    self.mirror(frame['params'])
                except Exception:
                    logging.getLogger(__name__).warning('Session event mirror failed for %s', session_id, exc_info=True)
            for observer in tuple(self.observers):
                try:
                    observer(frame)
                    delivered = True
                except Exception:
                    # A request-owned projection cannot undo committed publication or starve peers.
                    logging.getLogger(__name__).warning('Session event observer failed for %s', session_id,
                                                        exc_info=True)
            # True when a live viewer or observer took the frame; the replay ring alone is not
            # delivery (a detached finite viewer reads nothing until it reattaches).
            return delivered

    def catch_up(self, transport, epoch, sequence):
        """Caller holds ``lock``, before *transport* joins ``fanout``: write it the frames after the
        cursor its connection's replay answered. A reconnect asks ``session.events.since`` and then
        ``session.resume``; whatever the session published in between went to no live peer of this
        socket, and the replay was already over, so a reply's tail and ``message.complete`` were lost
        and the view stayed on its first chunk. Under the lock nothing can publish ahead of them."""
        replay = self.since(epoch, sequence)
        if replay['snapshot_required']:
            return
        for frame in replay['events']:
            transport.write({'jsonrpc': '2.0', 'method': 'event', 'params': frame})

    def since(self, epoch, sequence):
        with self.lock:
            current_epoch, latest = self.watermark()
            frames = event_replay.events_since(self._key, sequence)
            missing = (epoch != current_epoch or sequence > latest
                       or event_replay.is_truncated(self._key, sequence)
                       or event_replay.latest_seq(self._key) != latest)
            events = [] if missing else [
                {**frame, 'session_id': self._public_id} if frame.get('session_id') == self._key else frame
                for frame in frames]
            return {'events': events, 'latest_seq': latest, 'last_sequence': latest,
                    'epoch': current_epoch, 'replay_epoch': current_epoch,
                    'truncated': missing, 'snapshot_required': missing, 'count': len(events)}

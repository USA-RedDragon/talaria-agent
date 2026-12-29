"""``session.transcript`` with ``subagent_id``: a delegated child's stored transcript, for a viewer of its
parent session (ported from #140477's ``subagent.transcript``, now one read with the stored pager).

A child is a session of its own in the owning profile's store, written message by message while it runs,
but ``session.resume`` refuses it and ``subagent.list`` rows are live-registry projections. This read joins
the two under the parent's authority: a running child is the one the parent's roster names (the
``subagent.list`` rule, nested children included); a finished one is found by the ``subagent_id`` stamped
on its row (``tools/delegate_tool_sessions.py``), and only when its ancestry reaches this conversation
through delegate-child or compression-continuation hops. Anything else is ``available: false``.
"""
import asyncio
import threading
from collections import OrderedDict

from persistence.core.errors import AuthorityRefusal
from persistence.core.identity import SessionId

from gateway.rpc_latency import note_page_hit
from gateway.session_busy_controls import authorize
from gateway.session_persistence import authority_persistence


def unavailable(session_id, subagent_id, running):
    return {'session_id': session_id, 'rows': [], 'next_cursor': None, 'reset': True,
            'subagent_id': subagent_id, 'available': False, 'running': running, 'child_session_id': None}


async def subagent_transcript(connection, ref, params, binding, held, limit, inline_images, *, tool_details=0):
    authority = connection.authority
    # Cold adoption belongs to session.resume, never a child poll.
    if ref.session_id not in authority.sessions:
        raise AuthorityRefusal('not_found')
    from gateway.session_stored_reads import measured_result, transcript_scope

    authorize(connection, ref, params, 'session:read')
    live = authority.sessions[ref.session_id]
    scope = transcript_scope(connection)
    result = await asyncio.to_thread(measured_result, _read, authority, live, ref, binding, held, limit, inline_images,
                                     tool_details, params.get('cursor'), scope, params.get('seek'))
    if authority.sessions.get(ref.session_id) is not live:
        raise AuthorityRefusal('not_found')
    authorize(connection, ref, params, 'session:read')
    return result


class _Recording:
    def __init__(self, store):
        self.sessions, self.read = self, set()
        self._store = store

    def get(self, session_id, compact=False):
        self.read.add(session_id)
        return self._store.sessions.get(session_id, compact=compact)

    def subagent_session_ids(self, subagent_id, marker_key):
        found = self._store.sessions.subagent_session_ids(subagent_id, marker_key)
        self.read.update(found)
        return found


class _Panes:
    ENTRIES = 1024

    def __init__(self):
        self.lock = threading.Lock()
        self.entries = OrderedDict()

    def get(self, key):
        with self.lock:
            entry = self.entries.get(key)
            if entry is not None:
                self.entries.move_to_end(key)
            return entry

    def put(self, key, entry):
        with self.lock:
            self.entries[key] = entry
            self.entries.move_to_end(key)
            while len(self.entries) > self.ENTRIES:
                self.entries.popitem(last=False)


def _panes_for(authority):
    return getattr(authority, '_subagent_panes', None) or authority.__dict__.setdefault('_subagent_panes', _Panes())


def _record(authority, live, ref, target, lineage, subagent_id):
    from gateway.session_ancillary import _require_current_route, locked_projection, subagent_record

    def resolve():
        _require_current_route(authority, ref, target)
        return subagent_record(authority, ref, target, lineage, subagent_id)

    return locked_projection(authority, live, ref, resolve)


def _resolve(authority, live, ref, subagent_id, store):
    """The pane's stored resolution and the ids it read: ``{target, lineage, stored, ...}``."""
    from gateway.session_ancillary import _compression_lineage, physical_target
    from tools.delegate_tool_sessions import stored_child_brief, stored_child_session

    target = physical_target(authority, ref)
    lineage = frozenset(_compression_lineage(store, target))
    recording = _Recording(store)
    stored = stored_child_session(recording, subagent_id, lineage)
    pane = {'target': target, 'lineage': lineage, 'stored': stored, 'children': {}}
    read = set(lineage) | recording.read | {target}
    if stored is not None:
        pane['children'][stored] = _child_reads(store, stored, stored_child_brief)
        read |= set(pane['children'][stored][0])
    pane['read'] = read
    return pane


def _child_reads(store, child, stored_child_brief):
    return tuple(str(sid) for sid in store.lineage.delegated_child_lineage_ids(child)), stored_child_brief(store, child)


def _pane(authority, live, ref, subagent_id, scope, generation):
    """``(child session id or None, running, live record or None, child lineage, stored brief)``. The stored half is
    kept per pane under ``lineage.subagent_pane_token`` of every row it read; the live roster is read each poll, in
    a worker thread under the session's event lock like ``subagent.list``."""
    from persistence.core.identity import SessionId
    from tools.delegate_tool_sessions import stored_child_brief

    store = authority_persistence(authority)
    panes = _panes_for(authority)
    key = (scope, ref.session_id, subagent_id, live.route, live.source and live.source.platform)
    pane = panes.get(key)

    def token_of(read):
        return store.lineage.subagent_pane_token(SessionId(ref.session_id), [SessionId(s) for s in read])

    if pane is not None and pane['generation'] != generation:
        if token_of(pane['read']) == pane['token']:
            pane = {**pane, 'generation': generation}
        else:
            pane = None
    keep = True
    if pane is None:
        pane = _resolve(authority, live, ref, subagent_id, store)
        pane['token'] = token_of(pane['read'])
        pane['generation'] = generation
        keep = store.sessions.read_generation() == generation
    record = _record(authority, live, ref, pane['target'], pane['lineage'], subagent_id)
    child = getattr(record.get('agent'), 'session_id', None) if record else None
    running = isinstance(child, str) and bool(child)
    if not running:
        child = pane['stored']
    if child is not None and child not in pane['children']:
        reads = _child_reads(store, child, stored_child_brief)
        pane = {**pane, 'children': {**pane['children'], child: reads}, 'read': pane['read'] | set(reads[0])}
        pane['token'] = token_of(pane['read'])
        pane['generation'] = generation
        keep = keep and store.sessions.read_generation() == generation
    if keep:
        panes.put(key, pane)
    if child is None:
        return None, record is not None, record, (), (None, None)
    lineage, brief = pane['children'][child]
    return child, running or record is not None, record, lineage, brief


def _brief(stored, record):
    """``(goal, context)`` the child was given, whole: from its live record, else from its stored session."""
    goal, context = (record or {}).get('goal'), (record or {}).get('context')
    stored_goal, stored_context = stored
    goal = goal if isinstance(goal, str) and goal else stored_goal
    context = context if isinstance(context, str) and context else stored_context
    return goal, context


def _pane_view(pane):
    child, running, record, lineage, stored = pane
    return child, running, lineage, _brief(stored, record)


def _read(authority, live, ref, binding, held, limit, inline_images, tool_details, cursor, scope, seek=None):
    store = authority_persistence(authority)
    subagent_id = binding[1]
    generation = store.sessions.read_generation()
    pane = _pane_view(_pane(authority, live, ref, subagent_id, scope, generation))
    for _ in range(3):
        note_page_hit(False, 'route')
        result = _read_child_page(authority, store, generation, ref, binding, held, limit,
                                  inline_images, tool_details, cursor, scope, pane, seek)
        observed = store.sessions.read_generation()
        if observed == generation:
            return result
        current = _pane_view(_pane(authority, live, ref, subagent_id, scope, observed))
        if current == pane:
            return result
        generation, pane = observed, current
    raise AuthorityRefusal('storage_unavailable', detail='the child transcript lineage kept changing')


def _read_child_page(authority, store, generation, ref, binding, held, limit, inline_images, tool_details, cursor,
                     scope, pane, seek=None):
    from gateway.session_poll_cache import transcript_cache_for
    from gateway.session_stored_reads import page_policy, read_transcript

    child, running, lineage, (goal, context) = pane
    subagent_id = binding[1]
    if child is None:
        result = unavailable(ref.session_id, subagent_id, running)
        if seek is not None:
            result.update(revision='unavailable', matched=-1, next=None, has_before=False, has_after=False)
        return result
    lineage = tuple(SessionId(sid) for sid in lineage)
    if seek is not None:
        from gateway.session_transcript_seek import read_seek
        return {'session_id': ref.session_id, 'subagent_id': subagent_id, 'available': True,
                **read_seek(store, child, authority.profile_id, seek, lineage)}
    cache = transcript_cache_for(authority)
    policy = page_policy((ref.session_id, lineage, running, goal, context))
    cache_id = (child, scope)
    key = ('subagent', binding, cursor, limit, inline_images, tool_details)
    sampled = []

    def token_of(kept):
        sampled.append((tuple(kept), store.messages.transcript_token(kept)))
        return sampled[-1][1]

    if (cached := cache.get(cache_id, key, policy, generation, token_of)) is not None:
        note_page_hit(True)
        return cached
    token = next((found for kept, found in sampled if kept == lineage), None) or token_of(lineage)
    tail = {}
    page = read_transcript(store, child, lineage, binding, held, limit,
                           profile_home=authority.profile_id, inline_images=inline_images,
                           tool_details=tool_details, tail=tail, lineage_cache=(cache, cache_id, policy))
    brief = {'subagent_id': subagent_id, 'available': True, 'running': running, 'child_session_id': child,
             'goal': goal, 'context': context}
    result = {'session_id': ref.session_id, **page, **brief}
    if token is not None and tail.get('proven', True):
        result = cache.put(cache_id, key, policy, generation, lineage, token, result, tail=tail)
        if (end := tail.get('cursor')) and end != cursor:
            cache.put(cache_id, key[:2] + (end,) + key[3:], policy, generation, lineage, token,
                      {'session_id': ref.session_id, 'rows': [], 'next_cursor': end, 'reset': False, **brief})
    else:
        note_page_hit(False, 'untracked' if token is None else 'unstable')
    return result

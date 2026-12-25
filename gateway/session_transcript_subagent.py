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

from persistence.core.errors import AuthorityRefusal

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
    authorize(connection, ref, params, 'session:read')
    return await asyncio.to_thread(_read, authority, authority.sessions[ref.session_id], ref, binding, held,
                                   limit, inline_images, tool_details, params.get('cursor'))


def _child(authority, live, ref, subagent_id):
    """``(child session id or None, running, live record or None)``. In a worker thread, like ``subagent.list``: the
    roster is read under the session's event lock, which every streamed token takes too."""
    from gateway.session_ancillary import (
        _compression_lineage, _owner_objects, _require_current_route, locked_projection, physical_target)
    from tools.delegate_tool_sessions import stored_child_session

    def roster():
        _require_current_route(authority, ref)
        return _owner_objects(authority, ref, include_fallback_evicted=True)[1], physical_target(authority, ref)

    records, target = locked_projection(authority, live, ref, roster)
    record = next((r for r in records if r.get('subagent_id') == subagent_id), None)
    child = getattr(record.get('agent'), 'session_id', None) if record else None
    if isinstance(child, str) and child:
        return child, True, record
    store = authority_persistence(authority)
    return (stored_child_session(store, subagent_id, _compression_lineage(store, target)),
            record is not None, record)


def _brief(store, child, record):
    """``(goal, context)`` the child was given, whole: from its live record, else from its stored session."""
    from tools.delegate_tool_sessions import stored_child_brief

    goal, context = (record or {}).get('goal'), (record or {}).get('context')
    if not (isinstance(goal, str) and goal) or not (isinstance(context, str) and context):
        stored_goal, stored_context = stored_child_brief(store, child)
        goal = goal if isinstance(goal, str) and goal else stored_goal
        context = context if isinstance(context, str) and context else stored_context
    return goal, context


def _read(authority, live, ref, binding, held, limit, inline_images, tool_details=0, cursor=None):
    from gateway.session_authorities import owner_scope
    from gateway.session_poll_cache import transcript_cache_for
    from gateway.session_stored_reads import page_policy, read_transcript

    subagent_id = binding[1]
    with owner_scope(authority):  # every store read goes through the owning authority's own store
        child, running, record = _child(authority, live, ref, subagent_id)
        if child is None:
            return unavailable(ref.session_id, subagent_id, running)
        store = authority_persistence(authority)
        cache = transcript_cache_for(authority)
        policy = page_policy((ref.session_id, running, (record or {}).get('goal'), (record or {}).get('context')))
        key = ('subagent', binding, cursor, limit, inline_images, tool_details)
        generation = store.sessions.read_generation()
        if (cached := cache.get(child, key, policy, generation, store.messages.transcript_token)) is not None:
            return cached
        lineage = store.lineage.delegated_child_lineage_ids(child)
        token = store.messages.transcript_token(lineage)
        tail = {}
        page = read_transcript(store, child, lineage, binding, held, limit,
                               profile_home=authority.profile_id, inline_images=inline_images,
                               tool_details=tool_details, tail=tail)
        goal, context = _brief(store, child, record)
        brief = {'subagent_id': subagent_id, 'available': True, 'running': running, 'child_session_id': child,
                 'goal': goal, 'context': context}
        result = {'session_id': ref.session_id, **page, **brief}
        if (token is not None and (not page['reset'] or held is None)
                and store.lineage.delegated_child_lineage_ids(child) == lineage):
            cache.put(child, key, policy, generation, lineage, token, result)
            if (end := tail.get('cursor')) and end != cursor:
                cache.put(child, key[:2] + (end,) + key[3:], policy, generation, lineage, token,
                          {'session_id': ref.session_id, 'rows': [], 'next_cursor': end, 'reset': False, **brief})
    return result

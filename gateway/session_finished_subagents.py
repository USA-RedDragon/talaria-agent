"""The finished subagents of one chat, read from stored data for ``subagent.list``.

The live roster forgets a child when it ends and dies with a reload, so a viewer that reopened a chat saw
only the running ones. A delegated child is a stored session of its own (``source='subagent'``, stamped with
``_subagent_id`` and the goal it was given, ``tools/delegate_tool_sessions.py``); the durable subagent record
(``resumable_subagents``) adds how it ended. Only children that descend from this conversation through
delegate and compression hops are named: the walk starts at the conversation, so another chat's children,
whatever their markers say, are never reached.
"""
from tools.delegate_tool_sessions import BRIEF_GOAL_KEY, SUBAGENT_ID_KEY

_STOPPED_REASONS = frozenset({'interrupted', 'stopped', 'cancelled'})


def _outcome(row, record):
    """``(status, stop_cause, failure_reason)`` of an ended child: the durable record's word first, else what its
    stored session says (a session ended by close completed; one never ended was cut off)."""
    document = getattr(record, 'document', None) or {}
    status = document.get('outcome')
    if not isinstance(status, str) or not status or status == 'running':
        if row.ended_at is None:
            status = 'unknown'
        else:
            status = 'interrupted' if row.end_reason in _STOPPED_REASONS else 'completed'
    cause = getattr(record, 'stop_cause', None)
    reason = document.get('failure_reason')
    return status, cause if isinstance(cause, str) and cause else None, reason if isinstance(reason, str) and reason else None


def _ledger_record(store, subagent_id):
    try:
        return store.coordination.get_subagent(subagent_id=subagent_id)
    except Exception:
        return None


def finished_subagents(store, conversation_ids, live_ids):
    """Rows of the children of *conversation_ids* (the chat's stored segments) that no longer run, newest first.
    *live_ids* are the subagents the live roster already names."""
    owned = {}
    for conversation in conversation_ids:
        for child in store.lineage.delegate_descendant_ids(conversation):
            owned[child] = None
    segments = {}
    for session_id in owned:
        row = store.sessions.get(session_id)
        if row is None or row.source != 'subagent':
            continue
        subagent_id = row.model_config.get(SUBAGENT_ID_KEY)
        if isinstance(subagent_id, str) and subagent_id and subagent_id not in live_ids:
            segments.setdefault(subagent_id, []).append(row)
    out = []
    for subagent_id, rows in segments.items():
        rows.sort(key=lambda r: (r.started_at, str(r.session_id)))
        first, tip = rows[0], rows[-1]
        status, cause, reason = _outcome(tip, _ledger_record(store, subagent_id))
        goal = first.model_config.get(BRIEF_GOAL_KEY)
        parent = store.sessions.get(first.parent_session_id) if first.parent_session_id else None
        parent_id = parent.model_config.get(SUBAGENT_ID_KEY) if parent is not None and parent.source == 'subagent' else None
        out.append({
            'subagent_id': subagent_id, 'parent_id': parent_id if isinstance(parent_id, str) and parent_id else None,
            'goal': goal if isinstance(goal, str) else '', 'model': tip.model, 'started_at': first.started_at,
            'ended_at': tip.ended_at, 'status': status, 'stop_cause': cause, 'failure_reason': reason,
            'tool_count': sum(int(r.tool_call_count or 0) for r in rows), 'child_session_id': str(tip.session_id)})
    out.sort(key=lambda r: (r['started_at'] or 0.0, r['subagent_id']), reverse=True)
    return out

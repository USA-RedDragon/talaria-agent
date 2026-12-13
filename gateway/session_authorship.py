"""Who wrote an admitted input (agent/authorship.py), read from the admission itself.

A viewer's own submit, a messaging platform's human message, an API or classic CLI turn are the user's.
Every producer admission (``local_automation_v1``, a native envelope's ``automation`` block, a Kanban card,
a hosted-room task) is Hermes'; its kind comes from its producer identity. A client may mark its own
submit as not typed by the person (``prompt.submit`` ``injected_kind``: the hub's delivery of another
agent's message), committed with the admission as ``display_v1.injected``; it can never mark a producer's
input as typed.
"""

from __future__ import annotations

import json
from typing import Any, Mapping, Optional

from agent import authorship as A

_PRODUCER_KINDS = {
    'async_delegation': A.SUBAGENT_RESULT,
    'completion': A.PROCESS_NOTICE,
    'watch_match': A.PROCESS_NOTICE,
    'watch_disabled': A.PROCESS_NOTICE,
    'watch_stalled': A.PROCESS_NOTICE,
    'heartbeat': A.PROCESS_NOTICE,
    'cron': A.CRON,
    'plugin': A.PLUGIN,
    'kanban-wake': A.KANBAN,
    'goal-continuation': A.GOAL,
    'loop-tick': A.GOAL,
    'restart-continuation': A.AUTO_CONTINUE,
}


def _producer(identity: Any) -> Optional[str]:
    try:
        value = json.loads(identity)[0]
    except (ValueError, TypeError, IndexError, KeyError):
        return None
    return value if isinstance(value, str) else None


def automation_kind(descriptor: Mapping[str, Any]) -> str:
    """The injected kind of a producer admission's descriptor."""
    if descriptor.get('heartbeat'):
        return A.HEARTBEAT
    identities = list(descriptor.get('identities') or ()) or [descriptor.get('identity')]
    producers = {_producer(identity) for identity in identities}
    if len(identities) > 1 and producers == {'completion'}:
        return A.BATCH_HEADER
    if len(producers) == 1:
        kind = _PRODUCER_KINDS.get(next(iter(producers)) or '')
        if kind:
            return kind
    if descriptor.get('display_kind'):
        return A.kind_for_display_kind(descriptor['display_kind']) or A.NOTE
    return A.NOTE


def admission_authorship(row: Mapping[str, Any]) -> dict[str, Any]:
    """Who wrote the input of an admission row (its ``payload`` and ``request_id``)."""
    payload = row.get('payload') or {}
    descriptor = payload.get('local_automation_v1') or (payload.get('native_text_v1') or {}).get('automation')
    if isinstance(descriptor, Mapping):
        author = descriptor.get('turn_author')
        if isinstance(author, Mapping) and author.get('is_bot'):
            return A.injected(A.AGENT_MESSAGE)
        return A.injected(automation_kind(descriptor))
    if 'kanban_card_v1' in payload:
        return A.injected(A.KANBAN)
    if str(row.get('request_id') or '').startswith(('hosted:', 'kanban:')):
        return A.injected(A.AGENT_MESSAGE)
    display = payload.get('display_v1') or {}
    if display.get('injected'):
        return A.injected(display['injected'])
    if display.get('kind') == A.HIDDEN:
        return A.injected(A.HIDDEN)
    text = payload.get('text')
    if text is None:
        text = (payload.get('native_text_v1') or {}).get('event', {}).get('text')
    media = payload.get('attachments_v1') or (payload.get('native_text_v1') or {}).get('event', {}).get('media_urls')
    return A.typed(text if isinstance(text, str) and text and not media else None)


def admission_start(row: Mapping[str, Any]) -> dict[str, Any]:
    """The ``message.start`` frame of a claimed admission: its async-result card (``admission_display``),
    who wrote it, and, for Hermes' own input (a goal continuation, a /loop tick), the text it took in. A
    viewer that did not see the row stored draws that input's card from the start; without the text it
    drew an empty card next to the stored row's."""
    from gateway.session_automation import admission_display
    authorship = admission_authorship(row)
    start = {**admission_display(row.get('payload') or {}), 'authorship': authorship}
    if authorship.get('by') == 'hermes' and not start.get('text'):
        text = (row.get('payload') or {}).get('text')
        if isinstance(text, str) and text.strip():
            start['text'] = text
    return start


def followup_authorship(event: Any, text: Any, result: Any) -> dict[str, Any]:
    """Who wrote a queued follow-up turn: its event's author, else (a leftover steer or an interrupt's
    text) the authorship the finished turn reported for its leftover steer, else the user's."""
    if event is not None:
        return event_authorship(event)
    if isinstance(result, Mapping) and isinstance(text, str) and text.strip() == str(result.get('pending_steer') or '').strip():
        found = A.normalize(result.get('pending_steer_authorship'))
        if found is not None:
            return found
        return A.injected(A.UNATTRIBUTED)
    return A.typed(text if isinstance(text, str) and text else None)


def event_authorship(event: Any) -> dict[str, Any]:
    """Who wrote a gateway event's text: the admission it executes when it carries one
    (``_authorship``), else Hermes for an internal or scheduled event and the user for any other."""
    if getattr(event, '_event_digest', None):  # a busy turn's digest of background events
        return A.injected(A.BATCH_HEADER)
    bound = getattr(event, '_authorship', None)
    if bound is not None:
        return dict(bound)
    from gateway.response_filters import display_kind_for_event
    if getattr(event, '_heartbeat_session_id', None):
        return A.injected(A.HEARTBEAT)
    metadata = getattr(event, 'metadata', None) or {}
    if getattr(event, 'internal', False):
        if metadata.get('cron_wake') or metadata.get('notification_origin') == 'cron':
            return A.injected(A.CRON)
        identities = metadata.get('automation_identities') or ()
        if len(identities) > 1 and {_producer(i) for i in identities} == {'completion'}:
            return A.injected(A.BATCH_HEADER)
        return A.injected(A.kind_for_display_kind(display_kind_for_event(event)) or A.NOTE)
    kind = A.kind_for_display_kind(display_kind_for_event(event))
    if kind:
        return A.injected(kind)
    text = getattr(event, 'text', None)
    plain = isinstance(text, str) and text and not getattr(event, 'media_urls', None)
    return A.typed(text if plain else None)

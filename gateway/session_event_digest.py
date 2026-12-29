"""Background events that pile up while a chat is busy run as ONE digest turn (``sessions.busy_event_digest``).

Process completions and watch hits, liveness ticks, background subagent results, Bot Chat and hub
agent messages and /goal continuations are each admitted to the session's FIFO as they arrive. When the
drain claims such an event, the events queued directly behind it (up to the first input that is not
one, so a person's message never moves) are handed to that claim through the queued-steer transfer
(``steer_session_input``) and their texts ride its turn: one turn, one user row, each event under a
compact ``source · id`` line followed by its full text. A transfer settles with the claim (``steered``
once it completes), and a lost claim never replays it, like any steer. A drain that starts from idle on
such an event first waits ``sessions.busy_event_digest_debounce_s`` for the rest of a burst; a
queued person's message ends that wait at once. The digest row carries ``authorship`` ``{"by":
"hermes", "kind": "batch_header"}`` in its display metadata.
"""
import asyncio
import json
import logging
import time
from copy import deepcopy
from functools import partial
from pathlib import Path

from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)

AUTHORSHIP = {'by': 'hermes', 'kind': 'batch_header'}
_DEBOUNCE_STEP_S = 0.2
_HEADER = ('[{count} background events arrived while this chat was busy. Hermes batched them into this one '
           'turn, in arrival order: read them all and respond once.]')


def settings(authority):
    """Blocking: ``(enabled, debounce seconds)`` of the profile that owns *authority*'s store."""
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    from hermes_cli.config_effective import load_user_config_effective
    from gateway.session_local import profile_env_scope
    defaults = DEFAULT_CONFIG['sessions']
    from gateway.session_persistence import authority_persistence
    home = Path(authority_persistence(authority).scope.profile_dir).resolve()
    with profile_env_scope(home):
        sessions = load_user_config_effective(home / 'config.yaml').get('sessions')
    sessions = sessions if isinstance(sessions, dict) else {}
    enabled = sessions.get('busy_event_digest', defaults['busy_event_digest'])
    debounce = sessions.get('busy_event_digest_debounce_s', defaults['busy_event_digest_debounce_s'])
    if not isinstance(enabled, bool):
        enabled = defaults['busy_event_digest']
    if isinstance(debounce, bool) or not isinstance(debounce, (int, float)) or debounce < 0:
        debounce = defaults['busy_event_digest_debounce_s']
    return enabled, min(float(debounce), 30.0)


def _descriptor(payload):
    return payload.get('local_automation_v1') or (payload.get('native_text_v1') or {}).get('automation')


def _injected(payload):
    display = payload.get('display_v1')
    return display.get('injected') if isinstance(display, dict) else None


def digestible(row):
    """A queued background event: a producer's text-only automation input (not a cron or /heartbeat
    wake, which keep their own turn semantics), or a hub-injected agent message."""
    payload = row.get('payload') or {}
    if row.get('intent', 'queue') != 'queue' or not isinstance(payload.get('text'), str):
        return False
    if payload.get('media') or (payload.get('native_text_v1') or {}).get('media'):
        return False
    descriptor = _descriptor(payload)
    if isinstance(descriptor, dict):
        return (str(row.get('principal_id', '')).startswith('automation:')
                and not descriptor.get('heartbeat') and descriptor.get('wake') is not True)
    from agent.authorship import ALERT_QUEUE
    injected = _injected(payload)
    return bool(injected) and injected != ALERT_QUEUE


def _category(row):
    descriptor = _descriptor(row['payload']) or {}
    return descriptor.get('notification_category', 'result')


def _joins(head, row):
    return digestible(row) and _category(row) == _category(head)


def _noted(live, row):
    """A local event that may be written as a note instead of a turn (``note_if_unviewed``): not batched."""
    from gateway.session_completion_notes import _ALWAYS_NOTED, _producer, noted_completion
    if not noted_completion(row):
        return False
    return not live.subscribers or _producer(row['payload']['local_automation_v1']['identity']) in _ALWAYS_NOTED


def event_label(row):
    """``(source, id)`` of one event, from its producer identity."""
    request_id = str(row.get('request_id') or '')
    if request_id.startswith('bot:'):
        return 'agent_message', request_id[4:]
    injected = _injected(row.get('payload') or {})
    if injected:
        return str(injected), request_id
    try:
        identity = json.loads(request_id)
    except (TypeError, ValueError):
        identity = None
    if isinstance(identity, list) and identity:
        return str(identity[0]), (str(identity[1]) if len(identity) > 1 else '')
    return 'event', request_id or str(row.get('admission_id') or '')


def digest_text(rows):
    from gateway.run_notifications import INTERNAL_NOTIFICATION_FOOTER
    footer = False
    parts = [_HEADER.format(count=len(rows))]
    for index, row in enumerate(rows, 1):
        text = row['payload']['text'].rstrip()
        if text.endswith(INTERNAL_NOTIFICATION_FOOTER):
            footer = True
            text = text.removesuffix(INTERNAL_NOTIFICATION_FOOTER).rstrip()
        source, ident = event_label(row)
        parts.append(f'── {index}/{len(rows)} · {source}' + (f' · {ident}' if ident else '') + f' ──\n{text}')
    if footer:
        parts.append(INTERNAL_NOTIFICATION_FOOTER)
    return '\n\n'.join(parts)


def _digest_row(head, rows):
    row = dict(head)
    payload = deepcopy(head['payload'])
    payload['text'] = digest_text(rows)
    descriptor = _descriptor(payload)
    if isinstance(descriptor, dict):
        # One event's card or author would mislabel the batch.
        descriptor.pop('display_kind', None)
        descriptor.pop('display_text', None)
        authors = [(_descriptor(r['payload']) or {}).get('turn_author') for r in rows]
        if any(author != authors[0] for author in authors):
            descriptor.pop('turn_author', None)
    row['payload'] = payload
    row['event_digest'] = [{'admission_id': r['admission_id'], 'source': event_label(r)[0],
                            'id': event_label(r)[1]} for r in rows]
    return row


def _pending(authority, session_id):
    """The session's pending admission rows in FIFO order, as row dicts."""
    from gateway.session_authority import admission_row
    from gateway.session_persistence import authority_persistence
    return [admission_row(r) for r in authority_persistence(authority).admissions.list(session_id=session_id)]


def _digest_candidates(authority, session_id, *, debounce=False):
    enabled, window = settings(authority)
    if not enabled or (debounce and window <= 0):
        return 0., ()
    deadline = time.monotonic() + window if debounce else 0.
    return deadline, _pending(authority, session_id)


async def await_burst(authority, ref, live):
    """Before a drain's first claim: an idle chat whose FIFO head is a background event waits up to the
    debounce window so the rest of a burst joins its digest. Returns at once for anything else."""
    try:
        deadline, rows = await asyncio.to_thread(_digest_candidates, authority, ref.session_id, debounce=True)
        while True:
            if not rows or rows[0]['status'] != 'queued' or not digestible(rows[0]) or _noted(live, rows[0]):
                return
            if any(row['status'] == 'queued' and not _joins(rows[0], row) for row in rows[1:]):
                return
            remaining = deadline - time.monotonic()
            if (remaining <= 0 or authority.runner._draining or authority.retiring
                    or authority.sessions.get(ref.session_id) is not live):
                return
            await asyncio.sleep(min(_DEBOUNCE_STEP_S, remaining))
            rows = await asyncio.to_thread(_pending, authority, ref.session_id)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.warning('Event digest debounce failed for %s; claiming now', ref.session_id, exc_info=True)


async def absorb_followers(authority, ref, live, row):
    """The claimed *row*, or a copy that carries the background events queued directly behind it as one
    digest. Each one taken is a committed transfer bound to the claim; on any failure the rows not yet
    taken stay queued in their FIFO place."""
    if row.get('resume') is not None or not digestible(row) or _noted(live, row):
        return row
    try:
        _, pending = await asyncio.to_thread(_digest_candidates, authority, ref.session_id)
    except Exception:
        logger.warning('Event digest read failed for %s', ref.session_id, exc_info=True)
        return row
    followers = []
    for other in pending:
        if other['status'] != 'queued' or other['seq'] <= row['seq']:
            continue
        if not _joins(row, other):
            break
        followers.append(other)
    if not followers:
        return row
    from gateway.session_persistence import authority_persistence
    from gateway.session_queued_controls import _register, _unregister
    from gateway.session_runtime_workers import tracked_write
    generation, session_id, taken = row['generation'], ref.session_id, []
    for other in followers:
        admission_id = other['admission_id']
        with live.event_stream.lock:
            _register(authority, session_id, generation, admission_id)
        try:
            _, fresh = await tracked_write(authority, partial(
                authority_persistence(authority).admissions.steer, epoch=authority.epoch,
                admission_id=admission_id, generation=generation))
        except AuthorityRefusal:
            with live.event_stream.lock:
                _unregister(authority, session_id, generation, admission_id)
            break
        except Exception:
            # It may have committed: the claim's settlement decides it, as for any transfer.
            logger.warning('Event digest transfer of %s failed', admission_id, exc_info=True)
            break
        if not fresh:
            break
        with live.event_stream.lock:
            entry = authority.steer_transfers.get(session_id)
            if entry is not None and entry[0] == generation:
                entry[1][admission_id] = True
        taken.append(other)
    if not taken:
        return row
    await authority.publish_pending(ref)
    return _digest_row(row, [row, *taken])

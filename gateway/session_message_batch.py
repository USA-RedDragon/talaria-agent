"""A person's messages that piled up in the FIFO run as ONE turn when it starts.

When the drain claims a plain queued message, the plain messages queued directly behind it from the same
author (up to the first input that is not one: a slash command, an automation or native input, a hidden
row, so nothing else ever moves) are handed to that claim in one write (``admissions.steer_batch``),
up to ``BATCH_MAX`` rows in all. Their texts join the head's, in FIFO order, into the turn's user
message, each keeping its attachments. A taken row is a committed transfer bound to the claim: it settles
with it (``steered`` once it completes), and a lost claim never replays it, like any steer. Only an
interactive surface's FIFO batches (``session_queued_controls._interactive``): its observers settle a
``steered`` row, where a producer that reads a saved result per admission would be stranded.
"""
import asyncio
import logging
from copy import deepcopy
from functools import partial

from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)

BATCH_MAX = 50
_PLAIN = frozenset({'text', 'surface_v1', 'display_v1', 'local_operator_v1', 'attachments_v1'})


def plain_message(row):
    """A person's ordinary queued message: text and its presentation, optionally attachments; never a
    slash command, a hidden row or an automation input."""
    payload = row.get('payload') or {}
    text = payload.get('text')
    if row.get('intent', 'queue') != 'queue' or set(payload) - _PLAIN or not isinstance(text, str):
        return False
    if (str(row.get('principal_id', '')).startswith('automation:')
            or str(row.get('request_id', '')).startswith(('hosted:', 'bot:'))):
        return False
    display = payload.get('display_v1') or {}
    if display.get('injected') or display.get('kind') == 'hidden' or text.lstrip().startswith('/'):
        return False
    return bool(text.strip() or (payload.get('attachments_v1') or {}).get('media'))


def _joins(head, row):
    return plain_message(row) and row.get('principal_id') == head.get('principal_id')


def batch_text(rows):
    return '\n\n'.join(text for text in (row['payload']['text'].strip() for row in rows) if text)


def _batch_row(head, rows):
    row = dict(head)
    payload = deepcopy(head['payload'])
    payload['text'] = batch_text(rows)
    media, types = [], []
    for other in rows:
        data = other['payload'].get('attachments_v1') or {}
        media.extend(deepcopy(data.get('media') or []))
        types.extend(data.get('media_types') or [])
    if media:
        payload['attachments_v1'] = {**(head['payload'].get('attachments_v1') or {}), 'media': media,
                                     'media_types': types}
    row['payload'] = payload
    row['message_batch'] = [other['admission_id'] for other in rows]
    return row


def _interactive(authority, session_id, live):
    from gateway.session_queued_controls import _interactive as interactive
    with live.event_stream.lock:
        return interactive(authority, session_id)


def _authorized(authority, ref, live, row):
    """A follower passes the same local input check its own claim would have run."""
    from gateway.config import Platform
    if live.source.platform != Platform.LOCAL:
        return True
    from gateway.session_operator import check_local_input
    try:
        check_local_input(authority, ref, row)
    except AuthorityRefusal:
        return False
    return True


async def absorb_queued_messages(authority, ref, live, row):
    """The claimed *row*, or a copy that carries the person's messages queued directly behind it as one
    turn. Each one taken is a committed transfer bound to the claim; on a refusal nothing is taken."""
    if row.get('resume') is not None or row.get('event_digest') or not plain_message(row):
        return row
    try:
        if not await asyncio.to_thread(_interactive, authority, ref.session_id, live):
            return row
        from gateway.session_event_digest import _pending
        pending = await asyncio.to_thread(_pending, authority, ref.session_id)
    except Exception:
        logger.warning('Message batch read failed for %s', ref.session_id, exc_info=True)
        return row
    followers = []
    for other in pending:
        if other['status'] != 'queued' or other['seq'] <= row['seq']:
            continue
        if (not _joins(row, other) or len(followers) >= BATCH_MAX - 1
                or not _authorized(authority, ref, live, other)):
            break
        followers.append(other)
    if not followers:
        return row
    from gateway.session_persistence import authority_persistence
    from gateway.session_queued_controls import _register, _unregister
    from gateway.session_runtime_workers import tracked_write
    generation, session_id = row['generation'], ref.session_id
    ids = [other['admission_id'] for other in followers]
    with live.event_stream.lock:
        for admission_id in ids:
            _register(authority, session_id, generation, admission_id)
    try:
        taken = await tracked_write(authority, partial(
            authority_persistence(authority).admissions.steer_batch, epoch=authority.epoch,
            admission_ids=ids, generation=generation))
    except AuthorityRefusal:
        taken = []
    except Exception:
        logger.warning('Message batch transfer for %s failed', session_id, exc_info=True)
        taken = None
    with live.event_stream.lock:
        entry = authority.steer_transfers.get(session_id)
        got = {record.admission_id for record in taken or ()}
        for admission_id in ids:
            if admission_id in got and entry is not None and entry[0] == generation:
                entry[1][admission_id] = True
            elif taken is not None:
                _unregister(authority, session_id, generation, admission_id)
    if not got:
        return row
    await authority.publish_pending(ref)
    return _batch_row(row, [row, *(other for other in followers if other['admission_id'] in got)])

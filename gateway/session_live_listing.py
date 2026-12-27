"""The live session feeds (``session.list`` live scope, ``session.active_list``) read off the loop.

Both feeds cover every session in ``authority.sessions``, which can hold thousands of rows (mostly
finished cron runs; boot restores only open sessions, an ended one comes back on first touch).
Walking it one row at a time on the loop cost three full hydrations plus a receipt JSON parse per
session: the loop stalled past 10 s, WS writes and the Telegram adapter's ``updater.stop()`` missed
their deadlines (#141236).

Here the loop does only in-memory work (authorization and liveness from ``LiveSession``); the store
facts for a batch of sessions are ONE worker-thread read: picker columns, runtime revision and
generation, pending admissions, and the local receipt target's ``ended_at``.
"""
from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass

from gateway.session_contract import SessionHandle, SessionRef
from persistence.core.errors import AuthorityRefusal

# Keep a few hundred mounts in one worker read; larger registries still yield between bounded batches.
LISTING_BATCH = 512

_SKIPPED_REASONS = frozenset({'permission_denied', 'profile_mismatch', 'not_found'})


@dataclass(frozen=True)
class LiveEntry:
    session_id: str
    live: object
    handle: SessionHandle
    row: dict
    pending: list
    closed: bool


def _store_facts(store, session_ids):
    """Worker thread: ``{sid: row}`` and ``{sid: [pending admission]}`` for *session_ids*, in one read.

    ``target_ended_at`` is the local receipt target's ``ended_at`` (``closed_and_unviewed``'s read). A
    malformed or non-local receipt reads as no target, as ``_local_target`` does."""
    facts = store.sessions.live_listing_facts(session_ids)
    pending = {sid: [{'target_session_id': sid, **asdict(ref)} for ref in refs] for sid, refs in facts.pending.items()}
    return {sid: asdict(row) for sid, row in facts.rows.items()}, pending


def _poll_facts(authority, session_ids):
    from gateway.session_list_projections import scoped_projection
    from gateway.session_persistence import authority_persistence

    store = authority_persistence(authority)
    revision = getattr(store.sessions, 'live_listing_revision', None)
    return scoped_projection(authority, ('live', tuple(session_ids)),
                             (lambda: revision(session_ids)) if revision is not None else None,
                             lambda: _store_facts(store, session_ids))


def _unpublished_claim(live, rows):
    claiming = live.claiming
    return (claiming if claiming is not None and any(
        row['admission_id'] == claiming['admission_id'] and row['status'] == 'started' for row in rows) else None)


def _masked_pending(live, rows):
    """Match ``SessionAuthority._pending_rows`` while a claim or settlement is unpublished."""
    if (claiming := _unpublished_claim(live, rows)) is not None:
        rows = [claiming if row['admission_id'] == claiming['admission_id'] else row for row in rows]
    if not live.settling:
        return rows
    merged = {row['admission_id']: row for row in rows}
    merged.update(live.settling)
    return sorted(merged.values(), key=lambda row: row['seq'])


def _execution_state(pending) -> str:
    statuses = {row['status'] for row in pending}
    return 'unknown' if 'unknown' in statuses else ('running' if 'started' in statuses else 'idle')


def _readable(authority, actor, session_id) -> bool:
    if session_id not in authority.sessions:
        return False  # retired since the snapshot: a listing never restores a session
    from gateway.session_retirement import LISTING_READ
    token = LISTING_READ.set(True)
    try:
        authority.authorize(actor, SessionRef(actor.profile_id, session_id), 'session:read')
    except AuthorityRefusal as exc:
        if exc.reason not in _SKIPPED_REASONS:
            raise
        return False
    finally:
        LISTING_READ.reset(token)
    return True


async def live_entries(authority, actor) -> list[LiveEntry]:
    """Every live session *actor* may read, with its handle, picker row and closed-and-unviewed verdict."""
    from gateway.session_local_close import closed_idle_unviewed
    entries = []
    snapshot = tuple(authority.sessions)
    for start in range(0, len(snapshot), LISTING_BATCH):
        batch = [sid for sid in snapshot[start:start + LISTING_BATCH] if _readable(authority, actor, sid)]
        if not batch:
            continue
        owners = {sid: authority.sessions[sid] for sid in batch}
        while True:
            returned = [live.returned_claims for live in owners.values()]
            rows, pending = await asyncio.to_thread(_poll_facts, authority, batch)
            if authority.retiring or authority.retired:
                return []
            if returned == [live.returned_claims for live in owners.values()]:
                break
        for sid in batch:
            live, row = authority.sessions.get(sid), rows.get(sid)
            if live is not owners[sid] or row is None:
                continue  # retired during the read, or its row was deleted (``_handle``'s not_found)
            admissions = pending.get(sid, [])
            generation = row['runtime_generation'] - int(_unpublished_claim(live, admissions) is not None)
            masked = _masked_pending(live, admissions)
            state = _execution_state(masked)
            handle = SessionHandle(SessionRef(authority.profile_id, sid), authority.instance_id, authority.epoch,
                                   row['runtime_revision'], generation, state)
            entries.append(LiveEntry(sid, live, handle, row, masked,
                                     closed_idle_unviewed(live, state, row['target_ended_at'])))
    return entries


def _page_rows(authority, entries, picker):
    """Worker: project the chosen entries without touching the loop's session registry."""
    from gateway.session_picker_fields import live_picker_page
    sessions = []
    for entry in entries:
        row = entry.row
        sessions.append({'session_id': entry.session_id, 'id': entry.session_id, 'title': row.get('title') or '',
                         'source': row.get('source'), 'started_at': row.get('started_at'),
                         'message_count': row.get('message_count', 0), 'model': row.get('model'),
                         'archived': bool(row.get('archived')), 'hidden': bool(row.get('hidden'))})
    if picker:
        sessions = live_picker_page(authority, sessions, len(sessions), picker=True)
    for session, entry in zip(sessions, entries):
        # A subagent's approval waits on the session even when its own turn is idle.
        session['running'] = entry.handle.execution_state == 'running' or entry.live.controls.has_background()
    return sessions


async def live_page(authority, entries, limit, workspace, picker, audience):
    """Cut an unfiltered page before taking locks; otherwise filter before applying the limit."""
    from gateway.session_picker_fields import live_picker_page
    filtered = workspace is not None or audience is not None
    entries.sort(key=lambda entry: entry.row.get('started_at') or 0, reverse=True)
    while not authority.retiring and not authority.retired:
        entries = [e for e in entries if authority.sessions.get(e.session_id) is e.live]
        candidates = entries if filtered else entries[:limit]
        page = await asyncio.to_thread(_page_rows, authority, candidates, picker and not filtered)
        if authority.retiring or authority.retired:
            break
        if any(authority.sessions.get(e.session_id) is not e.live for e in candidates):
            continue  # refill the page from the original authorized entries, never a replacement
        if filtered:
            # Recheck ownership and cancellation after potentially blocking control locks,
            # before passing any ids to a plugin or resolving workspace membership.
            page = await asyncio.to_thread(live_picker_page, authority, page, limit, workspace, picker, audience)
            if authority.retiring or authority.retired:
                break
            if any(authority.sessions.get(e.session_id) is not e.live for e in candidates):
                continue
        return page
    return []

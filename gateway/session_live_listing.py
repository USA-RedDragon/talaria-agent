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
from persistence.conversation.sessions import LiveListingRow
from persistence.core.errors import AuthorityRefusal

# Keep a few hundred mounts in one worker read; larger registries still yield between bounded batches.
LISTING_BATCH = 512

_SKIPPED_REASONS = frozenset({'permission_denied', 'profile_mismatch', 'not_found'})


@dataclass(frozen=True)
class LiveEntry:
    session_id: str
    live: object
    handle: SessionHandle
    row: LiveListingRow
    pending: list
    closed: bool


def _store_facts(store, session_ids):
    """Worker thread: ``{sid: row}`` and ``{sid: [pending admission]}`` for *session_ids*, in one read.

    ``target_ended_at`` is the local receipt target's ``ended_at`` (``closed_and_unviewed``'s read). A
    malformed or non-local receipt reads as no target, as ``_local_target`` does."""
    facts = store.sessions.live_listing_facts(session_ids)
    pending = {sid: [{'target_session_id': sid, **asdict(ref)} for ref in refs] for sid, refs in facts.pending.items()}
    return facts.rows, pending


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
    if not pending:
        return 'idle'
    statuses = {row['status'] for row in pending}
    return 'unknown' if 'unknown' in statuses else ('running' if 'started' in statuses else 'idle')


def _readable(authority, actor, session_id) -> bool:
    live = authority.sessions.get(session_id)
    if live is None:
        return False  # retired since the snapshot: a listing never restores a session
    from gateway.session_retirement import LISTING_READ
    token = LISTING_READ.set(True)
    try:
        ref = live.listing_ref
        if ref is None or ref.profile_id != actor.profile_id or ref.session_id != session_id:
            ref = SessionRef(actor.profile_id, session_id)
        authority.authorize(actor, ref, 'session:read')
        if live.listing_ref is not ref:
            live.listing_ref = ref
    except AuthorityRefusal as exc:
        if exc.reason not in _SKIPPED_REASONS:
            raise
        return False
    finally:
        LISTING_READ.reset(token)
    return True


async def _live_batches(authority, actor):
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
                return
            if returned == [live.returned_claims for live in owners.values()]:
                break
        yield owners, rows, pending


async def live_entries(authority, actor) -> list[LiveEntry]:
    """Every live session *actor* may read, with its handle, picker row and closed-and-unviewed verdict."""
    from gateway.session_local_close import closed_idle_unviewed
    entries = []
    async for owners, rows, pending in _live_batches(authority, actor):
        for sid in owners:
            live, row = authority.sessions.get(sid), rows.get(sid)
            if live is not owners[sid] or row is None:
                continue  # retired during the read, or its row was deleted (``_handle``'s not_found)
            admissions = pending.get(sid, [])
            generation = row.runtime_generation - int(_unpublished_claim(live, admissions) is not None)
            masked = _masked_pending(live, admissions)
            state = _execution_state(masked)
            handle = SessionHandle(SessionRef(authority.profile_id, sid), authority.instance_id, authority.epoch,
                                   row.runtime_revision, generation, state)
            entries.append(LiveEntry(sid, live, handle, row, masked,
                                     closed_idle_unviewed(live, state, row.target_ended_at)))
    return [] if authority.retiring or authority.retired else entries


def _page_rows(authority, rows, owners, running, picker):
    """Worker: project the chosen rows without touching the loop's session registry."""
    from gateway.session_picker_fields import live_picker_page
    sessions = [{'session_id': row.id, 'id': row.id, 'title': row.title or '', 'source': row.source,
                 'started_at': row.started_at, 'message_count': row.message_count, 'model': row.model,
                 'archived': bool(row.archived), 'hidden': bool(row.hidden)} for row in rows]
    if picker:
        sessions = live_picker_page(authority, sessions, len(sessions), picker=True)
    for session, row in zip(sessions, rows):
        session['running'] = row.id in running or owners[row.id].controls.has_background()
    return sessions


async def live_page(authority, actor, limit, workspace, picker, audience, include_hidden):
    """Rank immutable store rows, retaining only the live facts needed to project the page."""
    from gateway.session_local_close import closed_idle_unviewed
    from gateway.session_picker_fields import live_picker_page
    from persistence.conversation.sessions import INTERNAL_LISTING_SOURCES

    entries, owners, running = [], {}, set()
    async for batch, rows, pending in _live_batches(authority, actor):
        for sid, live in batch.items():
            row = rows.get(sid)
            if (row is None or row.source in INTERNAL_LISTING_SOURCES or authority.sessions.get(sid) is not live
                    or not include_hidden and (row.hidden or row.archived)):
                continue
            state = _execution_state(_masked_pending(live, pending.get(sid, ())))
            if closed_idle_unviewed(live, state, row.target_ended_at):
                continue
            owners[sid] = live
            entries.append(row)
            if state == 'running':
                running.add(sid)
    filtered = workspace is not None or audience is not None
    entries.sort(key=lambda row: row.started_at or 0, reverse=True)
    while not authority.retiring and not authority.retired:
        entries = [e for e in entries if authority.sessions.get(e.id) is owners[e.id]]
        candidates = entries if filtered else entries[:limit]
        page = await asyncio.to_thread(_page_rows, authority, candidates, owners, running, picker and not filtered)
        if authority.retiring or authority.retired:
            break
        if any(authority.sessions.get(e.id) is not owners[e.id] for e in candidates):
            continue  # refill the page from the original authorized entries, never a replacement
        if filtered:
            # Recheck ownership and cancellation after potentially blocking control locks,
            # before passing any ids to a plugin or resolving workspace membership.
            page = await asyncio.to_thread(live_picker_page, authority, page, limit, workspace, picker, audience)
            if authority.retiring or authority.retired:
                break
            if any(authority.sessions.get(e.id) is not owners[e.id] for e in candidates):
                continue
        return page
    return []

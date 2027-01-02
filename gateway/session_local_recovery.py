"""Restore only private, profile-bound local policy into the existing authority."""
import asyncio
import contextlib
import json
import logging
import threading

from gateway.config import Platform
from gateway.session import SessionEntry, SessionSource
from gateway.session_contract import SessionRef
from gateway.session_persistence import authority_persistence
from persistence.authority.bindings import local_session_id
from persistence.core.errors import AuthorityRefusal


def local_adapter_map(authority):
    """The adapter map a LOCAL session of *authority* lives in: ``runner.adapters`` for the launch
    profile, ``runner._profile_adapters[name]`` for a served secondary (its routed home, so
    ``_adapter_for_source`` / ``_adapters_for_profile`` resolve the right transport)."""
    runner = authority.runner
    registry = getattr(runner, 'session_authorities', None)
    name = registry.profile_name(authority) if registry is not None else None
    if name is None:
        return runner.adapters
    profile_adapters = getattr(runner, '_profile_adapters', None)
    if profile_adapters is None:
        profile_adapters = runner._profile_adapters = {}
    return profile_adapters.setdefault(name, {})


def local_adapter(authority):
    """The LOCAL adapter *authority*'s local sessions, and the conversations its chats moved past
    (gateway/session_detached.py), deliver through: created on first use."""
    adapters = local_adapter_map(authority)
    if (adapter := adapters.get(Platform.LOCAL)) is None:
        from gateway.session_local import LocalSessionAdapter
        adapter = adapters[Platform.LOCAL] = LocalSessionAdapter(authority)
    return adapter


def local_source(authority, chat_id, user_id):
    """LOCAL SessionSource for a session owned by *authority*. A served secondary's local sessions
    carry its profile so ``build_session_key`` namespaces them (``agent:<name>:local:...``) and the
    SessionStore writes their rows to that profile's ``state.db``, not the launch store."""
    source = SessionSource(platform=Platform.LOCAL, chat_id=chat_id, user_id=user_id, chat_type='dm')
    registry = getattr(authority.runner, 'session_authorities', None)
    name = registry.profile_name(authority) if registry is not None else None
    if name is not None:
        source.profile = name
    return source


def _refused_check(exc):
    """``<reason[field: detail] at <function>:<line>``: where a receipt check raised, and why, followed
    through every chained ``__cause__`` (``restore_policy`` and ``local_receipt`` wrap the check
    that failed into a bare ``storage_unavailable``). A refusal that names its field shows it here,
    so the log identifies the check rather than only its line (#148540)."""
    import traceback
    frames = traceback.extract_tb(exc.__traceback__)
    cause = exc.reason if isinstance(exc, AuthorityRefusal) else f'{type(exc).__name__}: {exc}'
    if isinstance(exc, AuthorityRefusal) and exc.field:
        cause += f'[{exc.field}]' + (f': {exc.detail}' if exc.detail else '')
    where = f' at {frames[-1].name}:{frames[-1].lineno}' if frames else ''
    chained = f', caused by {_refused_check(exc.__cause__)}' if exc.__cause__ is not None else ''
    return f'{cause}{where}{chained}'


class _ReceiptRefused(AuthorityRefusal):
    """A refused receipt ``restore_local_session`` already logged with its failing check."""


class _CatchUpPending(AuthorityRefusal):
    """The receipt's compression catch-up is committing in a worker; this restore is refused."""


def _stored_receipt(authority, sid, binding=None):
    """*sid*'s stored creation receipt as a dict (``legacy_session_id`` only on an adopted legacy row)."""
    if binding is None:
        binding = authority_persistence(authority).bindings.receipt(sid)
    receipt = {'profile_id': binding.profile_id, 'principal_id': binding.principal_id, 'request_id': binding.request_id,
               'session_id': binding.session_id, 'route': binding.route, 'entry': binding.entry,
               'policy': binding.policy, 'lineage': list(binding.lineage)}
    if binding.legacy_session_id is not None:
        receipt['legacy_session_id'] = binding.legacy_session_id
    return receipt


def _with_untracked_compression(authority, sid, receipt):
    """*receipt*, after recording compression steps an older build published past its tip (#140060).

    The catch-up writes, so it never runs on the owner loop: a contended writer there would stall every
    profile the loop serves. The async restore paths commit it in a worker first
    (``session_local_adoption``); a sync restore on the loop that still finds it hands it to a tracked
    worker, which publishes the session once it commits, and refuses this read.
    """
    from gateway.session_local_adoption import _adopt, _binding, on_owner_loop, schedule_adoption
    if not authority_persistence(authority).bindings.compression_adoptable(_binding(receipt)):
        return receipt
    if on_owner_loop():
        schedule_adoption(authority, sid, receipt)
        raise _CatchUpPending('storage_unavailable')
    _adopt(authority, sid, receipt)
    return _stored_receipt(authority, sid)


def _checked_entry(authority, receipt, source, route, row=None):
    """*receipt*'s entry, once its route, origin and stored identity are this authority's."""
    if receipt['route'] != route:
        raise ValueError('route mismatch')
    entry = SessionEntry.from_dict(receipt['entry'])
    # Older local receipts omitted the served profile from the origin. The receipt's
    # route already matched this authority; fill only that absent field,
    # never accept an explicitly different profile or change the durable route.
    if 'profile' not in receipt['entry']['origin']:
        entry.origin.profile = source.profile
    if (entry.session_key != route
            or entry.origin.to_dict() != source.to_dict()):
        raise ValueError('entry mismatch')
    if row is None:
        row = authority_persistence(authority).sessions.get(entry.session_id, compact=True)
    if row is None or (row.session_key, row.chat_id, row.user_id) != (route, source.chat_id, source.user_id):
        raise ValueError('stored identity mismatch')
    return entry


def owned_receipt(authority, sid, *, binding=None, row=None):
    """*sid*'s stored receipt with its LOCAL source, route and entry, once all are this owner's.

    The receipt's ``profile_id`` is the home path that minted it, kept as stored: the session id
    hashes it (``local_session_id``; a legacy-adopted receipt is bound by its route alone), so a
    store that moved with its profile (another machine, a moved home) still owns its rows. Its
    owner is this store; the route namespace binds the profile."""
    receipt = _stored_receipt(authority, sid, binding)
    chat_id = (receipt['legacy_session_id'] if 'legacy_session_id' in receipt else
               local_session_id(receipt['profile_id'], receipt['principal_id'], receipt['request_id']))
    if receipt['session_id'] != sid or sid != chat_id:
        raise ValueError('identity mismatch')
    source = local_source(authority, chat_id, receipt['principal_id'])
    route = authority.runner.session_store._generate_session_key(source)
    return receipt, source, route, _checked_entry(authority, receipt, source, route, row)


def restorable_receipt(authority, sid, listed=None):
    """*sid*'s receipt and entry once ``restore_local_session``'s checks on the stored receipt pass,
    judged read-only: ``owned_receipt`` plus the stored policy and lineage. A compression catch-up
    still to adopt is judged as the restore would commit it (``bindings.restorable``)."""
    from gateway.session_local_adoption import _binding
    from gateway.session_policy import restore_policy
    if listed is not None:
        binding, row = listed
        receipt, source, route, entry = owned_receipt(authority, sid, binding=binding, row=row)
        restore_policy(receipt['policy'])
        return receipt, entry
    receipt, source, route, entry = owned_receipt(authority, sid)
    restore_policy(receipt['policy'])
    judged = authority_persistence(authority).bindings.restorable(_binding(receipt))
    if judged.current_target == receipt['entry']['session_id']:
        return receipt, entry
    receipt = dict(receipt, entry=dict(judged.entry), lineage=list(judged.lineage))
    # Outside the read: _checked_entry reads the stored row itself.
    return receipt, _checked_entry(authority, receipt, source, route)


def _stray_route_target(authority, receipt, session_id):
    """*session_id* is a replacement the SessionStore's stale-route self-heal minted on this local
    route before #140642: outside the receipt's lineage, never admitted, no transcript. The receipt
    is the route's truth, so restoring it drops that entry instead of refusing the conversation
    forever (``admission_conflict`` on every resume). Anything with history or ledger rows still
    refuses: it is not provably a stray."""
    if not session_id or session_id in receipt.get('lineage', [receipt['session_id']]):
        return False
    if authority_persistence(authority).bindings.target_has_history(session_id):
        return False
    logging.getLogger(__name__).warning(
        'Local route for %s named an empty replacement %s outside its lineage; restoring the receipt target',
        receipt['session_id'], session_id)
    return True


def prepare_local_session(authority, sid, *, catch_up=True):
    """Blocking receipt validation, with no live-session publication.

    Startup uses ``catch_up=False``: any intervening compression is handed back to the
    coordinator, never adopted as an untracked write merely because this is a worker.
    """
    from gateway.session_policy import restore_policy
    try:
        # The catch-up writes, so the receipt as stored must already be this owner's (#140060).
        receipt, source, route, entry = owned_receipt(authority, sid)
        adopted = _with_untracked_compression(authority, sid, receipt) if catch_up else receipt
        policy = restore_policy(adopted['policy'])
        if adopted is not receipt:  # re-read after a catch-up: check the copy that will be served
            receipt, entry = adopted, _checked_entry(authority, adopted, source, route)
        from gateway.session_local_adoption import _binding
        bindings, binding = authority_persistence(authority).bindings, _binding(receipt)
        if not catch_up and bindings.compression_adoptable(binding):
            raise _CatchUpPending('storage_unavailable')
        bindings.validate_lineage(binding)
    except _CatchUpPending:
        raise
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        # The client only sees the bounded code: gateway.log names the check that refused (#140099).
        logging.getLogger(__name__).warning('Local session %s receipt refused: %s', sid, _refused_check(exc))
        if isinstance(exc, AuthorityRefusal):
            raise _ReceiptRefused(exc.reason, field=exc.field, detail=exc.detail) from exc
        raise _ReceiptRefused('storage_unavailable') from exc
    return receipt, source, route, entry, policy


def restore_local_session(authority, sid):
    prepared = prepare_local_session(authority, sid)
    return publish_local_session(authority, sid, prepared)


def local_route_proof(authority, prepared):
    from gateway.session_local_startup import _route_snapshot
    receipt, _, route, _, _ = prepared
    store = authority.runner.session_store
    with store._lock:
        store._ensure_loaded_locked()
        snapshot = _route_snapshot(store, route)
        stray = snapshot is not None and _stray_route_target(authority, receipt, snapshot[0])
    return snapshot, stray


async def restore_for_claim(authority, sid, live):
    """Validate a resident route without publishing or repairing anything.

    The drain holds this session's claim gate and mutation lock. A consistent
    worker read suffices for preflight only: the claim transaction must compare
    the returned binding and recheck the target and lineage before starting.
    Repairs still need the ordinary restore's publication fence.
    """
    from gateway.session_authorities import require_serving
    from gateway.session_events import async_locked
    from gateway.session_history_mount import is_history_mount
    from gateway.session_local_startup import _adapter, _route_snapshot

    def prepare():
        with authority_persistence(authority).messages.read_snapshot() as consistent:
            item = prepare_local_session(authority, sid, catch_up=False)
            if not consistent():
                return None
        return item, local_route_proof(authority, item)

    require_serving(authority)
    if _adapter(authority) is not None and not is_history_mount(live):
        store = authority.runner.session_store
        try:
            result = await asyncio.to_thread(prepare)
        except _CatchUpPending:
            result = None
        async with async_locked(store._lock):
            require_serving(authority)
            if authority.sessions.get(sid) is not live:
                raise AuthorityRefusal('not_found')
            if result is not None and not is_history_mount(live):
                item, proof = result
                receipt, _, route, entry, _ = item
                if (live.route == route and _route_snapshot(store, route) == proof[0]
                        and _route_already_restored(store, route, entry.session_id, receipt['lineage'])):
                    # Same live adapter, source identity and frozen policy checks as
                    # a full restore. Under this lock only the no-op arm can run.
                    publish_local_session(authority, sid, item, route_proof=proof)
                    return _claim_proof(authority, sid, live, item)
    _, item = await _restore_with_item(authority, sid)
    return _claim_proof(authority, sid, live, item)


def _claim_proof(authority, sid, live, item):
    """Pin the exact published route, including after repair. Never read storage from the gate."""
    from gateway.session_local_adoption import _binding
    from gateway.session_local_startup import _adapter, _route_snapshot
    receipt, expected, route, _, policy = item
    store = authority.runner.session_store
    adapter = _adapter(authority)
    source = live.source
    routed = store._entries.get(route)
    snapshot = _route_snapshot(store, route)
    target = receipt['entry']['session_id']
    identity = expected.to_dict()

    def check():
        if adapter is None or _adapter(authority) is not adapter or adapter.authority is not authority:
            raise AuthorityRefusal('runtime_draining')
        # authorize_source's live membership is stronger here: the specific sid must own this source.
        registered = adapter.sources.get(adapter._source_key(source))
        if (authority.sessions.get(sid) is not live or live.source is not source or live.route != route
                or registered is None or registered[0] is not source or registered[1] != adapter._identity(source)
                or source.to_dict() != identity or adapter.policies.get(sid) != policy
                or authority.runner.session_store is not store or store._entries.get(route) is not routed
                or routed is None or routed.session_id != target or _route_snapshot(store, route) != snapshot):
            raise AuthorityRefusal('storage_unavailable')

    return _binding(receipt), check


async def arestore_local_session(authority, sid, *, viewer=False):
    ref, _ = await _restore_with_item(authority, sid, viewer=viewer)
    return ref


async def _restore_with_item(authority, sid, *, viewer=False):
    from gateway.session_authorities import require_serving
    from gateway.session_events import async_locked
    from gateway.session_local_adoption import adopt_before_restore
    from gateway.session_local_startup import _route_snapshot
    db = authority_persistence(authority)
    sessions = db.sessions
    store = authority.runner.session_store

    def prepare():
        generation = sessions.read_generation()
        token = None
        if viewer and callable(getattr(db.admissions, 'resume_token', None)):
            with db.messages.read_snapshot() as consistent:
                item = prepare_local_session(authority, sid, catch_up=False)
                token = db.admissions.resume_token(session_id=sid, include_lineage=True)
                if not consistent():
                    return None
        else:
            item = prepare_local_session(authority, sid, catch_up=False)
        proof = local_route_proof(authority, item)
        # A stray repair depends on other sessions' history, not just this root.
        if token is not None and proof[0] is not None and proof[0][0] not in item[0]['lineage']:
            token = None
        return generation, item, proof, token

    before = authority.sessions.get(sid)
    reads = authority.__dict__.setdefault('_local_restore_reads', {})
    key = (asyncio.get_running_loop(), sid, id(before), viewer)
    gate = authority.__dict__.setdefault('_local_restore_gate', asyncio.Lock())

    from gateway.session_runtime_workers import generation_retry, resume_check, shared_read

    async def restore():
        delay = 0
        while True:
            retry = bool(delay)
            delay = await generation_retry(delay)
            try:
                # Only the original generation check benefits from serialization.
                # A reader refresh can race further commits: never hold the gate
                # across those handoffs and stall unrelated sessions behind it.
                async with contextlib.AsyncExitStack() as serialized:
                    if not (retry and viewer):
                        await serialized.enter_async_context(gate)
                    require_serving(authority)
                    prepared = await asyncio.to_thread(prepare)
                    if prepared is None:
                        continue
                    generation, item, proof, token = prepared
                    with contextlib.ExitStack() as cleanup:
                        check = None
                        while True:
                            async with async_locked(store._lock, on_wait=check.release if check else None):
                                require_serving(authority)
                                if before is not None and authority.sessions.get(sid) is not before:
                                    raise AuthorityRefusal('not_found')
                                if _route_snapshot(store, item[2]) != proof[0]:
                                    break
                                fresh = (check.unchanged() if check is not None
                                         else generation == sessions.read_generation())
                                if fresh:
                                    ref = publish_local_session(authority, sid, item, route_proof=proof)
                                    return ref, authority.sessions[sid], item
                            # The first snapshot already has the root proof. Only
                            # lease a reader on a lost global fence, outside both
                            # locks, then recheck the live mount and route above.
                            if check is None and token is not None:
                                await serialized.aclose()
                                check = await resume_check(authority, cleanup, db.admissions, sid, token)
                                if check is not None:
                                    continue
                            if check is None or not await check.refresh():
                                break
            except _CatchUpPending:
                if not await adopt_before_restore(authority, sid):
                    raise

    require_serving(authority)
    ref, live, item = await shared_read(reads, key, restore)
    require_serving(authority)
    if authority.sessions.get(sid) is not live:
        raise AuthorityRefusal('not_found')
    return ref, item


def publish_local_session(authority, sid, prepared, *, route_proof=None):
    """Publish on the owner loop. Startup supplies a locked, read-only route proof."""
    from gateway.session_authority import LiveSession
    from gateway.session_local import LocalSessionAdapter
    receipt, source, route, entry, policy = prepared
    chat_id, target, store = source.chat_id, entry.session_id, authority.runner.session_store
    adapter = local_adapter(authority)
    if not isinstance(adapter, LocalSessionAdapter) or adapter.authority is not authority:
        raise AuthorityRefusal('runtime_draining')
    live = authority.sessions.get(sid)
    from gateway.session_history_mount import is_history_mount
    if live is None or is_history_mount(live):
        source = adapter.kept_source(source)
        with store._lock if route_proof is None else contextlib.nullcontext():
            if route_proof is None:
                store._ensure_loaded_locked()
            current = store._entries.get(route)
            if current is not None and current.session_id != target:
                if not (_stray_route_target(authority, receipt, current.session_id)
                        if route_proof is None else route_proof[1]):
                    raise AuthorityRefusal('admission_conflict')
                current = None
            # The receipt is the creation copy; a persisted entry for the same target keeps the
            # route's explicit ``/yolo`` toggle (an OFF over a ``--yolo`` launch must survive a
            # cold restore). An untoggled entry stays None and keeps following the launch policy.
            if current is not None:
                entry.yolo = current.yolo
            entry.origin = source
            store._entries[route] = entry
        adapter.policies[chat_id] = policy
        if live is None:
            authority.sessions[sid] = LiveSession(source, route)
            authority.retired_local.discard(sid)  # back in memory (session_retirement)
        else:
            # A read-only view opened before the adoption (a metadata read, another viewer) becomes the
            # adopted conversation in place, so its viewers keep their subscriptions (as restore_api_session).
            live.source, live.route = source, route
        adapter.register_source(source)
    elif (not adapter.authorize_source(live.source)
          or live.source.to_dict() != source.to_dict()
          or adapter.policies.get(chat_id) != policy):
        raise AuthorityRefusal('storage_unavailable')
    elif _route_already_restored(store, route, target, receipt.get('lineage', [sid])):
        pass  # every claim of a live session lands here: no write, so no wait on the store lock
    else:
        with store._lock if route_proof is None else contextlib.nullcontext():
            current = store._entry_locked(route) if route_proof is None else store._entries.get(route)
            if current is None:
                # A route the loaded store cannot see (an older release's scope, a pruned row) is the
                # receipt's to rebuild, as on a cold restore: refusing wedges every claim until a restart.
                entry.origin = source
                store._entries[route] = entry
            elif (current.session_id not in receipt.get('lineage', [sid])
                    and not (_stray_route_target(authority, receipt, current.session_id)
                             if route_proof is None else route_proof[1])):
                raise AuthorityRefusal('admission_conflict')
            else:
                current.session_id = target
    return SessionRef(authority.profile_id, sid)


def _route_already_restored(store, route, target, lineage):
    """The loaded route already names *target*, a lineage member: the locked branch would only
    re-assign the same id. Read without ``store._lock`` (one dict lookup, atomic under the GIL),
    because worker threads hold that lock across state.db writes and the restore runs on the loop.
    Any other shape takes the lock and is re-checked there."""
    current = store._entries.get(route)
    return current is not None and current.session_id == target and target in lineage


def transcript_target(authority, ref, *, restore=True):
    """The current physical transcript of logical *ref* (a local receipt's entry, else the tip). *restore*
    False: the session was restored just now (``atranscript_target``), so only the receipt is read."""
    live = authority.sessions[ref.session_id]
    if live.source is not None and live.source.platform == Platform.LOCAL:
        if restore:
            restore_local_session(authority, ref.session_id)
        return authority_persistence(authority).bindings.receipt(ref.session_id).current_target
    return authority.physical_target(ref)


async def atranscript_target(authority, ref):
    """``transcript_target`` with its stored reads off the loop."""
    live = authority.sessions[ref.session_id]
    if live.source is not None and live.source.platform == Platform.LOCAL:
        await arestore_local_session(authority, ref.session_id, viewer=True)
        return await asyncio.to_thread(transcript_target, authority, ref, restore=False)
    return await asyncio.to_thread(authority.physical_target, ref)


# A resume reply's rows reach Ink twice (``messages`` and ``display_messages``). Archived rows are display-only
# and fill only what the live rows leave of this budget, so they keep the reply well under the gateway clients'
# 8 MiB WebSocket frame cap (``hermes_cli/gateway_client.py``) and never push a reply main could send past it.
# Live rows are never dropped.
RESUME_HISTORY_BYTES = 3 * 1024 * 1024


def _live_rows(store, target):
    """The live transcript of physical *target* as replay dicts, each with its ``_row_id``."""
    from persistence.conversation.messages import ConversationRequest
    return [row.as_openai_message() for row in store.messages.read_conversation(
        target, ConversationRequest(include_row_ids=True))]


def display_rows(store, target):
    """``(live row ids, display rows, truncated)`` of physical *target*, the live ids read first
    (``local_history``'s fence). The display rows are the compression lineage as main's resume and the
    REST transcript show it: every live row, and the newest compaction-archived rows that fit what the
    live rows leave of ``RESUME_HISTORY_BYTES`` (``truncated`` when older ones were left out). A lineage
    over the resume cap shows only the live rows."""
    _live_rows_read, ids, kept, truncated, _size = _read_display(store, target)
    return ids, kept, truncated


def _read_display(store, target):
    """``display_rows`` with the live rows it read and their size if the archive needed it."""
    from gateway.rpc_latency import note_count, stage
    from persistence.conversation.messages import ConversationRequest, ResumeTooLarge, TranscriptView
    from storage_limits import resolved_max_resume_messages
    with stage('live'):
        live_rows = _live_rows(store, target)
    live = {row['_row_id'] for row in live_rows}
    try:
        store.messages.assert_resume_safe(target, max_messages=resolved_max_resume_messages())
    except ResumeTooLarge:
        return live_rows, live, [], False, None
    # Only the newest slots that can fit the budget are read (a long chat's whole archive is tens of MB of rows
    # to decode and dedupe, on a worker that holds the GIL against every running turn); the window's margin
    # must fall outside what the budget keeps, else the whole lineage is read as before.
    with stage('lineage'):
        window = store.messages.read_display_window(target, newest_bytes=RESUME_HISTORY_BYTES * 5 // 4)
        lineage = [row.as_openai_message() for row in window.messages]
    note_count('window', len(lineage))
    with stage('fit'):
        kept, truncated, live_bytes = _fit_archive(live_rows, lineage)
    if window.exact_from is not None and not _settled(lineage, kept, truncated, window.exact_from, live):
        note_count('wide', 1)
        with stage('lineage'):
            lineage = [row.as_openai_message() for row in store.messages.read_conversation(
                target, ConversationRequest(view=TranscriptView.DISPLAY, include_lineage=True, include_row_ids=True))]
        with stage('fit'):
            kept, truncated, live_bytes = _fit_archive(live_rows, lineage, live_bytes)
    return live_rows, live, kept, truncated, live_bytes


def _settled(window, kept, truncated, exact_from, live):
    """Whether *kept* (``_fit_archive`` of the *window*) is what the whole lineage would keep: the budget ran out
    inside the window, and every archived row kept is at or after its exact part (``exact_from``)."""
    if not truncated:
        return False
    start = next((i for i, row in enumerate(window) if row['_row_id'] == exact_from), None)
    if start is None:
        return False
    margin = {row['_row_id'] for row in window[:start]} - live
    return not any(row['_row_id'] in margin for row in kept)


def _row_bytes(rows):
    return sum(len(json.dumps(row, default=str)) for row in rows)


def _fit_archive(live_rows, display, live_bytes=None):
    """``(display rows kept, truncated, live bytes)``: every live row of *display*, and its newest archived rows that fit
    what *live_rows* leave of ``RESUME_HISTORY_BYTES`` (*live_bytes*: their size, when already known). Once one
    does not fit, no older archived row is sized."""
    live = {row['_row_id'] for row in live_rows}
    kept, used, truncated = [], live_bytes, False
    for row in reversed(display):
        if row['_row_id'] not in live:
            if truncated:
                continue
            if used is None:  # No archive: never JSON-encode the live transcript just to size it.
                used = live_bytes = _row_bytes(live_rows)
            used += len(json.dumps(row, default=str))
            truncated = used > RESUME_HISTORY_BYTES
            if truncated:
                continue
        kept.append(row)
    return kept[::-1], truncated, live_bytes


def tail_window(rows, max_rows=None, max_bytes=None):
    """``(rows, windowed)``: the newest of display *rows* within *max_rows* rows and *max_bytes* of their JSON
    (the newest row is always kept, however big). When older rows are left out, the first kept row carries
    ``archived_truncated`` and its ``row_id``: the marker a viewer pages the rest from (``session.transcript``,
    newest first). The window never opens on a tool result, whose call is before it. Only the newest rows are
    sized, so a long chat costs what the window holds, not the transcript."""
    if not rows or (max_rows is None and max_bytes is None):
        return rows, False
    start, used = len(rows), 0
    while start > 0:
        if max_rows is not None and len(rows) - start >= max_rows:
            break
        size = len(json.dumps(rows[start - 1], default=str))
        if max_bytes is not None and start < len(rows) and used + size > max_bytes:
            break
        used, start = used + size, start - 1
    while 0 < start < len(rows) - 1 and rows[start].get('role') not in ('user', 'assistant'):
        start += 1
    if start == 0 or type(rows[start].get('row_id')) is not int:
        return rows, False
    return [{**rows[start], 'archived_truncated': True}, *rows[start + 1:]], True


class HistoryMoved(Exception):
    """The lineage ``prepare_history`` read no longer stands (a rewind, a compaction, a rewrite landed since), and
    ``local_history`` runs on the owner loop, where re-reading it would stall every other request. The caller
    prepares again off the loop; it has not joined the session's viewers yet."""


# The lineage reads in flight, by loop, store and physical target: viewers opening the same long chat together
# (a reconnect storm, several hub tabs) share one read instead of each decoding the whole transcript.
_prepares: dict = {}


async def prepare_history(authority, ref):
    """``local_history``'s lineage read, off the owner loop and shared by every viewer opening *ref*'s transcript
    meanwhile; the locked part reads only the rows appended since (``_live_since``)."""
    from gateway.rpc_latency import stage, timed_in_worker
    with stage('target'):
        target = await atranscript_target(authority, ref)
    store = authority_persistence(authority)
    key = (id(asyncio.get_running_loop()), id(store), target)
    read = _prepares.get(key)
    if read is None:
        read = _prepares[key] = asyncio.ensure_future(timed_in_worker(_read_history, store, target))
        read.add_done_callback(lambda done: (_prepares.pop(key, None) if _prepares.get(key) is done else None,
                                             done.cancelled() or done.exception()))  # retrieved: nobody may await it
    return (target, *await asyncio.shield(read))


# The last few lineages read: a transcript nobody wrote since is not projected again (a reconnect storm reopens
# every chat; the unchanged ones were each re-read and re-projected whole). Keyed by the store and the physical
# target; valid only while the lineage's revision fingerprint (rows, ids, rewrites) is the one it was read at.
_HISTORY_CACHE_SIZE = 4
_history_cache: dict = {}
_history_cache_lock = threading.Lock()


def _read_history(store, target):
    """``(display_rows(...), (live rows, revision))``, read on a worker thread. The revision is taken BEFORE
    the rows: a write landing between them moves it, so the locked part re-reads rather than trust the rows."""
    from gateway.rpc_latency import note_count, stage
    key = (id(store), target)
    with stage('rev'):
        revision = store.messages.conversation_revision(target)
        lineage_revision = store.messages.conversation_revision(target, include_lineage=True)
    with _history_cache_lock:
        hit = _history_cache.get(key)
    if hit is not None and hit[0] == lineage_revision:
        note_count('cached', 1)
        return hit[1], (hit[2], revision, hit[4])
    live_rows, live_ids, kept, truncated, live_bytes = _read_display(store, target)
    rows = live_ids, kept, truncated
    with _history_cache_lock:
        _history_cache.pop(key, None)
        _history_cache[key] = (lineage_revision, rows, live_rows, store, live_bytes)  # the store held: its id stays its own
        while len(_history_cache) > _HISTORY_CACHE_SIZE:
            _history_cache.pop(next(iter(_history_cache)))
    note_count('rows', len(live_rows))
    return rows, (live_rows, revision, live_bytes)


def _read_tail(store, target, max_rows, max_bytes):
    """``(newest live rows, revision, complete, strict)`` of physical *target*, read on a worker thread for a tail-window
    resume, or None when the whole lineage must be read: the display history may hold archived rows (a compaction,
    a lineage) that the byte budget would keep next to a live transcript this small. The revision is taken BEFORE
    the rows, as ``_read_history`` does. When archived rows exist but cannot be shown (the resume is too large, or
    the live rows alone pass ``RESUME_HISTORY_BYTES``: ``_fit_archive`` keeps none) the display IS the live rows;
    *strict*: the whole read marks the first row ``archived_truncated`` even with no window, so only a cut window
    (which marks its own first row) answers the same."""
    from persistence.conversation.messages import ResumeTooLarge
    from storage_limits import resolved_max_resume_messages
    revision = store.messages.conversation_revision(target)
    tail = store.messages.read_live_tail(target, max_rows=max_rows, max_bytes=max_bytes,
                                         size_cap=RESUME_HISTORY_BYTES)
    if tail is None:
        return None
    strict = False
    if tail.archive:
        try:
            store.messages.assert_resume_safe(target, max_messages=resolved_max_resume_messages())
        except ResumeTooLarge:
            pass
        else:
            if tail.live_bytes <= RESUME_HISTORY_BYTES:
                return None
            strict = True
    return [row.as_openai_message() for row in tail.messages], revision, tail.complete, strict


async def prepare_tail(authority, ref, max_rows, max_bytes):
    """``prepare_history`` for a viewer that takes only a tail window: only the rows the window can hold are read
    and built (a 30k-row chat's whole history cost 1.5 s of CPU per cold resume), shared by every viewer opening
    *ref* meanwhile. None when the whole transcript is needed (``prepare_history`` then)."""
    from gateway.rpc_latency import stage, timed_in_worker
    with stage('target'):
        target = await atranscript_target(authority, ref)
    store = authority_persistence(authority)
    key = (id(asyncio.get_running_loop()), id(store), target, max_rows, max_bytes)
    read = _prepares.get(key)
    if read is None:
        read = _prepares[key] = asyncio.ensure_future(timed_in_worker(_read_tail, store, target, max_rows, max_bytes))
        read.add_done_callback(lambda done: (_prepares.pop(key, None) if _prepares.get(key) is done else None,
                                             done.cancelled() or done.exception()))
    read = await asyncio.shield(read)
    return None if read is None else (target, *read)


def tail_history(authority, ref, prepared, max_rows, max_bytes):
    """``(rows, total, windowed)`` (None: read the whole transcript): ``local_history`` + ``tail_window`` of a
    ``prepare_tail`` read, in time proportional to the window. The rows appended since the read are added; a rewind, compaction or rewrite since
    raises ``HistoryMoved`` as in ``local_history``. *total* is the chat's row count."""
    store = authority_persistence(authority)
    target = transcript_target(authority, ref, restore=False)
    if prepared[0] != target:
        raise HistoryMoved
    live, revision, complete, strict = prepared[1:]
    rows, tail = _live_since(store, target, (live, revision, 0))
    total = revision.active_count + len(tail)
    out = _mark_handoffs([{**{k: v for k, v in row.items() if k != '_row_id'}, 'row_id': row['_row_id']}
                          for row in rows])
    window, windowed = tail_window(out, max_rows, max_bytes)
    if (not complete or strict) and not windowed:
        return None  # the read was too short to show the window starts inside it: the whole read answers
    return window, total, windowed


def omitted_history_state(store, target):
    """``(todo_state, message_count)`` of a resume that omits its transcript: the physical *target*'s stored
    count and its todo plan, read through the storage handle *store*. Skips the display-row lineage read; the
    todo lookup still walks the lineage's todo rows (removed ones included, so an undone plan stays gone)."""
    from tui_gateway.tool_progress import _todo_state_from_db
    row = store.sessions.get(target)
    if row is None:  # deleted since the attach resolved it
        raise AuthorityRefusal('not_found')
    return _todo_state_from_db(store, target), int(row.message_count or 0)


def _merge_live_in_stored_order(display, live):
    """The live rows in stored (``row_id``) order, each archived display row placed before the live
    row it preceded in display order.

    Display deduplication keeps a carried message at its FIRST copy's position, so after a rotated
    compression the copied tail sits before the new summary. Clients take the live rows of a resume
    as the transcript (the CLI's ``conversation_history``, ``/undo``'s prefix, rollback, ACP replay),
    so the live subsequence must be the stored one; archived rows only anchor between live rows."""
    current = {row['_row_id'] for row in live}
    groups, pending, shown = [], [], 0
    for row in display:
        if row['_row_id'] in current:
            groups.append(pending)
            pending, shown = [], shown + 1
        else:
            pending.append({**row, 'archived': True})
    shown_ids = {row['_row_id'] for row in display} & current
    rows, seen = [], 0
    for row in sorted(live, key=lambda r: r['_row_id']):
        if row['_row_id'] in shown_ids:
            rows.extend(groups[seen])
            seen += 1
        rows.append(row)
    return rows + pending


def _live_since(store, target, snapshot):
    """``(live rows of physical *target* now, the rows appended since)``, from *snapshot*
    ``(rows, revision, bytes)``: only the appended rows are read, never the whole transcript again. ``HistoryMoved`` when anything but an append landed
    (the projection of the earlier rows may differ), or when a tail row's projection needs a row before it."""
    from persistence.conversation.messages import ConversationRequest
    rows, old, _bytes = snapshot
    current = store.messages.conversation_revision(target)
    if current == old:
        return rows, ()
    if (current.lineage_ids != old.lineage_ids or current.transcript_revision != old.transcript_revision
            or current.active_count < old.active_count or current.max_active_id < old.max_active_id):
        raise HistoryMoved  # a rewind, compaction or rewrite, not an append
    if rows and rows[-1]['_row_id'] != old.max_active_id or not rows and old.max_active_id:
        raise HistoryMoved  # the stored tail row is not a live one (the projection dropped it): its reply pairs with it
    tail = [row.as_openai_message() for row in store.messages.read_conversation(
        target, ConversationRequest(include_row_ids=True, after_id=old.max_active_id))]
    now = store.messages.conversation_revision(target)  # after the rows: a write landing since moves the count
    if (now.lineage_ids != old.lineage_ids or now.transcript_revision != old.transcript_revision
            or now.active_count - old.active_count != len(tail)
            or any(row['role'] == 'tool' and row.get('tool_call_id') and not row.get('_tool_call_uid') for row in tail)):
        raise HistoryMoved
    return [*rows, *tail], tail


def local_history(authority, ref, prepared=None):
    """Display history of logical *ref*: every stored row the user saw, in display order.

    A row outside the current physical transcript's active set (summarized away by a compression)
    carries ``archived: true``: it is shown, never live, so no undo, retry or rewind may target it.
    The rows without it are exactly the live transcript's, so a client choosing among live rows sees
    what it saw before. That includes a micro-compaction merge (``display_metadata.model_only``): its
    originals are the archived rows renderers show, so renderers skip the merge itself.

    Each row carries its durable ``messages.id`` as ``row_id`` (the ``TranscriptMessage`` field
    Desktop hydration and the legacy ``session.history`` already use): a ``session.mutate`` rewind
    addresses its ``target_message_id`` by it, so a snapshot without it leaves no way to undo/retry.
    *prepared* (``prepare_history``) is kept while every row it read as live still is, and the rows appended
    since are read on top of it; a rewind or compaction since then raises ``HistoryMoved`` (this runs on the
    owner loop: the caller prepares again off it). Without *prepared* the whole lineage is read here, so only
    a worker thread calls it that way. When the byte budget left older archived rows out
    (``display_rows``), the first row carries ``archived_truncated: true``.
    """
    store = authority_persistence(authority)
    # A prepared read restored the session an instant ago (``prepare_history``): only the receipt is read again.
    target = transcript_target(authority, ref, restore=prepared is None)
    fresh = prepared is not None and prepared[0] == target
    if prepared is not None and not fresh:
        raise HistoryMoved  # the tip moved (a compression rotated it) since the lineage read
    read_live, display, truncated = prepared[1] if fresh else display_rows(store, target)
    # The locked part runs on the owner loop: re-reading the whole live transcript here stalled every other
    # request on it (the device plugin's included) for seconds. The prepared rows stand, plus the rows a cheap
    # revision read says were appended since they were read.
    snapshot = prepared[2] if fresh and len(prepared) > 2 else None
    live, tail = _live_since(store, target, snapshot) if snapshot is not None else (_live_rows(store, target), None)
    live_ids = {row['_row_id'] for row in live}
    if not read_live <= live_ids:
        if prepared is not None:
            raise HistoryMoved
        read_live, display, truncated = display_rows(store, target)
        live = _live_rows(store, target)
    elif live_ids - read_live:
        # Rows appended since the prepare count against the archive budget too (no lineage re-read).
        size = None if tail is None or snapshot[2] is None else snapshot[2] + _row_bytes(tail)
        display, cut, _ = _fit_archive(live, display, size)
        truncated = truncated or cut
    rows = [{**{k: v for k, v in row.items() if k != '_row_id'}, 'row_id': row['_row_id']}
            for row in _merge_live_in_stored_order(display, live)]
    rows = _mark_handoffs(rows)
    if truncated and rows:
        rows[0]['archived_truncated'] = True  # earlier archived history was left out (the byte budget)
    return rows


def _mark_handoffs(rows):
    """Each compaction handoff among *rows* carries what ``session.transcript`` serves for the same stored row
    (``session_transcript_rows.handoff_row``): ``row_kind: 'compaction'``, the reader's summary as ``text`` and
    ``compacted_messages``. The row keeps its role, ``content`` and ``archived`` (undo, retry and the model's
    history read them), so a viewer never has to recognise a handoff by its text."""
    from agent.compaction_display import compaction_summary
    from gateway.session_transcript_rows import ROW_KIND_COMPACTION
    out = []
    for row in rows:
        summary = compaction_summary(row)
        if summary is None:
            out.append(row)
            continue
        out.append({**row, 'row_kind': ROW_KIND_COMPACTION, 'text': summary['summary'],
                    'compacted_messages': summary['compacted_messages']})
    return out


def reopen_local_session(authority, ref):
    """The first admitted turn makes a finalized local session live again (#85303).

    Mounting (``session.resume``) is a read and leaves ``ended_at``/``end_reason`` alone; the drain
    calls this after the turn's local preflight, before execution routes it. A TUI shutdown / WS
    disconnect / idle eviction stamps ``end_reason`` on the physical row. ``SessionStore`` reads any
    stamped row as a stale route (#54878) and, since those reasons are not recoverable, answers the
    turn with a FRESH session — the client keeps waiting on an id that never emits again. The classic
    surfaces clear the stamp on the first real turn (tui_gateway ``_reopen_if_finalized``); the
    authority must too. Only the lineage tip is reopened: a
    compression parent or reset predecessor is never the physical target.
    """
    live = authority.sessions.get(ref.session_id)
    if live is None or live.source is None or live.source.platform != Platform.LOCAL:
        return
    store = authority_persistence(authority)
    target = store.bindings.receipt(ref.session_id).current_target
    row = store.sessions.get(target)
    if row is not None and row.end_reason is not None:
        store.sessions.reopen(target)


def reset_local_session(store, old_entry, session_id, now, display_name):
    entry = SessionEntry(old_entry.session_key, session_id, now, now,
        origin=old_entry.origin, platform=old_entry.platform, chat_type=old_entry.chat_type,
        display_name=display_name if display_name is not None else old_entry.display_name,
        is_fresh_reset=True)
    handle = store._persistence_for_key(old_entry.session_key)
    epochs = getattr(store, '_local_authority_epochs', None) or {}
    epoch = (epochs.get(handle.scope.hermes_home_key, store._local_authority_epoch) if handle is not None
             else store._local_authority_epoch)
    handle.bindings.reset_target(epoch=epoch, parent_session_id=old_entry.session_id, entry=entry.to_dict())
    store._entries[old_entry.session_key] = entry
    return entry


def restore_completion_route(runner, session_key):
    """Background work that outlived its local session reports after a restart: boot left that ended
    session unrestored, so restore it first, as ``authorize`` does on a viewer's first touch, and its
    completion is noted on it as before. Anything else is left to the delivery's own checks."""
    from gateway.run import _parse_session_key
    from gateway.session_authorities import active_authority
    authority, parsed = active_authority(runner), _parse_session_key(session_key) or {}
    if authority is None or parsed.get('platform') != Platform.LOCAL.value or parsed['chat_id'] in authority.sessions:
        return
    with contextlib.suppress(AuthorityRefusal):
        restore_local_session(authority, parsed['chat_id'])


def _messaging_lanes():
    """Every source label ``_messaging_platform`` names a messaging lane for: the platform values and the
    bundled (by directory and manifest name) and registered plugin platforms."""
    from gateway.platform_registry import platform_registry
    from gateway.session_route_recovery import _messaging_platform
    names, aliases = Platform._scan_bundled_plugin_platforms()
    labels = {platform.value for platform in Platform} | names | set(aliases) | platform_registry.registered_names()
    return frozenset(label for label in labels if _messaging_platform(label) is not None)


def release_handed_off_receipts(store, *, epoch):
    """Boot heal for #143286: an older build's ``/handoff`` (or a platform ``/resume``) moved a local
    session onto a messaging lane but kept its local receipt, so every open, pin or rename refused it
    (``stored identity mismatch``) and its title never resolved. Retire each such receipt, so the row
    restores from its route like any other platform session, and move the rest of its conversation
    there with it. Only receipts whose CURRENT target a messaging lane now holds: any other refused
    receipt stays as it is, logged when it is touched. *store* is the storage interface handle."""
    for owner, (target, source) in store.bindings.release_handed_off_receipts(epoch=epoch, lanes=_messaging_lanes()).items():
        logging.getLogger(__name__).info(
            'Local session %s was handed off to %s (row %s); released its local receipt', owner, source, target)


def local_receipt_ids(authority):
    """The receipts boot restores: an open row (or one compressed away, for its catch-up), unsettled input
    or a stored close. An ended session keeps its receipt and stays resumable; ``authorize`` restores it
    on first touch, so the live registry no longer grows with every session ever opened (#143547 LC-36)."""
    return authority_persistence(authority).bindings.boot_session_ids()


def recover_local_sessions(authority, *, schedule=False):
    orphans = []
    for sid in local_receipt_ids(authority):
        try:
            ref = restore_local_session(authority, sid)
            pending = authority_persistence(authority).admissions.list(session_id=sid)
            if any(row.status == 'unknown' for row in pending):
                continue  # the drain pauses on it until its user's Discard
            if schedule and pending:
                authority._schedule(ref)
            orphans.append(sid)
        except (_ReceiptRefused, _CatchUpPending):
            continue  # logged: the check that refused it, or the catch-up handed to a worker
        except AuthorityRefusal as exc:
            logging.getLogger(__name__).warning('Local session %s paused: %s', sid, _refused_check(exc))
    if schedule:
        # A last-viewer close the previous owner stopped before completing (#134889 LC-6b).
        from gateway.session_viewer_close import rearm_persisted_closes, settle_viewer_close
        from gateway.session_runtime_workers import track_mutation
        for sid in rearm_persisted_closes(authority):
            authority._schedule(SessionRef(authority.profile_id, sid))
            if any(row.status == 'unknown' for row in authority_persistence(authority).admissions.list(session_id=sid)):
                # A hard-killed owner's turn: the drain pauses on it, so the close resolves it.
                track_mutation(authority, settle_viewer_close(authority, sid))
        from gateway.session_viewer_close import arm_startup_orphan_closes
        arm_startup_orphan_closes(authority, orphans)

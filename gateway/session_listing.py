"""Read-only native picker history; enumeration never adopts a transcript."""
import base64
import binascii
import hashlib
import collections
from dataclasses import dataclass
import itertools
import json
import os
import sys
import threading
import time

from persistence.core.errors import AuthorityRefusal
from session_rules.legacy_local import client_history_row, validate_legacy_row

from gateway.owner_identity import same_owner
from gateway.rpc_latency import note_page_hit, note_stage
from gateway.session_persistence import authority_persistence, owner_rule
from gateway.session_route_recovery import _messaging_platform, mountable

# Local labels (a cron run is a canonical local session whose last viewer is its own fire).
_LOCAL_SOURCES = ('cli', 'tui', 'gui', 'desktop', 'local', 'cron')
_CURSOR_TAG = 'l1'
_CURSOR_MAX_CHARS = 1024
_QUERY_MAX_CHARS = 200
_BATCH = 200
_BATCH_MAX = 3200
# Rows past the last page's walk the next first batch reads too, so a few new rows keep it one pass.
_WALK_SLACK = 64
MAX_SESSION_IDS = 100
# Closed-row verdicts a stored page reuses (``_judged_closed``): per authority, newest last.
_VERDICTS_MAX = 8192
_SLOW = object()  # the batch's marks cannot judge this row: the full checks run


def check_page_params(params):
    """``query``, ``cursor`` and ``session_ids`` apply to the stored listing only; anything else is ``invalid_params``."""
    ids = params.get('session_ids')
    if ids is not None:
        if (params.get('scope') != 'stored' or not isinstance(ids, list) or not 1 <= len(ids) <= MAX_SESSION_IDS
                or not all(isinstance(sid, str) and sid for sid in ids)):
            raise AuthorityRefusal('invalid_params', field='session_ids')
        if any(key in params for key in ('cursor', 'query', 'workspace', 'title')):
            raise AuthorityRefusal('invalid_params', field='session_ids')
    query, cursor = params.get('query'), params.get('cursor')
    if query is None and cursor is None:
        return
    if params.get('scope') != 'stored' or 'title' in params:
        raise AuthorityRefusal('invalid_params', field='cursor' if query is None else 'query')
    if query is not None and not (isinstance(query, str) and query.strip() and len(query) <= _QUERY_MAX_CHARS):
        raise AuthorityRefusal('invalid_params', field='query')
    if cursor is not None and not isinstance(cursor, str):
        raise AuthorityRefusal('invalid_params', field='cursor')


def _binding_digest(binding):
    """The filters a cursor pages, at a fixed size: a cursor must fit ``_CURSOR_MAX_CHARS`` whatever their length."""
    return hashlib.sha256(json.dumps(list(binding)).encode()).hexdigest()[:32]


def _encode_cursor(offset, binding):
    """*offset*: the storage offset of the first row no page has examined; *binding*: the filters it pages."""
    held = [_CURSOR_TAG, offset, _binding_digest(binding)]
    return base64.urlsafe_b64encode(json.dumps(held).encode()).decode().rstrip('=')


def _decode_cursor(cursor, binding):
    try:
        if len(cursor) > _CURSOR_MAX_CHARS:
            raise ValueError('cursor too long')
        tag, offset, held = json.loads(base64.urlsafe_b64decode(cursor + '=' * (-len(cursor) % 4)))
    except (TypeError, ValueError, binascii.Error):
        raise AuthorityRefusal('invalid_params', field='cursor') from None
    if (tag != _CURSOR_TAG or type(offset) is not int or not 0 <= offset < 2**63
            or held != _binding_digest(binding)):
        raise AuthorityRefusal('invalid_params', field='cursor')
    return offset


def _excluded_sources():
    """Main's picker listed every source but the internal ones; the API transport has its own restore.
    Plugin platforms are ``Platform`` pseudo-members enum iteration never yields, so the query
    excludes rather than enumerates, and each messaging row is judged by the cold mount's own check."""
    from persistence.conversation.sessions import INTERNAL_LISTING_SOURCES
    return (*INTERNAL_LISTING_SOURCES, 'api_server')


def _dropped_labels(rule):
    """``(never, ownerless)``: the ``source`` labels whose rows ``_offered`` drops whatever else they hold, so the
    listing leaves them out in SQL instead of returning them to be judged one by one.
    *never*: neither a local label, a client app's label nor a messaging platform's (delegate runs, ``acp``, ...).
    *ownerless*: local labels no legacy history row carries (``cron``, ``local``): such a row is offered only as a
    closed canonical chat, so one with no ``chat_id`` that does not continue by compression is never offered."""
    from persistence.authority.vocabulary import LEGACY_LOCAL_SOURCES
    from session_rules.legacy_local import client_label, not_client_labels
    never = tuple(sorted(label for label in not_client_labels(rule) | LEGACY_LOCAL_SOURCES
                         if label not in _LOCAL_SOURCES and _messaging_platform(label) is None))
    ownerless = tuple(sorted(label for label in _LOCAL_SOURCES
                             if label not in LEGACY_LOCAL_SOURCES and not client_label(label, rule)))
    return never, ownerless


def _picker_row(row_id, row, tip, sid):
    return {'id': row_id, 'session_id': sid, 'resolved_id': sid, 'title': row.title or '',
            'source': tip.source, 'started_at': row.started_at,
            'message_count': row.message_count, 'model': tip.model, 'running': False}


def _own_profile(store):
    from persistence_assembly import store_owner_name
    return store_owner_name(store.scope.profile_dir) or 'default'


def _route_scope(authority):
    registry = getattr(authority.runner, 'session_authorities', None)
    profile = registry.profile_name(authority) if registry is not None else None
    store = authority.runner.session_store
    namespace = store._resolve_profile_for_key() if profile is None else (
        profile if getattr(store.config, 'multiplex_profiles', False) else None)
    return profile, namespace


def _native_reader(authority, actor):
    """The native transport old local rows are offered to: the one that may resume (adopt) them."""
    return (getattr(authority, '_native_legacy_transports', {}).get(actor.transport_id) == actor
            and {'session:read', 'session:create'} <= actor.capabilities)


def legacy_readable(authority, actor, sid, *, row=None, own_profile=None, rule=None, readable=None):
    """Whether this picker lists old local row *sid* (unadopted: no receipt, no route) to *actor*, so a
    read of it may show it without adopting it (``gateway/session_stored_reads.py``).
    A listing passes what it already holds: *row*, *sid*'s compact row as read in its snapshot, and the store's
    *own_profile* and owner *rule*; each one left None is read here."""
    from gateway.session_local_migration import legacy_row
    store = authority_persistence(authority)
    if row is None:
        row = store.sessions.get(sid, compact=True)
    if actor.profile_id != authority.profile_id or row is None or not _native_reader(authority, actor):
        return False
    rule = owner_rule() if rule is None else rule
    try:
        validate_legacy_row(_own_profile(store) if own_profile is None else own_profile, legacy_row(row),
                            subject=actor.subject, rule=rule)
        if readable is not None:
            return sid in readable
        return store.bindings.authorize_history(session_id=sid, profile_id=actor.profile_id, subject=actor.subject,
                                                may_create='session:create' in actor.capabilities, owner=rule)
    except AuthorityRefusal as exc:
        if exc.reason not in {'not_found', 'permission_denied'}:
            raise
        return False


LIST_AUDIENCE_HOOK = 'filter_session_list'
_AUDIENCE_BATCH = 50


def visible_to(audience, session_ids):
    """The ids among *session_ids* that *audience* may see, as the ``filter_session_list`` plugin hooks
    judge them (a hook returns the ids it keeps, or None for an audience it does not judge). Every hook
    that judges *audience* must keep an id. Fails closed: no hook judging *audience* is a refusal, so a
    scoped listing never falls back to the unscoped one."""
    from hermes_cli.plugins import invoke_hook
    ids = list(dict.fromkeys(session_ids))
    answers = [answer for answer in invoke_hook(LIST_AUDIENCE_HOOK, audience=audience, session_ids=list(ids))
               if isinstance(answer, (list, tuple, set, frozenset))]
    if not answers:
        raise AuthorityRefusal('invalid_params', field='audience', detail='no plugin judges this audience')
    kept = set(ids)
    for answer in answers:
        kept &= {sid for sid in answer if isinstance(sid, str)}
    return kept


def stored_picker_sessions(authority, actor, *, limit, include_hidden=False, workspace=None, picker=False,
                           query=None, cursor=None, audience=None, session_ids=None, view=None, uncached=False,
                           sample_revision=None):
    """Offer legacy local rows only to the same native transport that may resume them.

    Canonical sessions are already in the live feed. Old local rows have no policy
    receipt until explicit resume; listing them must not claim or restore anything.
    *workspace*: only the folder's rows (``hermes -c``'s rule). *picker*: each row carries the picker
    fields, from the columns the listing already read (``gateway/session_picker_fields.py``).
    *query*: only titles or ids containing it (``list_sessions_rich(search_query=)``). *cursor*: continue after
    the page that returned it; ``next_cursor`` is None once the storage listing is exhausted.
    *audience*: only the rows ``visible_to`` keeps for it, judged before the page is cut to *limit*.
    *session_ids*: only these rows, looked up by id with no walk of the storage listing (a pinned chat the
    newest page lacks); an id the picker would not offer, or that is missing, is skipped, and there is no cursor.
    """
    if actor.profile_id != authority.profile_id:
        raise AuthorityRefusal('profile_mismatch')
    rule = owner_rule()
    drops = _dropped_labels(rule)
    binding = (workspace, query, include_hidden) if audience is None else (workspace, query, include_hidden, audience)
    # Offsets count the rows the listing returns, so a cursor holds only under the drop rule that minted it.
    binding = (*binding, drops)
    offset = _decode_cursor(cursor, binding) if cursor is not None else 0
    if not _native_reader(authority, actor):
        if audience is not None:
            visible_to(audience, [])  # an audience no hook judges is refused on every path
        return {'sessions': [], 'scope': 'stored', 'next_cursor': None}
    from persistence.sqlite.conversation._store.local import snapshot_lineage_index
    store = authority_persistence(authority)
    own_profile = _own_profile(store)
    route_scope = _route_scope(authority)
    note_page_hit(False, 'cold')
    cache = _page_cache(authority) if view is None else view.cache

    def read(key=None):
        generation = store.sessions.read_generation()
        if view is not None and key is not None and not isinstance(generation, tuple):
            generation = scope.generation
        if sample_revision is not None:
            sample_revision((generation, rule))
        live = authority.sessions.copy() if key is not None else None
        if key is not None:
            cached = cache.get(key, generation, live)
            if cached is not None and not cached.recheck and _page_visible(authority, actor, cached):
                if not cached.mounted or store.sessions.read_generation() == generation:
                    return cached.result() if view is None else view.hit(cached, scope)
        revision = None
        with store.messages.read_snapshot() as check, snapshot_lineage_index():
            incarnation = generation[0] if (isinstance(generation, tuple) and check.pinned
                                            and (workspace is None or len(workspace) <= 4096)) else None
            if uncached or (view is not None and key is None):
                incarnation = None
            reads = _CachedReads(store, _read_cache(authority), incarnation, live, route_scope)
            if key is not None:
                listing = _listing_query(include_hidden, workspace, query, drops)
                mask = cache.mask(key)
                revision = reads.page_revision(listing, mask)
                if revision is not None and (cached := cache.get(key, generation, live, revision)) is not None:
                    if not cached.jobs_match(store):
                        note_page_hit(False, 'revision')
                    elif not _page_visible(authority, actor, cached):
                        note_page_hit(False, 'visibility')
                    elif not check():
                        note_page_hit(False, 'unstable')
                    else:
                        cached.generation = generation
                        return cached.result() if view is None else view.hit(cached, scope)
            reads.full_rows = uncached or (view is not None and revision is None)
            page = _stored_page(authority, actor, reads, check, limit=limit, include_hidden=include_hidden,
                                workspace=workspace, picker=picker, query=query, offset=offset, binding=binding,
                                audience=audience, session_ids=session_ids, rule=rule, drops=drops, own_profile=own_profile)
            if key is not None and reads.page_safe and reads.mask != mask:
                revision = reads.page_revision(listing, reads.mask)
            if not check():
                note_page_hit(False, 'unstable')
                return page
            reads.keep()
        if key is None:
            return page
        if revision is None:
            note_page_hit(False, 'untracked')
        elif not reads.page_safe:
            note_page_hit(False, 'lineage')
        elif (authority.retiring or authority.retired or reads.examined.intersection(authority.sessions.copy())
              or not _native_reader(authority, actor)):
            note_page_hit(False, 'visibility')
        else:
            saved = cache.put(key, generation, revision, reads, page, retain_fragments=view is None or not view.churning)
            if view is not None and saved is not None:
                return view.render(page, saved, scope)
        return page

    if uncached:
        from persistence.conversation.picker_scope import picker_schema
        with picker_schema(object()):
            return read()
    if (audience is not None or session_ids is not None or type(include_hidden) is not bool
            or workspace is not None and len(workspace) > 4096):
        note_page_hit(False, 'audience' if audience is not None else 'targeted' if session_ids is not None else 'other')
        return read()
    reader = (actor.profile_id, actor.subject, actor.capabilities)
    key = ('stored', reader, rule, binding, limit, picker, offset, own_profile, route_scope)
    with cache.listing_lock:
        if view is not None:
            scope = view.scope(authority, actor, store, rule, own_profile, route_scope)
            from persistence.conversation.picker_scope import picker_schema
            view.select(scope)
            with picker_schema(scope.schema if scope is not None else object()):
                if scope is None:
                    return view.read_unproven(read)
                return read((*key, scope, cursor))
        return read(key)


def _page_visible(authority, actor, cached):
    if any(_stored_closed(authority, actor, sid) is not offered for sid, offered in cached.recheck.items()):
        return False
    owners = {sid: authority.sessions.get(sid) for sid in cached.mounted}
    if cached.mounted:
        facts = _live_facts(authority, authority_persistence(authority), cached.mounted)
        for sid, offered in cached.mounted.items():
            live = owners[sid]
            if live is None or _live_closed(authority, actor, sid, live, facts) != offered:
                return False
    current = authority.sessions.copy()
    return (not (authority.retiring or authority.retired) and _native_reader(authority, actor)
            and not cached.examined.intersection(current)
            and all(current.get(sid) is owners[sid] for sid in cached.mounted))


def _stored_page(authority, actor, store, check, *, limit, include_hidden, workspace, picker, query, offset, binding,
                 audience, session_ids, rule, drops, own_profile=None):
    """``stored_picker_sessions``' page, read inside one ``read_snapshot`` (*check*), so a verdict it keeps for
    later pages (``_judged_closed``) is the one its reads judged."""
    walk, hint_key = {'consumed': 0}, None
    if session_ids is not None:
        candidates = _asked_candidates(authority, actor, store, session_ids, rule, own_profile=own_profile)
    else:
        first = _BATCH
        if offset == 0:
            # Start where the asker's last page of this listing stopped: one ranking pass, not one per batch.
            hint_key = (actor.profile_id, actor.subject, binding, limit)
            first = min(max(_BATCH, _walk_hints(authority).get(hint_key, 0)), _BATCH_MAX)
        candidates = _stored_candidates(authority, actor, store, offset, include_hidden, workspace, query, check,
                                        first_batch=first, walk=walk, rule=rule, drops=drops, own_profile=own_profile)
    sessions, sources, exhausted = [], [], False  # sources: (first row, current segment, listed row)
    scan_started = time.perf_counter()
    while len(sessions) < limit:
        # A scoped page judges candidates in batches: one hook call per batch, not per row.
        wanted = limit - len(sessions) if audience is None else max(limit - len(sessions), _AUDIENCE_BATCH)
        batch = list(itertools.islice(candidates, wanted))
        judged = batch
        if audience is not None:
            kept = visible_to(audience, [row['session_id'] for row, *_ in batch])
            judged = [item for item in batch if item[0]['session_id'] in kept]
        taken = judged[:limit - len(sessions)]
        for row, source, _after, _last in taken:
            sessions.append(row)
            sources.append(source)
        if len(taken) < len(judged):
            offset, exhausted = taken[-1][2], False  # the page is full and kept rows wait for the next one
            break
        if len(batch) < wanted:
            exhausted = True
            break
        offset, exhausted = batch[-1][2], batch[-1][3]
    if exhausted or session_ids is not None:
        offset = None
    if hint_key is not None:
        _walk_hints(authority).put(hint_key, walk['consumed'] + _WALK_SLACK)
        if store.page_safe and store.omitted and picker and query is None and workspace is None:
            if len(sessions) < limit:
                store.mask = tuple(store.omitted), None
            else:
                edge = sources[-1][2]
                if edge.lineage_root_id is None and edge.session.end_reason != 'compression' and edge.last_active is not None:
                    store.mask = tuple(store.omitted), edge.last_active
    fill_started, fill_cpu = time.perf_counter(), time.thread_time()
    note_stage('scan', fill_started - scan_started)
    if picker and sessions:
        from gateway.session_picker_fields import fill_picker_fields
        # The listing left previews out (``_stored_candidates``): read the page's own.
        fill_picker_fields(store, [(row, *source) for row, source in zip(sessions, sources)], listed_previews=False)
    note_stage('fill', time.perf_counter() - fill_started)
    note_stage('fillcpu', time.thread_time() - fill_cpu)
    return {'sessions': sessions, 'scope': 'stored',
            'next_cursor': None if offset is None else _encode_cursor(offset, binding)}


def _listing_query(include_hidden, workspace, query, drops):
    from persistence.conversation.sessions import SessionOrder, SessionQuery

    never, ownerless = drops
    return SessionQuery(exclude_sources=(*_excluded_sources(), *never), exclude_ownerless_sources=ownerless,
                        order=SessionOrder.LAST_ACTIVE, include_hidden=include_hidden, workspace_key=workspace,
                        search_text=query, previews=False, reuse_rows=True, picker_columns=True)


def _stored_candidates(authority, actor, store, offset, include_hidden, workspace, query, check=None, *,
                       first_batch=_BATCH, walk=None, rule=None, drops=None, own_profile=None):
    """Each stored row the picker may list, newest first, from storage *offset*, as
    ``(row, (first row, current segment, listed row), offset after it, last row of the listing)``.
    *drops*: ``_dropped_labels(rule)``, the rows left out in SQL; offsets count the rows the listing returns."""
    from persistence.conversation.sessions import SessionWindow
    own_profile = _own_profile(store) if own_profile is None else own_profile
    rule = owner_rule() if rule is None else rule
    listing = _listing_query(include_hidden, workspace, query, _dropped_labels(rule) if drops is None else drops)
    if getattr(store, 'full_rows', False):
        from dataclasses import replace
        listing = replace(listing, picker_columns=False, reuse_rows=False)
    seen, platforms = set(), {}
    memo = _verdict_memo(authority) if check is not None else None
    batch, start = first_batch, offset
    while True:
        started = time.perf_counter()
        rows = store.sessions.list_sessions(listing, SessionWindow(limit=batch, offset=offset), compact_rows=True)
        listed = time.perf_counter()
        note_stage('list', listed - started)
        end = offset + len(rows)
        short = len(rows) < batch
        # A page still short after a batch is mostly rows it drops: each further batch is larger, so a long
        # listing costs a few ranking passes, not one per 200 rows.
        batch = min(batch * 4, _BATCH_MAX)
        judge = None
        if memo is not None and rows:
            marks = store.bindings.listing_marks([entry.session.chat_id for entry in rows if entry.session.chat_id],
                                                 [entry.session.session_id for entry in rows])
            judge = (marks, memo, check, rule, _ListingReceipts(store, marks, check, rows))
            note_stage('marks', time.perf_counter() - listed)
        legacy_ids = [entry.session.session_id for entry in rows if not entry.session.chat_id]
        readable = store.bindings.readable_history(legacy_ids, profile_id=actor.profile_id, subject=actor.subject,
                                                   may_create='session:create' in actor.capabilities,
                                                   owner=rule) if legacy_ids else None
        live_facts = _live_facts(authority, store, (entry.session.chat_id for entry in rows))
        for entry in rows:
            offset += 1
            if walk is not None:
                walk['consumed'] = offset - start
            last = short and offset == end
            offered = _offered(authority, actor, store, entry.session, entry, own_profile, rule, seen, judge,
                               platforms, live_facts=live_facts, readable=readable)
            if offered is not None:
                yield *offered, offset, last
        if short:
            return


def _asked_candidates(authority, actor, store, session_ids, rule=None, *, own_profile=None):
    """The rows named by *session_ids* the picker offers, as ``_stored_candidates`` yields them, found by id.
    Their storage offset says nothing (``0``) and the last one ends the listing."""
    own_profile = _own_profile(store) if own_profile is None else own_profile
    rule = owner_rule() if rule is None else rule
    seen = set()
    rows = [row for sid in dict.fromkeys(session_ids) if (row := store.sessions.get(sid, compact=True)) is not None]
    live_facts = _live_facts(authority, store, (row.chat_id for row in rows))
    for row in rows:
        offered = _offered(authority, actor, store, row, None, own_profile, rule, seen, live_facts=live_facts)
        if offered is not None:
            yield *offered, 0, False


def _live_facts(authority, store, owners):
    from gateway.session_live_listing import _store_facts
    ids = list(dict.fromkeys(owner for owner in owners if owner and owner in authority.sessions))
    return _store_facts(store, ids) if ids else ({}, {})


def _offered(authority, actor, store, row, entry, own_profile, rule, seen, judge=None, platforms=None, *, live_facts, readable=None):
    """``(picker row, (first row, current segment, listed row))`` when the picker offers *row*, else None.
    *entry* is the row's listing entry; None for a row looked up by id, whose picker fields are then read.
    *judge*: the batch's ``(listing marks, verdict memo, read check, owner rule, receipts)``, for ``_judged_closed``.
    *platforms*: the listing's ``{label: messaging label?}`` memo."""
    from gateway.session_local_migration import legacy_row
    local = row.source in _LOCAL_SOURCES or client_history_row(legacy_row(row), rule)
    if not local:
        messaging = None if platforms is None else platforms.get(row.source)
        if messaging is None:
            messaging = _messaging_platform(row.source) is not None
            if platforms is not None:
                platforms[row.source] = messaging
        if not messaging:
            store.page_safe = False
            return None  # neither a local nor a messaging label (acp, unknown, ...): nothing this picker resumes
    if local and judge is not None:
        closed = _judged_closed(authority, actor, store, row, judge, live_facts)
        if closed is not _SLOW:
            # *row* is its own tip and owner: the closed branch below, from the batch's reads.
            if closed:
                closed = {'id': row.session_id, 'session_id': row.session_id, 'resolved_id': row.session_id,
                          'title': row.title or '', 'source': row.source, 'started_at': row.started_at,
                          'message_count': row.message_count, 'model': row.model, 'running': False}
                if closed['id'] in seen:
                    return None
                seen.add(closed['id'])
                return closed, (closed['id'], row.session_id, entry)
            # Not ``legacy_readable``: a row that is its own owner has a ``chat_id``, which no legacy row has.
            return None
    root_id = getattr(entry, 'lineage_root_id', None)
    simple_legacy = (local and root_id is None and row.end_reason != 'compression'
                     and not row.chat_id and row.source != 'cron')
    if root_id is None and row.end_reason != 'compression':
        # Its own tip (``lineage.tip`` follows only compression-ended parents), and not a projected root: the row
        # as the listing (or the lookup) read it is what reading it again by id would answer.
        sid, tip = row.session_id, row
    else:
        sid = store.lineage.tip(row.session_id)
        tip = store.sessions.get(sid, compact=True)
        if tip is None:
            store.page_safe = False
            return None
    if not local:
        store.page_safe = False
        # A messaging conversation, under its lineage root (the cold mount; the listing
        # projects a compressed lineage onto its tip): this profile's rows the mount opens.
        root = root_id or row.session_id
        if (row.profile_name in (None, '', own_profile) and mountable(authority, root)
                and root not in seen):
            seen.add(root)
            return _picker_row(root, row, tip, root), (root, sid, entry)
        return None
    live = authority.sessions.get(tip.chat_id) if tip.chat_id else None
    closed = _closed_local_session(authority, actor, row, tip, live_facts)
    if store.page_safe and not simple_legacy:
        owner = tip.chat_id
        if (not owner or sid != row.session_id or tip.end_reason == 'compression'
                or owner != row.chat_id or store.initial_live.get(owner) is not live
                or authority.sessions.get(owner) is not live):
            store.page_safe = False
        elif live is not None:
            store.mounted[owner] = closed is not None
        else:
            store.examined.add(owner)
            store.recheck[owner] = closed is not None
    if closed is not None:
        if closed['id'] in seen:
            return None
        seen.add(closed['id'])
        return closed, (closed['id'], sid, entry)
    if not legacy_readable(authority, actor, sid, row=tip, own_profile=own_profile, rule=rule,
                           readable=readable if tip is row and not row.chat_id else None):
        return None
    return _picker_row(row.session_id, row, tip, sid), (root_id or row.session_id, sid, entry)


class _WalkHints:
    """How many listed rows each asker's last first page of each listing walked (``_stored_page``)."""

    MAX = 256

    def __init__(self):
        self._lock = threading.Lock()
        self._held = collections.OrderedDict()

    def get(self, key, default=0):
        with self._lock:
            return self._held.get(key, default)

    def put(self, key, rows):
        with self._lock:
            self._held[key] = rows
            self._held.move_to_end(key)
            while len(self._held) > self.MAX:
                self._held.popitem(last=False)


def _walk_hints(authority):
    with _memo_lock:
        return authority.__dict__.setdefault('_stored_listing_walks', _WalkHints())


@dataclass
class _Page:
    generation: object
    revision: tuple
    mask: tuple
    examined: frozenset
    mounted: dict
    recheck: dict
    cron: dict
    encoded: str | bytes
    clean: str | bytes
    size: int
    fragments: dict | None = None

    def jobs_match(self, store):
        if not self.cron:
            return True
        jobs = store.sessions.cron_run_jobs(list(self.cron))
        return all(jobs.get(sid) == job for sid, job in self.cron.items())

    def frame_text(self):
        if isinstance(self.clean, bytes):
            from tui_gateway.frame_encode import CleanText
            return CleanText(self.clean.decode('utf-8'))
        return self.clean

    def result(self):
        from gateway.session_poll_cache import _decode
        note_page_hit(True)
        return _decode(self.encoded, self.frame_text())


class _PageCache:
    """Encoded stored pages with revalidated live verdicts and no dynamic audience.

    ``listing_lock`` covers lookup, SQL validation and publication; a generation sampled before the page's
    first SQLite read cannot match a later request if that read overlapped a commit.
    """

    byte_limit = 16 * 1024 * 1024

    def __init__(self):
        self.listing_lock = threading.Lock()
        self._held = collections.OrderedDict()
        self._size = 0

    def clear(self):
        self._held.clear()
        self._size = 0

    def mask(self, key):
        page = self._held.get(key)
        return page.mask if page is not None else ()

    def get(self, key, generation, live, revision=None):
        page = self._held.get(key)
        if page is None:
            return None
        if page.examined.intersection(live):
            note_page_hit(False, 'visibility')
            return None
        if revision is None and page.generation != generation:
            return None
        if revision is not None and page.revision != revision:
            note_page_hit(False, 'revision')
            return None
        self._held.move_to_end(key)
        return page

    def encode(self, key, page, retain_fragments):
        from gateway.session_poll_cache import _encode
        return (*_encode(page, True), None)

    def put(self, key, generation, revision, reads, page, *, retain_fragments=True):
        encoded, clean, size, fragments = self.encode(key, page, retain_fragments)
        examined, mounted = frozenset(reads.examined), reads.mounted
        size += sys.getsizeof(reads.recheck) + sys.getsizeof(reads.mask)
        if reads.mask:
            size += sys.getsizeof(reads.mask[0])
        size += sys.getsizeof(examined) + sum(sys.getsizeof(sid) for sid in examined)
        size += sys.getsizeof(mounted) + sum(sys.getsizeof(sid) for sid in mounted)
        cron = {row['session_id']: row.get('cron_job_id') for row in page['sessions']
                if row['source'] == 'cron' and 'preview' in row}
        size += sys.getsizeof(cron) + sum(sys.getsizeof(sid) + sys.getsizeof(job) for sid, job in cron.items())
        if old := self._held.pop(key, None):
            self._size -= old.size
        saved = _Page(generation, revision, reads.mask, examined, mounted, reads.recheck, cron, encoded, clean, size, fragments)
        self._held[key] = saved
        self._size += size
        while len(self._held) > 128 or self._size > self.byte_limit:
            _, old = self._held.popitem(last=False)
            self._size -= old.size
        if key not in self._held:
            note_page_hit(False, 'capacity')
        return saved


def _page_cache(authority):
    cache = getattr(authority, '_stored_picker_pages', None)
    if cache is None:
        with _memo_lock:
            cache = authority.__dict__.setdefault('_stored_picker_pages', _PageCache())
    return cache


class _ReadCache:
    """Bounded pure reads for exact query/row arguments, fenced by their own store dependencies."""

    def __init__(self):
        self._lock = threading.Lock()
        self._held = collections.OrderedDict()
        self._rows = 0

    def get(self, key, revision):
        with self._lock:
            found = self._held.get(key)
            if found is not None and found[0] == revision:
                self._held.move_to_end(key)
                return found[1]
        return None

    def put_all(self, found):
        with self._lock:
            for key, (revision, value) in found.items():
                size = sum(map(len, key[1])) if key[0] != 'list_sessions' else len(value)
                if previous := self._held.pop(key, None):
                    self._rows -= previous[2]
                self._held[key] = (revision, value, size)
                self._rows += size
                self._held.move_to_end(key)
            while len(self._held) > 128 or self._rows > 16384:
                _, removed = self._held.popitem(last=False)
                self._rows -= removed[2]


def _read_cache(authority):
    with _memo_lock:
        return authority.__dict__.setdefault('_stored_listing_reads', _ReadCache())


class _CachedReads:
    """One page snapshot's pure reads; never memoize the actor's authorization or liveness."""

    def __init__(self, store, cache, incarnation, live, route_scope):
        self._store, self._cache, self._incarnation, self._found = store, cache, incarnation, {}
        self._rank = None
        self.initial_live = live
        self.full_rows = False
        self.route_scope = route_scope
        self.examined = set()
        self.mounted = {}
        self.recheck = {}
        self.omitted = []
        self.mask = ()
        self.page_safe = live is not None
        self.sessions = _CachedRepo(self, store.sessions, ('list_sessions', 'picker_session_facts'))
        self.bindings = _CachedRepo(self, store.bindings, ('listing_marks',))

    def __getattr__(self, name):
        return getattr(self._store, name)


    def page_revision(self, query, mask):
        if self._incarnation is None:
            return None
        if mask:
            omitted, boundary = mask
            token = self._store.sessions.stored_picker_revision(query, omitted=omitted, boundary=boundary)
        else:
            token = self.ranking_revision(query)
        return (self._incarnation, token) if token is not None else None

    def ranking_revision(self, query):
        if self._rank is None:
            token = getattr(self._store.sessions, 'stored_picker_revision', None)
            self._rank = (token(query) if self._incarnation is not None and token is not None else None,)
        return self._rank[0]

    def read(self, name, args, kwargs, call):
        if self._incarnation is None:
            return call()
        if name == 'list_sessions':
            revision = self.ranking_revision(args[0])
        elif name == 'picker_session_facts':
            token = getattr(self._store.sessions, 'picker_facts_revision', None)
            revision = token(tuple(itertools.chain.from_iterable(args))) if token is not None else None
        else:
            revision = self._rank[0] if self._rank is not None else None
        if revision is None:
            return call()
        key = (name, _frozen(args), tuple(sorted((k, _frozen(v)) for k, v in kwargs.items())))
        revision = self._incarnation, revision
        held = self._found.get(key)
        if held is not None:
            return held[1]
        found = self._cache.get(key, revision)
        if found is None:
            found = call()
            self._found[key] = (revision, found)
        return found

    def keep(self):
        if self._found:
            self._cache.put_all(self._found)


def _frozen(value):
    if isinstance(value, (list, tuple)):
        return tuple(_frozen(item) for item in value)
    return value


class _CachedRepo:
    def __init__(self, reads, repo, cached):
        self._reads, self._repo, self._cached = reads, repo, frozenset(cached)

    def __getattr__(self, name):
        method = getattr(self._repo, name)
        if name not in self._cached:
            return method

        def cached(*args, **kwargs):
            return self._reads.read(name, args, kwargs, lambda: method(*args, **kwargs))
        return cached


class _Verdicts:
    """Closed-row verdicts (``_stored_closed``) keyed by everything they read; least recently used go first."""

    def __init__(self):
        self._lock = threading.Lock()
        self._held = collections.OrderedDict()

    def get(self, key):
        with self._lock:
            verdict = self._held.get(key)
            if verdict is not None:
                self._held.move_to_end(key)
            return verdict

    def put(self, key, verdict):
        with self._lock:
            self._held[key] = verdict
            self._held.move_to_end(key)
            while len(self._held) > _VERDICTS_MAX:
                self._held.popitem(last=False)


_memo_lock = threading.Lock()


def _verdict_memo(authority):
    with _memo_lock:
        memo = authority.__dict__.get('_stored_listing_verdicts')
        if memo is None:
            memo = authority.__dict__['_stored_listing_verdicts'] = _Verdicts()
            _import_carried(memo, authority.profile_id)
        return memo


# ── Verdicts carried to the next gateway ─────────────────────────────────────────────────────────────────────
# A verdict is keyed by everything it read (``_judged_closed``), so it holds in any process. A restarting gateway
# writes its verdicts when it releases the profile (``export_listing_memo``); the next one reads them when it
# first judges a row. Without them the hub's first listing after a takeover judged every row again (about 1.3 CPU s
# on a busy profile, the takeover's peak).
_CARRY_VERSION = 1


def _carried_path():
    from hermes_constants import get_hermes_home
    return get_hermes_home() / 'cache' / 'listing-verdicts.json'


def _encode(value):
    from persistence.authority.vocabulary import OwnerRule
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, tuple):
        return {'t': [_encode(v) for v in value]}
    if isinstance(value, frozenset):
        return {'f': sorted((_encode(v) for v in value), key=repr)}
    if isinstance(value, OwnerRule):
        return {'r': [value.host_subject, sorted(value.login_providers), sorted(value.messaging_labels)]}
    raise TypeError(type(value).__name__)


def _decode(value):
    from persistence.authority.vocabulary import OwnerRule
    if isinstance(value, dict):
        if 't' in value:
            return tuple(_decode(v) for v in value['t'])
        if 'f' in value:
            return frozenset(_decode(v) for v in value['f'])
        if 'r' in value:
            subject, logins, labels = value['r']
            return OwnerRule(host_subject=subject, login_providers=frozenset(logins), messaging_labels=frozenset(labels))
        raise ValueError('unknown tag')
    if isinstance(value, list):
        raise ValueError('bare list')
    return value


def export_listing_memo(authorities) -> int:
    """Write the verdicts of *authorities* for the gateway that takes the profile over; returns how many."""
    rows = []
    for authority in authorities:
        memo = authority.__dict__.get('_stored_listing_verdicts')
        if memo is None:
            continue
        with memo._lock:
            held = list(memo._held.items())
        for key, verdict in held:
            try:
                rows.append([_encode(key), bool(verdict)])
            except TypeError:
                continue
    if not rows:
        return 0
    path = _carried_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps({'version': _CARRY_VERSION, 'verdicts': rows[-_VERDICTS_MAX:]}), encoding='utf-8')
    os.replace(tmp, path)
    return len(rows)


def _import_carried(memo, profile_id) -> int:
    """Take the carried verdicts of *profile_id* (the first part of every key) into *memo*."""
    try:
        data = json.loads(_carried_path().read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return 0
    if not isinstance(data, dict) or data.get('version') != _CARRY_VERSION:
        return 0
    count = 0
    for item in data.get('verdicts') or ():
        try:
            key, verdict = item
            key = _decode(key)
            if key[0] != profile_id:
                continue
            memo.put(key, bool(verdict))
            count += 1
        except (TypeError, ValueError, KeyError, IndexError):
            continue
    return count


class _ListingReceipts:
    """Fetch only the next slice of unmounted owners, and only on a cold verdict."""

    def __init__(self, store, marks, check, rows):
        self.load = getattr(store.bindings, 'listing_receipts', None) if check.pinned else None
        self.rows, self.marks, self.check = rows, marks, check
        self.positions = None
        self.current = {}
        self.end = 0

    def get(self, sid):
        if self.load is None or sid not in self.marks.receipts or not self.check():
            return None
        if self.positions is None:
            self.ids = [item.session.session_id for item in self.rows if item.session.session_id in self.marks.receipts
                        and item.session.session_id not in self.marks.stepped and item.session.session_id not in self.marks.trashed]
            self.positions = {key: i for i, key in enumerate(self.ids)}
        start = self.positions[sid]
        if start >= self.end:
            self.end = start + 128
            self.current = self.load(self.ids[start:self.end])
        return self.current.get(sid)


def _judged_closed(authority, actor, store, row, judge, live_facts):
    """Whether ``_stored_closed`` offers *row*'s chat, or ``_SLOW`` when the batch's reads cannot say.

    Mounted chats are rechecked on each read. For an unmounted chat that is its own tip and owner and not trashed,
    the verdict reads only its receipt and legacy binding, this row's route columns and its pending admissions,
    which the batch read at once (``bindings.listing_marks``). A verdict is kept under all of them and the asker,
    once ``_stored_closed`` judged it in the page's read generation; any change to one is a new key."""
    marks, memo, check, rule, receipts = judge
    sid = row.session_id
    if row.chat_id != sid or sid in marks.stepped or sid in marks.trashed:
        return _SLOW
    live = authority.sessions.get(sid)
    if live is not None:
        if not store.page_safe or row.end_reason == 'compression':
            return _SLOW
        offered = _closed_local_session(authority, actor, row, row, live_facts) is not None
        store.mounted[sid] = offered
        if not offered and row.source in _LOCAL_SOURCES:
            store.omitted.append(sid)
        return offered
    if store.page_safe:
        store.examined.add(sid)
        if sid in store.initial_live or row.end_reason == 'compression':
            store.page_safe = False
    route_scope = getattr(store, 'route_scope', None)
    key = (actor.profile_id, actor.subject, frozenset(actor.capabilities), rule, sid, row.session_key, row.user_id,
           marks.receipts.get(sid), marks.legacy.get(sid), sid in marks.pending,
           _route_scope(authority) if route_scope is None else route_scope)
    verdict = memo.get(key)
    if verdict is None:
        binding = receipts.get(sid)
        if binding is not None:
            verdict = _stored_closed(authority, actor, sid, (binding, row), sid in marks.pending)
        else:
            verdict = _stored_closed(authority, actor, sid) if sid in marks.receipts else False
        if verdict is None:
            store.page_safe = False
            return False
        if (binding is not None or _judged_by_its_marks(store, sid, sid in marks.receipts)) and check():
            memo.put(key, verdict)
        else:
            store.page_safe = False
    return verdict


def _judged_by_its_marks(store, sid, has_receipt):
    """Whether *sid*'s closed verdict read nothing the marks miss: its receipt targets *sid* itself with no
    earlier segment (else the lineage's other rows were read too)."""
    if not has_receipt:
        return True
    try:
        receipt = store.bindings.receipt(sid)
    except AuthorityRefusal:
        return True  # an undecodable receipt is refused before any other read
    return (receipt.entry or {}).get('session_id') == sid and tuple(receipt.lineage) == (sid,)


def _live_closed(authority, actor, owner, live, live_facts):
    from gateway.session_live_listing import _execution_state, _masked_pending, _readable
    from gateway.session_local_close import closed_idle_unviewed
    rows, pending = live_facts
    if owner not in rows:
        rows, pending = _live_facts(authority, authority_persistence(authority), [owner])
    if owner not in rows or not _readable(authority, actor, owner) or authority.sessions.get(owner) is not live:
        return False
    state = _execution_state(_masked_pending(live, pending.get(owner, ())))
    return closed_idle_unviewed(live, state, rows[owner].target_ended_at)


def _closed_local_session(authority, actor, row, tip, live_facts):
    """A canonical local session (created here, or adopted from main) its last viewer closed: main's
    picker listed it as resumable. None for anything else, including a session another principal owns."""
    owner = tip.chat_id
    live = authority.sessions.get(owner) if owner else None
    if live is None:
        if not owner or not _stored_closed(authority, actor, owner):
            return None
    elif not _live_closed(authority, actor, owner, live, live_facts):
        return None
    return {'id': owner, 'session_id': owner, 'resolved_id': owner, 'title': tip.title or row.title or '',
            'source': tip.source, 'started_at': row.started_at,
            'message_count': row.message_count, 'model': tip.model, 'running': False}


def _stored_closed(authority, actor, owner, listed=None, pending=False):
    """Boot leaves an ended session unrestored and a listing never restores one (a worker thread): judge
    its stored receipt as ``authorize`` and ``closed_and_unviewed`` would after a restore. No viewer.
    A row that is open but not in memory is offered too: a chat reopened by a later touch and then
    retired idle (``gateway/session_retirement.py``) keeps ``ended_at`` NULL, and neither feed would
    list it. Boot restores open rows, so only a retired or refused one gets here.
    The stored receipt is judged by the checks a restore runs on it (``restorable_receipt``); the
    restore's live route check (another session on its route) stays the restore's. None is an unreadable
    receipt, rather than a proven denial a later listing can reuse."""
    from gateway.session_local_recovery import restorable_receipt
    if actor.profile_id != authority.profile_id or 'session:read' not in actor.capabilities:
        return False
    store = authority_persistence(authority)
    try:
        if listed is not None:
            receipt, entry = restorable_receipt(authority, owner, listed)
            return (same_owner(receipt['principal_id'], actor.subject) or 'session:operator' in actor.capabilities) and not pending
        receipt, entry = restorable_receipt(authority, owner)
        row = store.sessions.get(entry.session_id, compact=True)
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    return ((same_owner(receipt['principal_id'], actor.subject) or 'session:operator' in actor.capabilities)
            and row is not None and not store.admissions.list(session_id=owner))

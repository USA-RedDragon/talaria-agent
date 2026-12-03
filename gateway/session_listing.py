"""Read-only native picker history; enumeration never adopts a transcript."""
import base64
import binascii
import hashlib
import itertools
import json
import time

from persistence.core.errors import AuthorityRefusal
from session_rules.legacy_local import client_history_row, validate_legacy_row

from gateway.owner_identity import same_owner
from gateway.rpc_latency import note_stage
from gateway.session_persistence import authority_persistence, owner_rule
from gateway.session_route_recovery import _messaging_platform, mountable

# Local labels (a cron run is a canonical local session whose last viewer is its own fire).
_LOCAL_SOURCES = ('cli', 'tui', 'gui', 'desktop', 'local', 'cron')
_CURSOR_TAG = 'l1'
_CURSOR_MAX_CHARS = 1024
_QUERY_MAX_CHARS = 200
_BATCH = 200
MAX_SESSION_IDS = 100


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


def _picker_row(row_id, row, tip, sid):
    return {'id': row_id, 'session_id': sid, 'resolved_id': sid, 'title': row.title or '',
            'source': tip.source, 'started_at': row.started_at,
            'message_count': row.message_count, 'model': tip.model, 'running': False}


def _own_profile(store):
    from persistence_assembly import store_owner_name
    return store_owner_name(store.scope.profile_dir) or 'default'


def _native_reader(authority, actor):
    """The native transport old local rows are offered to: the one that may resume (adopt) them."""
    return (getattr(authority, '_native_legacy_transports', {}).get(actor.transport_id) == actor
            and {'session:read', 'session:create'} <= actor.capabilities)


def legacy_readable(authority, actor, sid):
    """Whether this picker lists old local row *sid* (unadopted: no receipt, no route) to *actor*, so a
    read of it may show it without adopting it (``gateway/session_stored_reads.py``)."""
    from gateway.session_local_migration import legacy_row
    store = authority_persistence(authority)
    row = store.sessions.get(sid, compact=True)
    if actor.profile_id != authority.profile_id or row is None or not _native_reader(authority, actor):
        return False
    rule = owner_rule()
    try:
        validate_legacy_row(_own_profile(store), legacy_row(row), subject=actor.subject, rule=rule)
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
                           query=None, cursor=None, audience=None, session_ids=None):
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
    binding = (workspace, query, include_hidden) if audience is None else (workspace, query, include_hidden, audience)
    offset = _decode_cursor(cursor, binding) if cursor is not None else 0
    if not _native_reader(authority, actor):
        if audience is not None:
            visible_to(audience, [])  # an audience no hook judges is refused on every path
        return {'sessions': [], 'scope': 'stored', 'next_cursor': None}
    store = authority_persistence(authority)
    if session_ids is not None:
        candidates = _asked_candidates(authority, actor, store, session_ids)
    else:
        candidates = _stored_candidates(authority, actor, store, offset, include_hidden, workspace, query)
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
    fill_started = time.perf_counter()
    note_stage('scan', fill_started - scan_started)
    if picker and sessions:
        from gateway.session_picker_fields import fill_picker_fields
        fill_picker_fields(store, [(row, *source) for row, source in zip(sessions, sources)])
    note_stage('fill', time.perf_counter() - fill_started)
    return {'sessions': sessions, 'scope': 'stored',
            'next_cursor': None if offset is None else _encode_cursor(offset, binding)}


def _stored_candidates(authority, actor, store, offset, include_hidden, workspace, query):
    """Each stored row the picker may list, newest first, from storage *offset*, as
    ``(row, (first row, current segment, listed row), offset after it, last row of the listing)``."""
    from persistence.conversation.sessions import SessionOrder, SessionQuery, SessionWindow
    own_profile = _own_profile(store)
    rule = owner_rule()
    listing = SessionQuery(exclude_sources=_excluded_sources(), order=SessionOrder.LAST_ACTIVE,
                           include_hidden=include_hidden, workspace_key=workspace, search_text=query)
    seen = set()
    while True:
        rows = store.sessions.list_sessions(listing, SessionWindow(limit=_BATCH, offset=offset), compact_rows=True)
        end = offset + len(rows)
        short = len(rows) < _BATCH
        for entry in rows:
            offset += 1
            last = short and offset == end
            offered = _offered(authority, actor, store, entry.session, entry, own_profile, rule, seen)
            if offered is not None:
                yield *offered, offset, last
        if short:
            return


def _asked_candidates(authority, actor, store, session_ids):
    """The rows named by *session_ids* the picker offers, as ``_stored_candidates`` yields them, found by id.
    Their storage offset says nothing (``0``) and the last one ends the listing."""
    own_profile = _own_profile(store)
    rule = owner_rule()
    seen = set()
    for sid in dict.fromkeys(session_ids):
        row = store.sessions.get(sid, compact=True)
        if row is None:
            continue
        offered = _offered(authority, actor, store, row, None, own_profile, rule, seen)
        if offered is not None:
            yield *offered, 0, False


def _offered(authority, actor, store, row, entry, own_profile, rule, seen):
    """``(picker row, (first row, current segment, listed row))`` when the picker offers *row*, else None.
    *entry* is the row's listing entry; None for a row looked up by id, whose picker fields are then read."""
    from gateway.session_local_migration import legacy_row
    local = row.source in _LOCAL_SOURCES or client_history_row(legacy_row(row), rule)
    if not local and _messaging_platform(row.source) is None:
        return None  # neither a local nor a messaging label (acp, unknown, ...): nothing this picker resumes
    sid = store.lineage.tip(row.session_id)
    tip = store.sessions.get(sid, compact=True)
    if tip is None:
        return None
    root_id = getattr(entry, 'lineage_root_id', None)
    if not local:
        # A messaging conversation, under its lineage root (the cold mount; the listing
        # projects a compressed lineage onto its tip): this profile's rows the mount opens.
        root = root_id or row.session_id
        if (row.profile_name in (None, '', own_profile) and mountable(authority, root)
                and root not in seen):
            seen.add(root)
            return _picker_row(root, row, tip, root), (root, sid, entry)
        return None
    closed = _closed_local_session(authority, actor, row, tip)
    if closed is not None:
        if closed['id'] in seen:
            return None
        seen.add(closed['id'])
        return closed, (closed['id'], sid, entry)
    if not legacy_readable(authority, actor, sid):
        return None
    return _picker_row(row.session_id, row, tip, sid), (root_id or row.session_id, sid, entry)


def _closed_local_session(authority, actor, row, tip):
    """A canonical local session (created here, or adopted from main) its last viewer closed: main's
    picker listed it as resumable. None for anything else, including a session another principal owns."""
    from gateway.session_contract import SessionRef
    from gateway.session_local_close import closed_and_unviewed
    owner = tip.chat_id
    live = authority.sessions.get(owner) if owner else None
    if live is None:
        if not owner or not _stored_closed(authority, actor, owner):
            return None
    else:
        try:
            handle = authority._handle(SessionRef(authority.profile_id, owner))
            authority.authorize(actor, handle.ref, 'session:read')
        except AuthorityRefusal:
            return None
        if not closed_and_unviewed(authority, owner, handle):
            return None
    return {'id': owner, 'session_id': owner, 'resolved_id': owner, 'title': tip.title or row.title or '',
            'source': tip.source, 'started_at': row.started_at,
            'message_count': row.message_count, 'model': tip.model, 'running': False}


def _stored_closed(authority, actor, owner):
    """Boot leaves an ended session unrestored and a listing never restores one (a worker thread): judge
    its stored receipt as ``authorize`` and ``closed_and_unviewed`` would after a restore. No viewer.
    A row that is open but not in memory is offered too: a chat reopened by a later touch and then
    retired idle (``gateway/session_retirement.py``) keeps ``ended_at`` NULL, and neither feed would
    list it. Boot restores open rows, so only a retired or refused one gets here.
    The stored receipt is judged by the checks a restore runs on it (``restorable_receipt``); the
    restore's live route check (another session on its route) stays the restore's."""
    from gateway.session_local_recovery import restorable_receipt
    if actor.profile_id != authority.profile_id or 'session:read' not in actor.capabilities:
        return False
    store = authority_persistence(authority)
    try:
        receipt, entry = restorable_receipt(authority, owner)
        row = store.sessions.get(entry.session_id, compact=True)
    except (KeyError, TypeError, ValueError, AttributeError):
        return False
    return ((same_owner(receipt['principal_id'], actor.subject) or 'session:operator' in actor.capabilities)
            and row is not None and not store.admissions.list(session_id=owner))

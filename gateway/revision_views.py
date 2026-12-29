"""Connection-local subscriptions to proven stored picker pages."""
import asyncio
from collections import Counter
from dataclasses import dataclass, field
import json
import sqlite3
import sys
import threading
import weakref

from persistence.commit_hints import CommitHints
from persistence.core.errors import STORE_FAILURES, AuthorityRefusal

from agent.phase_cpu import phase, phase_function
from gateway import session_listing as listing
from gateway.revision_view_metrics import SHADOW_PHASE, VIEW_PHASE, WORKER_PHASE, note
from gateway.rpc_latency import note_page_hit
from gateway.session_poll_cache import _with_frame

_VIEW_FAILURES = (OSError, AuthorityRefusal, sqlite3.Error, *STORE_FAILURES)


def _mismatch(baseline, clean):
    try:
        actual = json.loads(clean)
        expected_ids = [row['session_id'] for row in baseline['sessions']]
        actual_ids = [row['session_id'] for row in actual['sessions']]
        if not all(isinstance(sid, str) for sid in actual_ids):
            return 'fallback_uncertain'
    except (TypeError, ValueError, KeyError):
        return 'fallback_uncertain'
    if Counter(expected_ids) != Counter(actual_ids):
        return 'membership'
    if expected_ids != actual_ids:
        return 'order'
    return 'field'


class _AuthorityFeed:
    def __init__(self, path):
        self.hints = CommitHints([path])
        self.revision = object()

    def poll(self):
        if self.hints.take():
            self.revision = object()
        return self.revision


@dataclass(frozen=True)
class _Scope:
    actor: object
    adoption: object
    rule: object
    profile: str
    route: tuple
    display: tuple
    writer: object
    schema: tuple
    generation: tuple = field(compare=False)


@dataclass(frozen=True)
class Rendered:
    scope: _Scope
    generation: tuple
    page: listing._Page
    fresh: dict | None = None


class _ViewCache(listing._PageCache):
    byte_limit = 4 * 1024 * 1024
    reused_rows = 0

    def encode(self, key, page, retain_fragments):
        from gateway.session_poll_cache import _encode
        if not retain_fragments or len(page['sessions']) > 512:
            encoded, clean, size, fragments = super().encode(key, page, retain_fragments)
            if encoded is clean and size > self.byte_limit and not clean.isascii():
                packed = clean.encode('utf-8')
                if sys.getsizeof(packed) < size:
                    return packed, packed, sys.getsizeof(packed), None
            return encoded, clean, size, fragments
        prior = self._held.get(key)
        previous = prior.fragments if prior is not None and prior.fragments else {}
        fragments, rows = {}, []
        for row in page['sessions']:
            if any(type(value) not in (str, bool, int, float, type(None)) for value in row.values()):
                return super().encode(key, page, retain_fragments)
            signature = repr(row)
            text = previous.get(signature)
            if text is None:
                text = json.dumps(row, ensure_ascii=False)
            else:
                self.reused_rows += 1
            fragments[signature] = text
            rows.append(text)
        encoded, clean, size = _encode(page, True, rows=', '.join(rows), row_field='sessions')
        size += sys.getsizeof(fragments) + sum(sys.getsizeof(k) + sys.getsizeof(v) for k, v in fragments.items())
        return encoded, clean, size, fragments


class RevisionViews:
    def __init__(self, mode):
        self.mode = mode
        self.cache = _ViewCache()
        self._lock = threading.Lock()
        self._scope = self._latest = self.feed = None
        self._streak = 0
        self.prepared = self.discarded = self.direct = 0
        self.hits = self.renders = self.mismatches = self.comparisons = 0

    def scope(self, authority, actor, store, rule, profile, route):
        from agent.redact_phone_policy import display_revision
        stamp = getattr(store.sessions, 'picker_view_stamp', None)
        proof = stamp() if stamp is not None else None
        if proof is None or proof[1][1:3] != (authority.epoch, authority.instance_id):
            return None
        if authority.retiring or authority.retired or not listing._native_reader(authority, actor):
            return None
        if self.feed is None:
            feed = getattr(authority, '_picker_feed', None)
            if feed is None:
                feed = authority.__dict__.setdefault('_picker_feed', _AuthorityFeed(proof[2]))
            self.feed = feed
        return _Scope(actor, authority.adoption_epoch, rule, profile, route, display_revision(), proof[0][0], proof[1], proof[0])

    def select(self, scope):
        if scope != self._scope:
            self.cache.clear()
            self._scope = scope
            self._latest = None
            self._streak = 0

    @phase_function(VIEW_PHASE)
    def peek(self, params):
        latest = self._latest
        if latest is not None:
            shape, hint, scope, generation, ref = latest
            if shape == params and self.feed.poll() is hint and (page := ref()) is not None:
                return Rendered(scope, generation, page)
        return None

    @property
    def churning(self):
        return self._streak >= 2

    def hit(self, page, scope):
        self._streak = 0
        note_page_hit(True)
        return Rendered(scope, page.generation, page)

    def render(self, result, page, scope):
        self.renders += 1
        if self.churning:
            self.direct += 1
        self._streak += 1
        return Rendered(scope, page.generation, page, result)

    def read(self, authority, actor, shape, *, wire, **params):
        with self._lock:
            self.prepared += 1
            if self.mode == 'shadow':
                return self._shadow_read(authority, actor, **params)
            with phase(VIEW_PHASE):
                result, reason = self._on_read(authority, actor, shape, wire, params)
            if result is None:
                result = listing.stored_picker_sessions(authority, actor, uncached=True, **params)
            if reason is not None:
                note('on', 'fallbacks', reason)
            return result

    @staticmethod
    def stored_skip(authority, actor, params):
        if params.get('audience') is not None:
            return 'audience'
        if params.get('session_ids') is not None:
            return 'targeted'
        if type(params.get('include_hidden', False)) is not bool:
            return 'include_hidden'
        if len(params.get('workspace') or '') > 4096:
            return 'workspace'
        if not listing._native_reader(authority, actor):
            return 'non_native'
        return None

    def read_unproven(self, read):
        if self.mode == 'on':
            with phase(WORKER_PHASE):
                return read()
        return read()

    def skipped(self, reason, *, stored=False):
        note(self.mode, 'fallbacks' if stored and self.mode == 'on' else 'skipped', reason)

    def served(self, reused):
        self.hits += reused
        note('on', 'served_hits' if reused else 'served_fresh')

    def _on_read(self, authority, actor, shape, wire, params):
        hint = self.feed.poll() if self.feed else None
        previous = self._latest
        self._latest = None
        if previous is not None and (previous[0] != shape or previous[1] is hint):
            self._streak = 0
        try:
            result = listing.stored_picker_sessions(authority, actor, view=self, **params)
            if not isinstance(result, Rendered):
                return result, 'fallback_uncertain'
            self._latest = (dict(shape), hint or self.feed.poll(), result.scope, result.generation,
                            weakref.ref(result.page))
            if wire:
                return result, None
            reason = self.invalid_reason(authority, actor, result)
            if reason is None:
                page = result.page.result() if result.fresh is None else result.fresh
                self.served(result.fresh is None)
                return page, None
        except _VIEW_FAILURES:
            self._latest = None
            reason = 'fallback_uncertain'
        self.discarded += 1
        return None, reason

    def _shadow_read(self, authority, actor, **params):
        with phase(SHADOW_PHASE):
            from agent.message_sanitization import _sanitize_surrogates
            from tui_gateway.transport import EncodedFrame
            from agent.redact_phone_policy import display_revision

            try:
                policy = display_revision()
            except _VIEW_FAILURES:
                policy = None
        revisions = []
        baseline = listing.stored_picker_sessions(authority, actor, sample_revision=revisions.append, **params)
        with phase(SHADOW_PHASE):
            reason = 'fallback_uncertain'
            detail = 'trial_failed'
            self.comparisons += 1
            try:
                trial = listing.stored_picker_sessions(authority, actor, view=self, **params)
                encoded = (baseline.text if type(baseline) is EncodedFrame
                           else _sanitize_surrogates(json.dumps(baseline, ensure_ascii=False)))
                if not isinstance(trial, Rendered):
                    clean = _sanitize_surrogates(json.dumps(trial, ensure_ascii=False))
                    cause = 'scope' if self._scope is None else 'page'
                    detail = cause + ('_equal' if clean == encoded else '_different')
                elif not revisions or policy is None:
                    detail = 'baseline_equal' if trial.page.frame_text() == encoded else 'baseline_different'
                else:
                    generation, rule = revisions[0]
                    clean = trial.page.frame_text()
                    if clean == encoded:
                        reason = None
                    elif trial.scope.rule != rule or trial.scope.display != policy or display_revision() != policy:
                        reason = 'policy_redaction'
                    elif (trial.generation != generation
                          or listing.authority_persistence(authority).sessions.read_generation() != generation):
                        reason = 'revision_race'
                    else:
                        reason = _mismatch(baseline, clean)
                        detail = 'malformed_different'
            except _VIEW_FAILURES:
                pass
            if reason is None:
                note('shadow', 'matches')
            else:
                self.mismatches += 1
                note('shadow', 'mismatches', reason, detail=detail if reason == 'fallback_uncertain' else None)
        return baseline

    def invalid_reason(self, authority, actor, rendered):
        store = listing.authority_persistence(authority)
        if not rendered.page.jobs_match(store):
            return 'revision_race'
        if not listing._page_visible(authority, actor, rendered.page):
            return 'policy_redaction'
        scope = self.scope(authority, actor, store, listing.owner_rule(), listing._own_profile(store),
                           listing._route_scope(authority))
        if scope is None:
            return 'fallback_uncertain'
        if scope.rule != rendered.scope.rule or scope.display != rendered.scope.display:
            return 'policy_redaction'
        if scope != rendered.scope:
            return 'authority_changed'
        if store.sessions.read_generation() != rendered.generation:
            return 'revision_race'
        return None


class PendingView(dict):
    def __init__(self, connection, rid, params, rendered):
        super().__init__(jsonrpc='2.0', id=rid, result=None)
        self.connection = self.router = connection
        self.params = params
        self.rendered = Rendered(rendered.scope, rendered.generation, rendered.page)
        self.reused = rendered.fresh is None

    def bind_route(self, router, profile):
        self.router = router
        self.params = {**self.params, 'profile': profile}

    def attached(self):
        conn = self.connection
        if 'profile' in self.params:
            if (self.router._sibling_for(self.params['profile']) or self.router) is not conn:
                return False
        scope = self.rendered.scope
        return (conn.actor == scope.actor and conn.authority.adoption_epoch is scope.adoption
                and listing._native_reader(conn.authority, conn.actor)
                and not (conn.authority.retired or conn.authority.retiring)
                and (conn.authority.epoch, conn.authority.instance_id) == scope.schema[1:3])

    @phase_function(VIEW_PHASE)
    def validate(self, views, authority, actor):
        self.text = self.rendered.page.frame_text()
        return views.invalid_reason(authority, actor, self.rendered)

    async def at_send(self):
        from gateway.session_authorities import async_owner_scope
        conn = self.connection
        views = conn.revision_views
        request = {'id': self['id'], 'method': 'session.list', 'params': self.params}
        candidate = self
        reason = 'authority_changed'
        for attempt in range(2):
            if views is None or views is not conn.revision_views:
                reason = 'authority_changed'
                break
            try:
                async with async_owner_scope(conn.authority):
                    reason = await asyncio.to_thread(candidate.validate, views, conn.authority, conn.actor)
                with phase(VIEW_PHASE):
                    if reason is None:
                        if views is conn.revision_views and candidate.attached():
                            views.served(candidate.reused)
                            if candidate.reused:
                                views._streak = 0
                            return {**self, 'result': _with_frame({}, candidate.text)}
                        reason = 'authority_changed'
            except _VIEW_FAILURES:
                reason = 'fallback_uncertain'
                break
            views.discarded += 1
            if not attempt:
                candidate = await self.router.dispatch(request, wire='refresh')
                if not isinstance(candidate, PendingView):
                    return candidate
        reply = await self.router.dispatch(request, wire='fallback')
        if 'result' in reply:
            note('on', 'fallbacks', reason)
        return reply

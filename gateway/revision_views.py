"""Connection-local subscriptions to proven stored picker pages."""
import asyncio
from dataclasses import dataclass
import json
import sqlite3
import sys
import threading
import weakref

from persistence.commit_hints import CommitHints
from persistence.core.errors import STORE_FAILURES, AuthorityRefusal

from gateway import session_listing as listing
from gateway.rpc_latency import note_page_hit
from gateway.session_poll_cache import _with_frame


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


@dataclass(frozen=True)
class Rendered:
    scope: _Scope
    generation: tuple
    page: listing._Page
    fresh: dict | None = None


class _ViewCache(listing._PageCache):
    byte_limit = 4 * 1024 * 1024
    reused_rows = 0

    def encode(self, key, page, retain):
        from gateway.session_poll_cache import _encode
        if not retain or len(page['sessions']) > 512:
            return super().encode(key, page, retain)
        prior = self._held.get(key)
        previous = prior.fragments if prior is not None and prior.fragments else {}
        fragments, rows = {}, []
        for row in page['sessions']:
            if any(type(value) not in (str, bool, int, float, type(None)) for value in row.values()):
                return super().encode(key, page, retain)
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
        return _Scope(actor, authority.adoption_epoch, rule, profile, route, display_revision(), proof[0][0], proof[1])

    def select(self, scope):
        if scope != self._scope:
            self.cache.clear()
            self._scope = scope
            self._latest = None
            self._streak = 0

    def peek(self, params):
        latest = self._latest
        if self.mode == 'on' and latest is not None:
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
        from agent.message_sanitization import _sanitize_surrogates
        with self._lock:
            self.prepared += 1
            if self.mode == 'on':
                hint = self.feed.poll() if self.feed else None
                previous = self._latest
                self._latest = None
                if previous is not None and (previous[0] != shape or previous[1] is hint):
                    self._streak = 0
                try:
                    result = listing.stored_picker_sessions(authority, actor, view=self, **params)
                    if not isinstance(result, Rendered):
                        return result
                    self._latest = (dict(shape), hint or self.feed.poll(), result.scope, result.generation,
                                    weakref.ref(result.page))
                    if wire:
                        return result
                    if self.valid(authority, actor, result):
                        self.hits += result.fresh is None
                        return result.page.result() if result.fresh is None else result.fresh
                except (OSError, AuthorityRefusal, sqlite3.Error, *STORE_FAILURES):
                    self._latest = None
                self.discarded += 1
                return listing.stored_picker_sessions(authority, actor, uncached=True, **params)
            baseline = listing.stored_picker_sessions(authority, actor, **params)
            try:
                trial = listing.stored_picker_sessions(authority, actor, view=self, **params)
                encoded = trial.page.clean if isinstance(trial, Rendered) else _sanitize_surrogates(json.dumps(trial, ensure_ascii=False))
                self.comparisons += 1
                self.mismatches += encoded != _sanitize_surrogates(json.dumps(baseline, ensure_ascii=False))
            except (OSError, AuthorityRefusal, sqlite3.Error, *STORE_FAILURES):
                self.mismatches += 1
            return baseline

    def valid(self, authority, actor, rendered):
        store = listing.authority_persistence(authority)
        if not rendered.page.jobs_match(store) or not listing._page_visible(authority, actor, rendered.page):
            return False
        scope = self.scope(authority, actor, store, listing.owner_rule(), listing._own_profile(store),
                           listing._route_scope(authority))
        return scope == rendered.scope and store.sessions.read_generation() == rendered.generation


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

    async def at_send(self):
        from gateway.session_authorities import async_owner_scope
        conn = self.connection
        views = conn.revision_views
        request = {'id': self['id'], 'method': 'session.list', 'params': self.params}
        candidate = self
        for attempt in range(2):
            if views is None or views is not conn.revision_views:
                break
            try:
                async with async_owner_scope(conn.authority):
                    valid = await asyncio.to_thread(views.valid, conn.authority, conn.actor, candidate.rendered)
                if valid and views is conn.revision_views and candidate.attached():
                    views.hits += candidate.reused
                    if candidate.reused:
                        views._streak = 0
                    return {**self, 'result': _with_frame({}, candidate.rendered.page.clean)}
            except (OSError, AuthorityRefusal, sqlite3.Error, *STORE_FAILURES):
                break
            views.discarded += 1
            if not attempt:
                candidate = await self.router.dispatch(request, wire='refresh')
                if not isinstance(candidate, PendingView):
                    return candidate
        return await self.router.dispatch(request, wire='fallback')

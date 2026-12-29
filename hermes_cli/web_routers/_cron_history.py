"""Bounded wire pages for gateway-owned cron history. Never retain an open reader."""

import hashlib
import json
import os
import threading
from functools import lru_cache
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path

from hermes_constants import get_hermes_home


@dataclass(frozen=True)
class Revision:
    scope: tuple
    ledger: tuple
    jobs: tuple | None


def execution_key(inflight, attempts):
    active = repr((inflight.get('id'), inflight.get('claimed_at'))) if inflight else None
    return hashlib.sha256(json.dumps((active, attempts)).encode()).digest()


@dataclass
class HistoryPage:
    valid: bool = True
    documents: list = field(default_factory=list)
    owner: tuple | None = None
    active: list = field(default_factory=list)
    revision: Revision | None = None
    uses_job: bool = False
    executions: bytes = b''
    body: bytes = b''

    def current(self, now):
        from cron.executions import _owner_is_live

        if any((now - last < 300) != active for last, active in self.active):
            return False
        if self.owner:
            pid, start, live = self.owner
            if _owner_is_live(pid, start) != live:
                return False
        try:
            for path, token in self.documents:
                with path.open('rb') as stream:
                    if file_stamp(os.fstat(stream.fileno())) != token:
                        return False
        except OSError:
            return False
        return True


def file_stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _stamp(path):
    try:
        return file_stamp(path.stat())
    except FileNotFoundError:
        return None


def revision(job, timezone):
    from cron import executions
    from persistence_assembly import cron_history_revision

    if os.name != 'posix' or not job or len(job) > 512 or '\0' in job or Path(job).name != job:
        return None
    home = get_hermes_home()
    try:
        ledger = executions.history_revision()
        if not ledger:
            return None
        state = cron_history_revision(home / 'state.db', job)
        if not state:
            return None
        scope = state, _stamp(home / 'config.yaml'), _stamp(home / 'cron' / 'output' / job), timezone, os.getenv('TZ')
        return Revision(scope, ledger, _stamp(home / 'cron' / 'jobs.json'))
    except Exception:
        return None


_pages = OrderedDict()
_lock = threading.Lock()


def lookup(key, stamp, now, check_executions, current_revision):
    with _lock:
        page = _pages.get(key)
        if not page or page.revision.scope != stamp.scope:
            return None
        if page.uses_job and page.revision.jobs != stamp.jobs:
            return None
        _pages.move_to_end(key)
    if not page.current(now):
        return None
    if page.revision.ledger != stamp.ledger:
        probe = HistoryPage()
        if check_executions(probe) != page.executions or not probe.valid or probe.owner != page.owner:
            return None
        if current_revision() != stamp:
            return None
        with _lock:
            if _pages.get(key) is page:
                _pages[key] = replace(page, revision=stamp)
    return page.body


def remember(key, page):
    with _lock:
        _pages[key] = page
        _pages.move_to_end(key)
        total = sum(len(entry.body) for entry in _pages.values())
        while len(_pages) > 128 or total > 16 * 1024 * 1024:
            total -= len(_pages.popitem(last=False)[1].body)


@lru_cache(maxsize=16)
def _owner_ids(home, stamp):
    from hermes_cli.web_server_cron import _cron_store_scope

    with _cron_store_scope(home) as jobs:
        ids = (jobs._coerce_job_text(row.get('id'), 'unknown') for row in jobs.load_jobs()[:4096])
        return frozenset(ref for ref in ids if len(ref) <= 512)


@lru_cache(maxsize=512)
def _matches(profile, home, job, stamp):
    from hermes_cli.web_server_cron import _call_cron_for_profile

    return job in _owner_ids(home, stamp) or _call_cron_for_profile(profile, 'has_job_ref', job)


def owner(job, profile):
    from hermes_cli.web_server_cron import _cron_profile_dicts, _cron_profile_home

    def candidates():
        if profile:
            yield profile
        for record in _cron_profile_dicts():
            if record.get('name'):
                yield record['name']

    for name in candidates():
        _, home = _cron_profile_home(name)
        path = home / 'cron' / 'jobs.json'
        try:
            with path.open('rb') as stream:
                stamp = file_stamp(os.fstat(stream.fileno()))
        except FileNotFoundError:
            continue
        except OSError:
            stamp = object()
        if os.name != 'posix' or len(job) > 512 or len(name) > 512:
            from hermes_cli.web_server_cron import _call_cron_for_profile

            matches = _call_cron_for_profile(name, 'has_job_ref', job)
        else:
            matches = _matches(name, home, job, stamp)
        if matches:
            return name, home
    return None, None

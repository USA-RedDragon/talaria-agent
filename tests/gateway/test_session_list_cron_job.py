"""A scheduled run's ``session.list`` row names its job (``cron_job_id``).

The hub folds the run chats of one job into one sidebar row. A run the scheduler fires under the
unified runtime keeps a runtime-minted ``local-<hash>`` id, so the id says nothing about the job;
the job is the one its scheduler admission (``cron:<job>:<execution>``) names. These admit fires
through the real producer, then build the picker rows as the listing does.
"""
import pytest

from cron import jobs
from tests.fakes.cron_owner import admit_fire, cron_owner
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session


def _rows(store, ids):
    from gateway.session_picker_fields import fill_picker_fields
    rows = [{'session_id': sid, 'id': sid, 'source': store.sessions.get(sid).source} for sid in ids]
    fill_picker_fields(store, [(row, row['session_id'], row['session_id'], None) for row in rows])
    return {row['session_id']: row for row in rows}


@pytest.mark.asyncio
async def test_runs_under_local_ids_and_legacy_ids_name_their_job(tmp_path, monkeypatch):
    authority = cron_owner(tmp_path / 'home', monkeypatch)
    store = authority.persistence
    alpha = jobs.create_job(prompt='alpha report', schedule='every 1h', deliver='local')['id']
    beta = jobs.create_job(prompt='beta report', schedule='every 1h', deliver='local')['id']
    legacy = seed_session(store, f'cron_{alpha}_20261011_120000', 'cron')
    alpha_run, _ = await admit_fire(authority, alpha)
    beta_run, _ = await admit_fire(authority, beta)
    chat = seed_session(store, 'local-' + 'ab' * 32, 'gui')
    assert alpha_run.startswith('local-') and len(alpha_run) == len('local-') + 64
    rows = _rows(store, [alpha_run, beta_run, legacy, chat])
    assert rows[alpha_run]['cron_job_id'] == alpha
    assert rows[beta_run]['cron_job_id'] == beta
    assert rows[legacy]['cron_job_id'] == alpha
    assert rows[chat].get('cron_job_id') is None


@pytest.mark.asyncio
async def test_a_cron_session_with_no_admission_names_no_job(tmp_path, monkeypatch):
    authority = cron_owner(tmp_path / 'home', monkeypatch)
    store = authority.persistence
    orphan = seed_session(store, 'local-' + 'cd' * 32, 'cron')
    assert _rows(store, [orphan])[orphan].get('cron_job_id') is None


@pytest.mark.asyncio
async def test_cron_run_jobs_answers_a_page_in_one_read(tmp_path, monkeypatch):
    authority = cron_owner(tmp_path / 'home', monkeypatch)
    store = authority.persistence
    job = jobs.create_job(prompt='report', schedule='every 1h', deliver='local')['id']
    runs = [(await admit_fire(authority, job))[0] for _ in range(3)]
    from contextlib import contextmanager
    holder = raw_holder(store)
    reads = []
    decoded = []
    original = holder._read_ctx

    @contextmanager
    def counting():
        reads.append(1)
        with original() as conn:
            conn.create_function('json_valid', 1, lambda value: decoded.append(value) or 1, deterministic=True)
            try:
                yield conn
            finally:
                conn.create_function('json_valid', 1, None)
    monkeypatch.setattr(holder, '_read_ctx', counting)
    assert store.sessions.cron_run_jobs(runs + ['nope']) == {sid: job for sid in runs}
    assert len(reads) == 1
    assert not decoded

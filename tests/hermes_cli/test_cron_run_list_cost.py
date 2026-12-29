import json
import os
import random
import sqlite3
import time
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from cron import executions, jobs
from hermes_cli import profiles
from hermes_cli.web_routers import cron as routes
from hermes_cli.web_routers.cron import _list_cron_job_runs_sync
from hermes_cli.web_server_cron import _cron_store_scope
from persistence.conversation.sessions import SessionWindow
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store import portability
from persistence_assembly import open_persistence_reader

_START = 1_798_329_600
_AGENT_RUNS = 1200
_SESSION_COUNT = 1800
_EXECUTION_COUNT = 20_000
_OTHER_JOBS = 34


def _sid(i):
    return f'local-{i:064x}'


def _fire(i):
    return f'fire-{i:05d}'


def _timestamp(i):
    return _START + i * 600


def _stamp(epoch):
    return datetime.fromtimestamp(epoch, UTC).isoformat()


def _seed_sessions(conn, job_id):
    conn.executemany(
        'INSERT INTO sessions(id, source, title, started_at, ended_at, message_count) '
        'VALUES (?, ?, ?, ?, ?, 1)',
        ((_sid(i), 'cron' if i < 1500 else 'gui', f'Session {i}', _timestamp(i),
          None if i == _AGENT_RUNS - 1 or i >= _SESSION_COUNT - 59 else _timestamp(i) + 40)
         for i in range(_SESSION_COUNT)),
    )
    conn.executemany(
        'INSERT INTO session_admissions(admission_id, request_id, principal_id, target_session_id, '
        'lineage_json, payload_json, payload_digest, intent, status) '
        "VALUES (?, ?, ?, ?, '{}', '{}', 'synthetic', 'queue', 'terminal')",
        ((f'admit-{i}', f'cron:{job_id}:{_fire(i)}' if i < _AGENT_RUNS
          else f'cron:{job_id}:other:{_fire(i)}' if i < 1500 else f'chat:{i}',
          'cron-owner' if i < 1500 else 'interactive', _sid(i)) for i in range(_SESSION_COUNT)),
    )
    conn.executemany(
        "INSERT INTO messages(session_id, role, content, timestamp) VALUES (?, 'user', ?, ?)",
        ((_sid(i), f'Run preview {i}', _timestamp(i) + 1) for i in range(_SESSION_COUNT)),
    )


@pytest.fixture
def history(tmp_path, monkeypatch):
    default = tmp_path / '.hermes'
    owner = default / 'profiles' / 'reporting'
    owner.mkdir(parents=True)
    for home in (default, owner):
        (home / 'config.yaml').write_text('model: test-model\n', encoding='utf-8')
    monkeypatch.setenv('HERMES_HOME', str(default))
    monkeypatch.setattr(profiles, '_get_default_hermes_home', lambda: default)
    monkeypatch.setattr(profiles, '_get_profiles_root', lambda: default / 'profiles')
    with _cron_store_scope(owner):
        report = jobs.create_job(name='Synthetic recurring report', prompt='Synthetic report', schedule='every 10m')
        job = report['id']
        jobs.save_jobs([report, *({**report, 'id': f'other-{i}', 'name': f'Other report {i}'}
                                  for i in range(_OTHER_JOBS))])
        with executions._transaction() as conn:
            conn.executemany(
                'INSERT INTO executions(id, job_id, source, process_id, pid, status, claimed_at, finished_at) '
                "VALUES (?, ?, 'test', 'synthetic', 0, 'completed', ?, ?)",
                ((_fire(i), job if i < _AGENT_RUNS else f'other-{i % _OTHER_JOBS}',
                  _stamp(_timestamp(i)), _stamp(_timestamp(i) + 40)) for i in range(_EXECUTION_COUNT)),
            )
    with StoreHolder(owner / 'state.db') as holder:
        holder._execute_write(lambda conn: _seed_sessions(conn, job))
    return owner, job


@pytest.mark.skipif(os.name != 'posix', reason='requires POSIX file revision stamps')
def test_history_reuses_only_unchanged_readable_output_previews(history, monkeypatch):
    from pathlib import Path

    owner, job = history
    output = owner / 'cron' / 'output' / job
    output.mkdir(parents=True, exist_ok=True)
    first = output / '2030-01-02_00-00-00.md'
    second = output / '2030-01-01_00-00-00.md'
    first.write_bytes(b'\xef\xbb\xbfhello\tworld\xff')
    second.write_text('x' * 50000, encoding='utf-8')
    reads = []
    denied = set()
    original = Path.open

    mutate = set()

    def observe(path, *args, **kwargs):
        if path in denied:
            raise PermissionError
        stream = original(path, *args, **kwargs)
        if path in (first, second) and 'r' in stream.mode:
            read = stream.read

            def record(*args):
                reads.append(path)
                value = read(*args)
                if path in mutate:
                    mutate.remove(path)
                    path.write_text('changed during read!', encoding='utf-8')
                return value

            stream.read = record
        return stream

    def poll():
        return _list_cron_job_runs_sync(job, limit=2)['runs']

    monkeypatch.setattr(Path, 'open', observe)
    expected = poll()
    assert [row['preview'] for row in expected] == ['hello world�', 'x' * 179 + '…']
    assert reads == [first, second]
    reads.clear()
    assert poll() == expected
    assert not reads
    stamp = first.stat()
    replacement = output / 'replacement'
    replacement.write_bytes(b'\xef\xbb\xbffresh\tworld\xff')
    os.utime(replacement, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    replacement.replace(first)
    updated = poll()
    assert updated[0]['preview'] == 'fresh world�'
    assert updated[1] == expected[1]
    assert reads == [first]
    denied.add(first)
    assert not poll()[0]['preview']
    denied.clear()
    assert poll() == updated
    first.write_text('changed before read', encoding='utf-8')
    mutate.add(first)
    assert poll()[0]['preview'] == 'changed before read'
    assert poll()[0]['preview'] == 'changed during read!'
    assert reads == [first] * 3


@pytest.mark.skipif(os.name != 'posix', reason='requires POSIX file revision stamps')
def test_history_wire_rechecks_only_this_job_after_other_fires(history, monkeypatch):
    from persistence_assembly import open_persistence, profile_scope

    owner, job = history
    builds = []
    original = routes._open_session_db_for_profile

    def opened(*args, **kwargs):
        builds.append(args)
        return original(*args, **kwargs)

    def poll():
        return _list_cron_job_runs_sync(job, limit=50, wire=True)

    with open_persistence(profile_scope(home=owner), eager=True):
        expected = poll()
        monkeypatch.setattr(routes, '_open_session_db_for_profile', opened)
        with closing(sqlite3.connect(owner / 'cron' / 'executions.db')) as writer:
            with writer:
                writer.execute("UPDATE executions SET status='failed' WHERE id=?", (_fire(1500),))
            os.utime(owner / 'cron' / 'jobs.json')
            assert poll() == expected
            assert not builds
            with writer:
                writer.execute("UPDATE executions SET status='failed' WHERE id=?", (_fire(1199),))
            poll()
            assert len(builds) == 1


@pytest.mark.skipif(os.name != 'posix', reason='requires POSIX file revision stamps')
def test_history_fanout_reads_owner_ids_once_per_revision(history, monkeypatch):
    owner, job = history
    reads = []
    original = jobs.load_jobs

    def load():
        reads.append(1)
        return original()

    monkeypatch.setattr(jobs, 'load_jobs', load)
    for ref in (job, 'other-1', 'other-2'):
        assert routes.history.owner(ref, None) == ('reporting', owner)
    assert len(reads) == 1
    with _cron_store_scope(owner):
        (owner / 'cron' / 'jobs.json').write_text(json.dumps({'jobs': [original()[0]]}))
    assert routes.history.owner('other-1', None) == (None, None)
    assert routes.history.owner('Synthetic recurring report', None) == ('reporting', owner)


def _time_history_poll(owner, job):
    from pathlib import Path
    from persistence_assembly import open_persistence, profile_scope

    home = Path(owner)
    profiles._get_default_hermes_home = lambda: home.parent.parent
    profiles._get_profiles_root = lambda: home.parent
    with open_persistence(profile_scope(home=home), eager=True):
        def poll():
            return routes._list_cron_job_runs_sync(job, limit=20, wire=True)

        expected = poll()
        assert poll() is expected
        start = time.thread_time_ns()
        pages = [poll() for _ in range(27)]
        ms = (time.thread_time_ns() - start) / 27_000_000
        assert all(page is expected for page in pages)
        print(f'history: {ms:.3f} CPU ms/poll')
        assert ms < 1


@pytest.mark.skipif(os.name != 'posix', reason='requires POSIX file revision stamps')
def test_history_wire_poll_reuses_the_complete_page(history, monkeypatch):
    import subprocess
    import sys
    from fastapi.encoders import jsonable_encoder
    from fastapi.responses import JSONResponse
    from persistence_assembly import open_persistence, profile_scope

    owner, job = history
    output = owner / 'cron' / 'output' / job
    output.mkdir(parents=True, exist_ok=True)
    for i in range(30):
        (output / f'2026-01-01_00-00-{i:02}.md').write_text('report π' * 5000)

    def poll():
        return routes._list_cron_job_runs_sync(job, limit=20, wire=True)

    with open_persistence(profile_scope(home=owner), eager=True):
        expected = JSONResponse(jsonable_encoder(_list_cron_job_runs_sync(job))).body
        assert poll() == expected
        with monkeypatch.context() as check:
            for obj, name in [(executions, '_connect'), (routes, '_open_session_db_for_profile'),
                              (routes, '_reconcile_cron_runs'), (JSONResponse, 'render'), (jobs, 'load_jobs')]:
                check.setattr(obj, name, lambda *a, **k: pytest.fail('history rebuilt'))
            check.setattr(portability, '_cron_stamp', lambda *a: pytest.fail('revision SELECT on idle store'))
            assert poll() == expected
        with closing(sqlite3.connect(owner / 'state.db')) as writer, writer:
            writer.execute('UPDATE sessions SET title=? WHERE id=?', ('Other chat', _sid(1700)))
        with monkeypatch.context() as check:
            check.setattr(routes, '_open_session_db_for_profile', lambda *a, **k: pytest.fail('unrelated write'))
            assert poll() == expected
        with closing(sqlite3.connect(owner / 'state.db')) as writer, writer:
            writer.execute('UPDATE sessions SET title=? WHERE id=?', ('Updated', _sid(_AGENT_RUNS - 1)))
        assert b'Updated' in poll()
    subprocess.run([sys.executable, '-c',
                    'import sys; from tests.hermes_cli.test_cron_run_list_cost import _time_history_poll; '
                    '_time_history_poll(*sys.argv[1:])', str(owner), job], check=True)


def test_repeated_run_list_bounds_sql_work_on_a_busy_history(history, monkeypatch):
    def poll():
        return _list_cron_job_runs_sync(history[1], 'reporting', 20)

    expected_ids = [_sid(i) for i in range(_AGENT_RUNS - 1, _AGENT_RUNS - 21, -1)]
    original = StoreHolder._read_ctx
    rich_row = portability._rich_row
    shaped = []

    def record_shape(row):
        shaped.append(row['id'])
        return rich_row(row)

    monkeypatch.setattr(portability, '_rich_row', record_shape)
    statements = []
    checkouts = []
    vm_steps = 0

    def progress():
        nonlocal vm_steps
        vm_steps += 1
        return 0

    @contextmanager
    def observe(holder, **kwargs):
        with original(holder, **kwargs) as conn:
            checkouts.append(holder.db_path)
            conn.set_trace_callback(statements.append)
            conn.set_progress_handler(progress, 1)
            try:
                yield conn
            finally:
                conn.set_progress_handler(None, 0)
                conn.set_trace_callback(None)

    monkeypatch.setattr(StoreHolder, '_read_ctx', observe)
    expected = poll()
    assert [row['id'] for row in expected['runs']] == expected_ids
    assert sum('AS cron_execution_id' in sql for sql in statements) == 1
    assert shaped == expected_ids
    shaped.clear()
    assert 0 < vm_steps < 100_000
    print(f'cold cron runs: {len(statements)} SQL; {vm_steps} VM steps')
    checkouts.clear()
    statements.clear()
    vm_steps = 0
    owner, _ = history
    with closing(sqlite3.connect(owner / 'state.db')) as writer, writer:
        writer.execute('INSERT INTO sessions(id, source, started_at) VALUES (?, ?, ?)',
                       ('cron_other_20261227_120000', 'cron', _timestamp(1850)))
        writer.execute("INSERT INTO messages(session_id, role, content, timestamp) VALUES (?, 'user', ?, ?)",
                       ('cron_other_20261227_120000', 'Other report', _timestamp(1850)))
        writer.execute('UPDATE sessions SET title=? WHERE id=?', ('Chat update', _sid(1700)))
        writer.execute('UPDATE messages SET content=? WHERE session_id=?', ('New text', _sid(1700)))
        writer.execute('UPDATE session_admissions SET request_id=? WHERE target_session_id=?',
                       ('another-chat', _sid(1700)))
        writer.execute('INSERT INTO state_meta(key, value) VALUES (?, ?)',
                       (f'gateway.local_policy.v1:{_sid(1700)}', '{}'))
    assert poll() == expected
    print(f'warm cron runs: {len(statements)} SQL; {vm_steps} VM steps')
    assert checkouts == [history[0] / 'state.db'] * 2
    assert statements[0] == 'PRAGMA application_id'
    assert sum('cron_history_revisions' in sql for sql in statements) == 1
    assert not any('AS cron_execution_id' in sql for sql in statements)
    assert shaped == []
    assert vm_steps < 1_000
    monkeypatch.setattr(StoreHolder, '_read_ctx', original)
    monkeypatch.setattr(portability, '_rich_row', rich_row)
    start = time.thread_time_ns()
    repeated = [poll() for _ in range(8)]
    cpu_ms = (time.thread_time_ns() - start) / 8_000_000
    assert repeated == [expected] * 8
    print(f'warm cron runs: {cpu_ms:.3f} CPU ms/poll')
    assert cpu_ms < 30


def test_resolving_run_list_owner_does_not_load_other_jobs_execution_state(history, monkeypatch):
    _, job = history
    expected = _list_cron_job_runs_sync(job, 'default', 20)
    assert [row['profile'] for row in expected['runs']] == ['reporting'] * 20

    original = executions._transaction
    statements = []
    loads = []
    load_jobs = jobs.load_jobs

    def record_load():
        loads.append(jobs._current_cron_store().jobs_file)
        return load_jobs()

    monkeypatch.setattr(jobs, 'load_jobs', record_load)

    @contextmanager
    def observe():
        with original() as conn:
            conn.set_trace_callback(statements.append)
            try:
                yield conn
            finally:
                conn.set_trace_callback(None)

    monkeypatch.setattr(executions, '_transaction', observe)
    assert _list_cron_job_runs_sync(job, limit=20) == expected
    assert loads.count(history[0] / 'cron' / 'jobs.json') == 1
    selects = [sql.strip() for sql in statements if sql.lstrip().startswith('SELECT')]
    assert len(selects) == 1
    [ownership_query] = selects
    assert f"WHERE job_id='{job}' AND status != 'missed'" in ownership_query


def test_run_list_matches_window_and_reads_fresh_session_and_ledger_rows(history):
    owner, job = history
    newest = _AGENT_RUNS - 1
    first = _sid(newest)
    legacy = f'cron_{job}_20270105_000000'
    with closing(sqlite3.connect(owner / 'state.db')) as writer, writer:
        writer.execute('INSERT INTO sessions(id, source, started_at) VALUES (?, ?, ?)',
                       (legacy, 'cron', _timestamp(newest)))
        writer.execute('UPDATE sessions SET archived=1 WHERE id=?', (first,))

    with open_persistence_reader(owner / 'state.db') as store:
        def page(limit, offset):
            return [row.as_cron_row() for row in store.sessions.list_cron_job_runs(job, SessionWindow(limit, offset))]

        before = page(3, 0)
        assert [(r['id'], r['cron_execution_id']) for r in before] == [
            (first, _fire(newest)), (legacy, None), (_sid(newest - 1), _fire(newest - 1)),
        ]
        assert page(1, 1) == before[1:2]
        assert before[0]['archived']
        assert before[0]['preview'] == f'Run preview {newest}'
        assert before[0]['last_active'] == _timestamp(newest) + 1
        assert len(page(None, 0)) == _AGENT_RUNS + 1
        assert page(1, _AGENT_RUNS + 1) == []

        def poll():
            return _list_cron_job_runs_sync(job, 'default', 3)['runs']

        dashboard = poll()
        assert [r['id'] for r in dashboard] == [r['id'] for r in before]
        assert dashboard[0]['profile'] == 'reporting'
        with closing(sqlite3.connect(owner / 'state.db')) as writer, writer:
            writer.execute('UPDATE sessions SET ended_at=?, title=? WHERE id=?',
                           (_timestamp(newest) + 45, 'Changed report title', first))
            writer.execute('UPDATE messages SET content=?, timestamp=? WHERE session_id=?',
                           ('Changed report preview', _timestamp(newest) + 10, first))
        with closing(sqlite3.connect(owner / 'cron' / 'executions.db')) as writer, writer:
            writer.execute("UPDATE executions SET status='cancelled', error='test cancellation' WHERE id=?",
                           (_fire(newest),))
        after = page(3, 0)
        assert after[1:] == before[1:]
        assert after[0]['transcript_revision'] > before[0]['transcript_revision']
        assert after[0] == {**before[0], 'ended_at': _timestamp(newest) + 45, 'title': 'Changed report title',
                            'last_active': _timestamp(newest) + 10, 'preview': 'Changed report preview',
                            'transcript_revision': after[0]['transcript_revision']}
        updated = poll()
        assert updated[1:] == dashboard[1:]
        assert updated[0] == {**dashboard[0], 'ended_at': after[0]['ended_at'], 'last_active': after[0]['last_active'],
                              'preview': after[0]['preview'], 'title': 'CANCELLED · test cancellation',
                              'is_active': False, 'transcript_revision': after[0]['transcript_revision']}


@pytest.mark.asyncio
async def test_cached_page_rechecks_live_owner_clock_and_output_documents(history, monkeypatch):
    owner, job = history
    newest = _AGENT_RUNS - 1
    now = _timestamp(newest) + 10
    monkeypatch.setattr(routes, 'time', SimpleNamespace(time=lambda: now))

    async def poll():
        return (await routes.list_cron_job_runs(job, limit=5))['runs']

    first = (await poll())[0]
    assert first['id'] == _sid(newest) and first['profile'] == 'reporting'
    assert first['is_active'] and not first['scheduler_owned']
    first['title'] = 'mutated'
    now += 300
    with closing(sqlite3.connect(owner / 'cron' / 'executions.db')) as writer, writer:
        writer.execute("UPDATE executions SET status='running', pid=?, finished_at=NULL WHERE id=?",
                       (os.getpid(), _fire(newest)))
    live = (await poll())[0]
    assert not live['is_active'] and live['scheduler_owned']
    assert live['title'] == f'Session {newest}'
    doc = owner / 'cron' / 'output' / job / '2030-01-01_12-00-00.md'
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text('new script output', encoding='utf-8')
    assert (await poll())[0]['preview'] == 'new script output'
    doc.unlink()
    assert (await poll())[0] == live


def test_cron_owner_hints_and_name_collisions_keep_the_original_lookup(history):
    owner, job = history
    default = owner.parent.parent
    with _cron_store_scope(owner):
        original = jobs.get_job(job)
    with _cron_store_scope(default):
        jobs.save_jobs([{**original, 'enabled': False},
                        {**original, 'id': 'shadow', 'name': ' other-0 '},
                        {**original, 'id': 'duplicate', 'name': original['name']}])
    with StoreHolder(default / 'state.db') as holder:
        holder._execute_write(lambda conn: conn.executemany(
            "INSERT INTO sessions(id, source, started_at) VALUES (?, 'cron', ?)",
            ((f'cron_{ref}_20261226_120000', _timestamp(i))
             for i, ref in enumerate([job, 'other-0', original['name']]))))
    for ref, hint, expected in [
        (job, 'reporting', 'reporting'), (job, 'default', 'default'), (job, None, 'default'),
        ('other-0', None, 'default'), ('other-0', 'reporting', 'reporting'),
        (original['name'], None, 'default'), ('other-1', 'default', 'reporting'),
    ]:
        assert routes._job_owner_profile(ref, hint) == expected
        rows = _list_cron_job_runs_sync(ref, hint, 1)['runs']
        if expected == 'default':
            assert [(row['id'], row['profile']) for row in rows] == [(f'cron_{ref}_20261226_120000', expected)]
        elif ref == job:
            assert [(row['id'], row['profile']) for row in rows] == [(_sid(_AGENT_RUNS - 1), expected)]
        else:
            assert rows[0]['source'] == 'cron_output'
    with _cron_store_scope(default):
        jobs.save_jobs([], replace=True)
    assert _list_cron_job_runs_sync(job, limit=1)['runs'][0]['profile'] == 'reporting'


def test_unmigrated_cron_history_reads_through_until_writer_installs_the_fence(tmp_path):
    from persistence.sqlite._schema_ddl import CRON_HISTORY_TRIGGERS

    path = tmp_path / 'state.db'
    with StoreHolder(path):
        pass
    with closing(sqlite3.connect(path)) as writer, writer:
        for name in CRON_HISTORY_TRIGGERS:
            writer.execute(f'DROP TRIGGER {name}')
        writer.execute('DROP TABLE cron_history_revisions')
        writer.execute("DELETE FROM state_meta WHERE key='store_instance_id'")

    def reads():
        statements = []
        for _ in range(2):
            with StoreHolder(path, read_only=True) as reader:
                reader._conn.set_trace_callback(statements.append)
                assert portability.list_cron_job_runs(reader, 'missing') == []
        return sum('AS cron_execution_id' in sql for sql in statements)

    assert reads() == 2
    with StoreHolder(path):
        pass
    assert reads() == 1


def _seed_cron_prompt_fanout(path):
    job_ids = [f'report-{i:02d}' for i in range(25)]
    prompts = {job: (f'Profile instructions for {job}. ' * 2000) for job in job_ids}
    with StoreHolder(path):
        pass
    with closing(sqlite3.connect(path)) as writer, writer:
        writer.executemany('INSERT INTO system_prompts(hash, prompt) VALUES (?, ?)', prompts.items())
        writer.executemany(
            "INSERT INTO sessions(id, source, started_at, ended_at, system_prompt_hash) VALUES (?, 'cron', ?, ?, ?)",
            ((f'cron_{job}_20261227_{i:06d}' if i < 10 else _sid(index * 20 + i),
              _timestamp(i), _timestamp(i) + 40, job)
             for index, job in enumerate(job_ids) for i in range(20)),
        )
        writer.executemany(
            'INSERT INTO session_admissions(admission_id, request_id, principal_id, target_session_id, '
            'lineage_json, payload_json, payload_digest, intent, status) '
            "VALUES (?, ?, 'cron-owner', ?, '{}', '{}', 'test', 'queue', 'terminal')",
            ((f'admit-{index}-{i}', f'cron:{job}:{_fire(i)}', _sid(index * 20 + i))
             for index, job in enumerate(job_ids) for i in range(10, 20)),
        )
    return job_ids, prompts


def test_cron_poll_fanout_reuses_pages_with_repeated_prompts(tmp_path):
    path = tmp_path / 'state.db'
    job_ids, prompts = _seed_cron_prompt_fanout(path)

    def poll(job, statements):
        with StoreHolder(path, read_only=True) as reader:
            reader._conn.set_trace_callback(statements.append)
            return portability.list_cron_job_runs(reader, job)

    with StoreHolder(path, read_only=True) as reader:
        expected = {job: portability.list_cron_job_runs(reader, job, limit=-1) for job in job_ids}
    assert sum(map(len, expected.values())) == 500
    assert all(row['system_prompt'] == prompts[job] for job, rows in expected.items() for row in rows)

    cold = []
    assert {job: poll(job, cold) for job in job_ids} == expected
    assert sum('AS cron_execution_id' in sql for sql in cold) == len(job_ids)
    warm = []
    assert {job: poll(job, warm) for job in job_ids} == expected
    rich_queries = sum('AS cron_execution_id' in sql for sql in warm)
    print(f'cron prompt fanout: {len(warm)} SQL statements, {rich_queries} rich page queries')
    assert rich_queries == 0

    changed_job = job_ids[0]
    changed_prompt = prompts[changed_job] + 'Revised instructions.'
    with closing(sqlite3.connect(path)) as writer, writer:
        writer.execute('UPDATE system_prompts SET prompt=? WHERE hash=?', (changed_prompt, changed_job))
    expected[changed_job] = [{**row, 'system_prompt': changed_prompt} for row in expected[changed_job]]
    changed = []
    assert {job: poll(job, changed) for job in job_ids} == expected
    assert sum('AS cron_execution_id' in sql for sql in changed) == 1


def test_cron_page_parity_across_independent_writes(tmp_path):
    rng = random.Random(292)
    path = tmp_path / 'state.db'
    job_ids = ['a', 'b:extra', 'b']
    sessions = [_sid(i) for i in range(8)]
    legacy = 'cron_b:extra_20270105_000000'
    with StoreHolder(path):
        pass
    with closing(sqlite3.connect(path)) as writer, open_persistence_reader(path) as store:
        def check_pages():
            for job in job_ids:
                def page(limit, offset=0):
                    return [row.as_cron_row() for row in store.sessions.list_cron_job_runs(
                        job, SessionWindow(limit, offset))]

                whole = page(None)
                assert page(10) == whole
                assert page(2, 1) == whole[1:3]

        check_pages()
        with writer:
            writer.execute("INSERT INTO system_prompts VALUES ('hash', 'before')")
            writer.executemany("INSERT INTO sessions(id, source, started_at, system_prompt_hash) "
                               "VALUES (?, 'cron', ?, 'hash')",
                               ((sid, _timestamp(i)) for i, sid in enumerate([*sessions, legacy])))
            writer.executemany("INSERT INTO session_admissions(admission_id, request_id, principal_id, "
                               "target_session_id, lineage_json, payload_json, payload_digest, intent, status) "
                               "VALUES (?, ?, 'cron-owner', ?, '{}', '{}', 'test', 'queue', 'terminal')",
                               ((sid, f'cron:{job_ids[i % 2]}:{i}', sid) for i, sid in enumerate(sessions)))
            writer.executemany("INSERT INTO messages(session_id, role, content, timestamp) VALUES (?, 'user', ?, ?)",
                               ((sid, f'preview {i}', _timestamp(i)) for i, sid in enumerate([*sessions, legacy])))
        check_pages()
        for i in range(64):
            sid = rng.choice(sessions)
            job = rng.choice(job_ids)
            policy = json.dumps({'policy': {'request_json': json.dumps({'cron_job': {'id': job}})}})
            sql, params = rng.choice([
                ('UPDATE sessions SET started_at=?, input_tokens=? WHERE id=?', (_timestamp(i), i, sid)),
                ('UPDATE sessions SET source=? WHERE id=?', (rng.choice(['gui', 'cron']), sid)),
                ('UPDATE messages SET content=?, timestamp=? WHERE session_id=?', (f'edit {i}', _timestamp(i), sid)),
                ('UPDATE messages SET display_kind=? WHERE session_id=?', (rng.choice(['hidden', None]), sid)),
                ('UPDATE session_admissions SET request_id=? WHERE admission_id=?', (f'cron:{job}:{i}', sid)),
                ('UPDATE session_admissions SET target_session_id=? WHERE admission_id=?', (rng.choice(sessions), sid)),
                ('INSERT OR REPLACE INTO state_meta VALUES (?, ?)', (f'gateway.local_policy.v1:{sid}', policy)),
                ('UPDATE system_prompts SET prompt=?', (f'prompt {i}',)),
                ('UPDATE sessions SET title=? WHERE id=?', (f'title {i}', legacy)),
            ])
            with writer:
                writer.execute(sql, params)
            check_pages()
        with writer:
            writer.execute("INSERT OR REPLACE INTO sessions(id, source, title, started_at) "
                           "SELECT 'replacement', 'gui', title, started_at FROM sessions WHERE id=?", (legacy,))
        check_pages()
        with writer:
            writer.execute('DROP TRIGGER cron_history_sessions_update')
        check_pages()
        with writer:
            writer.execute("UPDATE sessions SET output_tokens=42 WHERE source='cron'")
        check_pages()
        with writer:
            writer.execute('CREATE TRIGGER cron_history_sessions_update AFTER UPDATE ON sessions BEGIN SELECT 1; END')
        check_pages()
        with writer:
            writer.execute("UPDATE sessions SET output_tokens=43 WHERE source='cron'")
        check_pages()

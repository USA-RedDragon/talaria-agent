import sqlite3
import time
from contextlib import closing, contextmanager
from datetime import UTC, datetime

import pytest

from cron import executions, jobs
from hermes_cli import profiles
from hermes_cli.web_routers.cron import _list_cron_job_runs_sync
from hermes_cli.web_server_cron import _cron_store_scope
from persistence.conversation.sessions import SessionWindow
from persistence.sqlite._holder import StoreHolder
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


def test_repeated_run_list_bounds_sql_work_on_a_busy_history(history, monkeypatch):
    def poll():
        return _list_cron_job_runs_sync(history[1], 'reporting', 20)

    expected_ids = [_sid(i) for i in range(_AGENT_RUNS - 1, _AGENT_RUNS - 21, -1)]
    expected = poll()
    assert [row['id'] for row in expected['runs']] == expected_ids
    start = time.thread_time_ns()
    repeated = [poll() for _ in range(8)]
    cpu_ms = (time.thread_time_ns() - start) / 8_000_000
    assert repeated == [expected] * 8

    original = StoreHolder._read_ctx
    statements = []
    checkouts = []
    vm_steps = 0

    def progress():
        nonlocal vm_steps
        vm_steps += 1000
        return 0

    @contextmanager
    def observe(holder, **kwargs):
        with original(holder, **kwargs) as conn:
            checkouts.append(holder.db_path)
            conn.set_trace_callback(statements.append)
            conn.set_progress_handler(progress, 1000)
            try:
                yield conn
            finally:
                conn.set_progress_handler(None, 0)
                conn.set_trace_callback(None)

    monkeypatch.setattr(StoreHolder, '_read_ctx', observe)
    assert poll() == expected
    print(f'cron runs: {cpu_ms:.3f} CPU ms/poll; {len(statements)} SQL; {vm_steps} VM steps (rounded down)')
    assert checkouts == [history[0] / 'state.db'] * 2
    probe, query = statements
    assert probe == 'PRAGMA application_id'
    assert 'AS cron_execution_id' in query
    assert vm_steps < 100_000
    assert cpu_ms < 30


def test_resolving_run_list_owner_does_not_load_other_jobs_execution_state(history, monkeypatch):
    _, job = history
    expected = _list_cron_job_runs_sync(job, 'default', 20)
    assert [row['profile'] for row in expected['runs']] == ['reporting'] * 20

    original = executions._transaction
    statements = []

    @contextmanager
    def observe():
        with original() as conn:
            conn.set_trace_callback(statements.append)
            try:
                yield conn
            finally:
                conn.set_trace_callback(None)

    monkeypatch.setattr(executions, '_transaction', observe)
    assert _list_cron_job_runs_sync(job, 'default', 20) == expected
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

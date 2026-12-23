from types import SimpleNamespace

from gateway.run_idle_exit import _kanban_busy
from hermes_cli import kanban_db


def test_idle_exit_checks_dispatchable_work_without_opening_database(monkeypatch):
    import persistence_assembly

    calls = []

    def first_board_with_work(statuses):
        calls.append(statuses)
        return 'next-board'

    monkeypatch.setattr(persistence_assembly, 'kanban_store', lambda: SimpleNamespace(
        first_board_with_work=first_board_with_work,
    ))
    assert _kanban_busy() == 'kanban work on board next-board'
    assert calls == [('scheduled', 'ready', 'running', 'review')]


def test_board_handle_keeps_pinned_board_and_has_no_driver_api(tmp_path, monkeypatch):
    from contextlib import closing

    monkeypatch.setenv('HERMES_KANBAN_HOME', str(tmp_path))
    store = kanban_db.kanban_store()
    with closing(store.open_board(board='default')) as board:
        task_id = board.create_task(title='test task')
        assert board.get_task(task_id).title == 'test task'
        assert not any(hasattr(board, name) for name in ('execute', 'cursor', 'connection', 'commit'))
        assert not hasattr(board.get_task, '__wrapped__')
    assert store.first_board_with_work(('ready',)) == 'default'


def test_board_records_worker_result_only_for_matching_claim(tmp_path, monkeypatch):
    from contextlib import closing

    monkeypatch.setenv('HERMES_KANBAN_HOME', str(tmp_path))
    store = kanban_db.kanban_store()
    with closing(store.open_board()) as board:
        task_id = board.create_task(title='bounded attempt', assignee='default')
        task = board.claim_task(task_id)
        assert task is not None
        run_id, lock = task.current_run_id, task.claim_lock
        assert board.bind_worker(task_id, run_id, lock, pid=101, fingerprint='boot:1')[0]
        board.record_worker_result(task_id, run_id, lock, pid=102, exit_code=1, last_output='wrong worker')
        assert board.worker_result(task_id, run_id, lock) == {}
        board.record_worker_result(task_id, run_id, lock, pid=101, exit_code=0, last_output='finished')
        assert board.worker_result(task_id, run_id, lock)['last_output'] == 'finished'
        assert board.worker_result(task_id, run_id, 'wrong-claim') == {}


def test_board_event_tail_resumes_from_exact_cursor(tmp_path, monkeypatch):
    from contextlib import closing

    monkeypatch.setenv('HERMES_KANBAN_HOME', str(tmp_path))
    with closing(kanban_db.kanban_store().open_board()) as board:
        task_id = board.create_task(title='task with events')
        cursor = board.event_cursor()
        board.add_comment(task_id, author='tester', body='after opening cursor')
        next_cursor, events = board.events_after(cursor)
        assert len(events) == 1
        assert events[0]['id'] == next_cursor > cursor
        assert events[0]['kind'] == 'commented'
        assert board.events_after(next_cursor) == (next_cursor, [])

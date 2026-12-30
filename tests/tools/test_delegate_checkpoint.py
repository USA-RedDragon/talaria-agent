import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session
from tools import delegate_tool_resumable as resume
from tools.delegate_tool_child_run import _checkpointing
from tools.terminal_tool import clear_session_cwd, record_session_cwd


@pytest.fixture
def running(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, "owner", "cli")
        seed_session(
            store,
            "child",
            "subagent",
            parent_session_id="owner",
            model_config={"_delegate_from": "owner", "_subagent_id": "sa-cwd"},
        )
        child = SimpleNamespace(
            session_id="child",
            _subagent_id="sa-cwd",
            _delegate_resume={"goal": "inspect", "context": "workspace " * 250},
        )
        run = SimpleNamespace(
            parent_agent=SimpleNamespace(session_id="owner", _session_db=store),
            child=child,
            child_task_id="sa-cwd",
            subagent_id="sa-cwd",
            worktree_info=None,
        )
        record_session_cwd(run.child_task_id, str(tmp_path))
        resume.record_start(run)
        try:
            yield store, run
        finally:
            clear_session_cwd(run.child_task_id)


def test_checkpoint_writes_only_the_moved_child(tmp_path, running):
    store, run = running
    progress = _checkpointing(None, lambda: resume.checkpoint(run))
    holder = raw_holder(store)
    before = holder._execute_write(lambda conn: conn.total_changes)
    moved = tmp_path / "moved"
    moved.mkdir()
    record_session_cwd(run.child_task_id, str(moved))
    for event in ("tool.started", "tool.completed", "tool.completed"):
        progress(event, "terminal")
    after = holder._execute_write(lambda conn: conn.total_changes)
    row = store.coordination.get_subagent(subagent_id=run.subagent_id)
    assert row.document["cwd"] == str(moved)
    assert row.document["context"] == run.child._delegate_resume["context"]
    assert after - before == 1


def test_outcome_update_invalidates_the_owner_without_scanning_other_children(running):
    store, run = running
    with sqlite3.connect(raw_holder(store).db_path) as conn:

        def steps():
            before = conn.total_changes
            calls = []
            conn.set_progress_handler(lambda: calls.append(None) or 0, 100)
            conn.execute(
                "UPDATE resumable_subagents SET record_json=json_set(record_json, '$.outcome', 'failed') "
                "WHERE subagent_id=?",
                (run.subagent_id,),
            )
            conn.set_progress_handler(None, 0)
            assert conn.total_changes - before == 3
            conn.rollback()
            return len(calls) * 100

        small = steps()
        conn.executemany(
            "INSERT INTO sessions(id,source,model_config,started_at) VALUES (?,'subagent',?,1)",
            [
                (f"other-{i}", json.dumps({"_subagent_id": f"sa-other-{i}"}))
                for i in range(500)
            ],
        )
        conn.commit()
        large = steps()
        assert large <= small + 100, (small, large)


def test_failed_checkpoint_retries_the_same_directory(tmp_path, running):
    store, run = running
    moved = tmp_path / "moved"
    moved.mkdir()
    record_session_cwd(run.child_task_id, str(moved))
    with sqlite3.connect(raw_holder(store).db_path) as conn:
        conn.execute("CREATE TRIGGER reject_checkpoint BEFORE UPDATE ON resumable_subagents "
                     "BEGIN SELECT RAISE(ABORT, 'failed checkpoint'); END")
        resume.checkpoint(run)
        assert store.coordination.get_subagent(subagent_id=run.subagent_id).document["cwd"] == str(tmp_path)
        conn.execute("DROP TRIGGER reject_checkpoint")
    resume.checkpoint(run)
    assert store.coordination.get_subagent(subagent_id=run.subagent_id).document["cwd"] == str(moved)


def test_pending_start_includes_the_move_without_an_extra_update(tmp_path, running, monkeypatch):
    store, run = running
    holder = raw_holder(store)
    run.subagent_id = "sa-pending"
    with monkeypatch.context() as patch:
        patch.setattr(resume, "_start_batched", lambda *args: None)
        resume.record_start(run)
    moved = tmp_path / "moved"
    moved.mkdir()
    record_session_cwd(run.child_task_id, str(moved))
    before = holder._execute_write(lambda conn: conn.total_changes)
    resume.checkpoint(run)
    after = holder._execute_write(lambda conn: conn.total_changes)
    assert store.coordination.get_subagent(subagent_id=run.subagent_id).document["cwd"] == str(moved)
    assert after - before == 1


def test_heartbeat_cannot_overwrite_a_newer_tool_checkpoint(tmp_path, running, monkeypatch):
    store, run = running
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    writing, release, started = threading.Event(), threading.Event(), threading.Event()
    write = resume._write

    def pause_first(*args):
        if not writing.is_set():
            writing.set()
            assert release.wait(5)
        return write(*args)

    def complete():
        started.set()
        resume.checkpoint(run)

    monkeypatch.setattr(resume, "_write", pause_first)
    record_session_cwd(run.child_task_id, str(old))
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(resume.checkpoint, run)
        try:
            assert writing.wait(5)
            record_session_cwd(run.child_task_id, str(new))
            second = pool.submit(complete)
            assert started.wait(5)
            with pytest.raises(TimeoutError):
                second.result(timeout=0.2)
        finally:
            release.set()
        first.result(timeout=5)
        second.result(timeout=5)
    assert store.coordination.get_subagent(subagent_id=run.subagent_id).document["cwd"] == str(new)


def test_only_a_new_repository_serializes_baselines(tmp_path, running, monkeypatch):
    store, run = running
    repo = tmp_path / "repo"
    nested = repo / "nested"
    nested.mkdir(parents=True)
    monkeypatch.setattr(resume, "_worktrees_of", lambda cwd: [str(repo)])
    baselines = run.child._delegate_durable["baselines"]
    dumps = json.dumps
    encoded = []

    def measure(value, *args, **kwargs):
        text = dumps(value, *args, **kwargs)
        if value is baselines:
            encoded.append(len(text.encode()))
        return text

    monkeypatch.setattr(json, "dumps", measure)
    for path in (repo, nested, repo):
        record_session_cwd(run.child_task_id, str(path))
        resume.checkpoint(run)
        row = store.coordination.get_subagent(subagent_id=run.subagent_id)
        assert row.document["cwd"] == str(path)
        assert row.document["repo_baselines"] == {str(repo): [str(repo)]}
    assert encoded == [len(dumps(baselines).encode())]


def test_failed_repository_checkpoint_survives_a_return_to_the_saved_cwd(tmp_path, running, monkeypatch):
    store, run = running
    repo = tmp_path / "repo"
    repo.mkdir()
    record_session_cwd(run.child_task_id, str(repo))
    with monkeypatch.context() as patch:
        patch.setattr(resume, "_worktrees_of", lambda cwd: [str(repo)])
        patch.setattr(resume, "_write", lambda *args: None)
        resume.checkpoint(run)
    record_session_cwd(run.child_task_id, str(tmp_path))
    resume.checkpoint(run)
    row = store.coordination.get_subagent(subagent_id=run.subagent_id)
    assert row.document["cwd"] == str(tmp_path)
    assert row.document["repo_baselines"] == {str(repo): [str(repo)]}

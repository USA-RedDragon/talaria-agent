import json
import sqlite3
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

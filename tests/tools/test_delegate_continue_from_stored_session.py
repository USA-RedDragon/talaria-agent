"""delegate_task(action='continue') rebuilds a finished subagent from its stored session when it has no record.

A child spawned before records existed (or whose record was never written) has only its stored session: its
messages, the brief stamped on it (or its first user message), its model, and the worktree it ran in. The continue
runs the parent's message as its next turn on that conversation. Same seams as test_delegate_child_wait: a real
background dispatch with a fake child agent in place of the model.
"""

import pytest

from tests.tools.test_delegate_child_wait import (
    PARENT, _clean_state, _completions, _fake_child, _Parent, seams,
)
from tests.waiting import wait_until
from tools.delegate_tool_registry import _active_subagents, _active_subagents_lock

SID = "sa-0-c0de"
CHILD = "child-stored"


@pytest.fixture
def store(tmp_path, monkeypatch, seams):
    from tools.delegate_tool_registry import _recent_subagents
    from tools.delegate_tool_config import _resolve_delegation_credentials
    from hermes_constants import get_hermes_home
    # Every fixture uses the same public id; a previous test's live record must not shadow this session.
    with _active_subagents_lock:
        _recent_subagents.pop(SID, None)
    monkeypatch.setattr("tools.delegate_tool_routes._resolve_delegation_credentials", _resolve_delegation_credentials)
    from persistence_assembly import open_persistence, profile_scope
    with open_persistence(profile_scope(home=get_hermes_home())) as handle:
        yield handle


def _stored_only_child(store, sid=SID, session=CHILD, parent=PARENT, *, goal="fix the parser",
                       context="repo at ~/src", ended=True, messages=True, model="qwen", stamped=True):
    """A child as it sits in state.db with no record at all."""
    from tests.fixtures.storage_seed import seed_messages, seed_session
    if store.sessions.get(parent) is None:
        seed_session(store, parent, "telegram")
    config = {"_delegate_from": parent, "_subagent_id": sid}
    if stamped:
        from tools.delegate_tool_resumable import endpoint_identity
        config["_delegate_route"] = {"endpoint": endpoint_identity("custom", _Parent().base_url),
                                     "model": model, "route_request": {}, "route_backend": "default"}
    if goal:
        config["_delegate_goal"] = goal
    if context:
        config["_delegate_context"] = context
    seed_session(store, session, "subagent", parent_session_id=parent, model=model, model_config=config)
    if messages:
        seed_messages(store, session, {"role": "user", "content": goal or "fix the parser"},
                      {"role": "assistant", "content": "Fixed the parser; tests pass."})
    if ended:
        store.sessions.end(session, "agent_close")


def _continue(parent, sid=SID, message="Round two."):
    import json
    from tools.delegate_tool import delegate_task
    return json.loads(delegate_task(action="continue", subagent_id=sid, message=message, background=True,
                                    parent_agent=parent))


def _built(monkeypatch):
    """Record the builder kwargs of the rebuilt child."""
    import tools.delegate_tool as dt
    seen = []
    real = dt._build_child_agent

    def spy(**kw):
        seen.append(kw)
        return real(**kw)
    monkeypatch.setattr(dt, "_build_child_agent", spy)
    return seen


def _parent(store):
    parent = _Parent()
    parent._session_db = parent.persistence = store
    return parent


def test_child_with_no_record_is_rebuilt_from_its_stored_session(store, seams, monkeypatch):
    _stored_only_child(store)
    child = _fake_child()
    child.session_id = CHILD
    seams(child)
    built = _built(monkeypatch)
    handle = _continue(_parent(store))
    assert handle.get("status") == "dispatched", handle
    wait_until(lambda: _completions(handle["delegation_id"]), what="the continued child's completion")
    kw = built[0]
    assert kw["subagent_id"] == SID and kw["session_id"] == CHILD and kw["model"] == "qwen"
    assert kw["goal"] == "fix the parser" and kw["context"] == "repo at ~/src"
    run = child.conversations[0]
    assert run["user_message"] == "Round two."
    assert [m["role"] for m in run["conversation_history"]] == ["user", "assistant"]
    assert store.sessions.get(CHILD).ended_at is None  # reopened for the continued turn


def test_child_without_a_stamped_brief_takes_its_first_message_as_the_goal(store, seams, monkeypatch):
    _stored_only_child(store, goal=None, context=None)
    child = _fake_child()
    seams(child)
    built = _built(monkeypatch)
    handle = _continue(_parent(store))
    wait_until(lambda: _completions(handle["delegation_id"]), what="completion")
    assert built[0]["goal"] == "fix the parser"


def _git_repo(path):
    import subprocess
    run = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *a], cwd=path,
                                    check=True, capture_output=True)
    path.mkdir()
    run("init", "-q", "-b", "main")
    (path / "f").write_text("x")
    run("add", "f")
    run("commit", "-q", "-m", "one")
    return run


def test_worktree_child_resumes_in_its_worktree_even_after_it_was_removed(store, seams, tmp_path):
    from tools.delegate_tool_continue import _worktree_workspace
    from tools.terminal_tool import record_session_cwd
    repo = tmp_path / "repo"
    git = _git_repo(repo)
    wt = repo / ".worktrees" / f"subagent-{SID}"
    git("worktree", "add", str(wt), "-b", f"hermes-subagent/subagent-{SID}", "HEAD")
    record_session_cwd("task-p", str(repo))
    parent = _parent(store)
    parent._current_task_id = "task-p"
    assert _worktree_workspace(SID, parent) == {"cwd": str(wt), "worktree": None}
    git("worktree", "remove", "--force", str(wt))  # the child's end removed the tree and kept its branch
    assert _worktree_workspace(SID, parent) == {"cwd": str(wt), "worktree": None} and wt.is_dir()
    assert _worktree_workspace("sa-9-none", parent) is None


def test_running_child_with_no_record_is_steered_not_continued(store, seams):
    _stored_only_child(store, ended=False)
    parent = _parent(store)
    child = _fake_child()
    child._delegate_parent_ref = lambda: parent
    with _active_subagents_lock:
        _active_subagents[SID] = {"subagent_id": SID, "status": "running", "agent": child,
                                  "parent_session_id": PARENT, "owner": parent}
    seams(_fake_child())
    result = _continue(parent)
    assert "error" in result and ("steer" in result["error"] or "running" in result["error"]), result
    assert _completions() == []


def test_session_that_is_gone_or_empty_is_reported(store, seams):
    seams(_fake_child())
    gone = _continue(_parent(store), sid="sa-0-0000")
    assert "error" in gone and "Spawn a new task" in gone["error"]
    _stored_only_child(store, messages=False)
    empty = _continue(_parent(store))
    assert "holds no conversation" in empty["error"] or "no saved transcript" in empty["error"]
    assert _completions() == []


def test_child_of_another_chat_cannot_be_continued(store, seams):
    _stored_only_child(store, parent="someone-else")
    seams(_fake_child())
    result = _continue(_parent(store))
    assert "error" in result and "Spawn a new task" in result["error"]
    assert _completions() == []


def test_missing_route_cannot_mix_a_session_model_with_the_parent_provider(store, seams):
    _stored_only_child(store, model="gpt-6.3-astra", stamped=False)
    seams(_fake_child())
    result = _continue(_parent(store))
    assert "stored route" in result.get("error", "")

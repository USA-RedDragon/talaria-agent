"""An agent manages the leftovers of its own lane: its chat's own plus every subagent below it (a parent owns its
subagents). It never sees or deletes another lane's: a sibling's, a parent's, another chat's."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.authorship import KINDS, LEFTOVERS_REVIEW
from agent.turn_stop_gates import apply_stop_gates
from tools import created_paths as cp


def A(chat="chat-1", subagent_id=None, parent=None, goal=""):
    return SimpleNamespace(
        session_id="S-" + chat, _inherited_conversation_id=chat, _subagent_id=subagent_id,
        _parent_subagent_id=parent, _current_task_id="t-" + (subagent_id or chat), _current_turn_id="turn-1",
        _delegate_goal=goal, _interim_content_was_streamed=lambda _t: False,
        _emit_interim_assistant_message=lambda _m: None, _flush_messages_to_session_db=lambda *_a: None)


def bash(home: Path):
    def run(script: str):
        p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False, env={**os.environ, "HOME": str(home)})
        return p.returncode, p.stdout
    return run


@pytest.fixture()
def home(tmp_path, monkeypatch):
    from tools.terminal_tool_lifecycle import cleanup_all_environments
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("HERMES_VERIFY_ON_STOP", "0")
    monkeypatch.setenv("HERMES_LEFTOVERS_ON_STOP", "1")
    monkeypatch.setattr(cp, "_running_subagents", set)
    monkeypatch.setattr(cp, "agent_run", lambda _agent: bash(tmp_path / "home"))
    h = tmp_path / "home"
    (h / ".cache").mkdir(parents=True)
    cleanup_all_environments()
    yield h
    cleanup_all_environments()


def made(home, agent, name, text="x" * 100):
    d = home / ".cache" / name
    d.mkdir()
    (d / "f").write_text(text)
    cp.record(agent, [{"path": str(d), "dir": True, "size": len(text)}], "terminal", f"mkdir {d}")
    return d


def tool(agent, action, paths=None, reason=""):
    return json.loads(cp.leftovers_tool(action, paths=paths, reason=reason, agent=agent))


def test_warm_delete_limits_planning_to_requested_subtrees_and_ancestors(home, monkeypatch):
    agent, sibling = A(subagent_id="sa-1"), A(subagent_id="sa-2")
    root, blocked = home / "target", home / "blocked"
    root.mkdir()
    blocked.mkdir()
    paths = [root / f"f{i:02d}" for i in range(24)]
    child, other = blocked / "child", root / "other"
    for p in [*paths, child, other]:
        p.touch()
    cp.record(agent, [{"path": str(root), "dir": True}, *({"path": str(p)} for p in paths)], "write_file")
    cp.record(sibling, [{"path": str(other)}, {"path": str(blocked), "dir": True}], "write_file")
    cp.record(agent, [{"path": str(child)}], "write_file")
    cp.remember_home("chat-1", str(home))
    ledger = cp._ledger("chat-1")
    ledger.ix = ledger.take_index()
    assert ledger.ix.unique and str(paths[0]) in ledger.ix.covered_by
    cp._settle_candidates(ledger, "sa-1")
    cp._other_chat_paths("chat-1", {str(root)})
    scan = cp._all_entries

    def unrelated(data):
        assert data is not ledger.data, "delete rescanned the whole indexed ledger"
        return scan(data)

    monkeypatch.setattr(cp, "_all_entries", unrelated)
    result = tool(agent, "delete", [str(root), str(paths[0]), str(child)])
    assert result["deleted"] == list(map(str, paths))
    assert result["refused"] == {
        str(child): "it is inside a tracked path outside your lane",
        str(root): "it overlaps a tracked path outside your lane",
    }
    assert child.exists() and list(root.iterdir()) == [other]


def test_a_parent_deletes_a_finished_subagents_kept_dir_in_one_step(home):
    root, child = A(), A(subagent_id="sa-1", goal="Build the thing\nmore")
    d = made(home, child, "kept")
    assert cp.decide(child, [str(d)], "keep", "the build output the user asked for")["ok"]
    cp.mark_finished(child)
    listed = tool(root, "list")
    row = listed["entries"][0]
    assert row["path"] == str(d) and row["by"] == "sa-1" and row["goal"] == "Build the thing"
    assert row["exists"] is True and row["size"] == 100
    assert row["decision"]["action"] == "keep" and row["decision"]["reason"].startswith("the build output")
    out = tool(root, "delete", [str(d)])
    assert out["ok"] and out["deleted"] == [str(d)] and not d.exists()
    entry = cp.load("chat-1")["entries"][0]
    assert entry["exists"] is False and entry["deleted_by"] == "chat-1"
    assert tool(root, "list")["entries"] == []


def test_a_subagent_deletes_what_its_own_child_made(home):
    child, grandchild = A(subagent_id="sa-1"), A(subagent_id="sa-2", parent="sa-1")
    d = made(home, grandchild, "g")
    cp.mark_finished(grandchild)
    assert tool(child, "delete", [str(d)])["deleted"] == [str(d)] and not d.exists()


def test_a_sibling_cannot_list_or_delete(home):
    _root, one, two = A(), A(subagent_id="sa-1"), A(subagent_id="sa-2")
    d = made(home, one, "one")
    cp.decide(one, [str(d)], "keep", "the output")
    cp.mark_finished(one)
    mine = made(home, two, "two")
    assert [e["path"] for e in tool(two, "list")["entries"]] == [str(mine)]
    out = tool(two, "delete", [str(d)])
    assert not out["ok"] and out["deleted"] == [] and out["unknown"] == [str(d)] and d.exists()
    assert not tool(two, "keep", [str(d)], "mine now")["ok"]
    assert cp.load("chat-1")["entries"][0]["decision"]["by"] == "sa-1"


def test_a_child_cannot_touch_its_parents_items(home):
    root, child = A(), A(subagent_id="sa-1")
    r = made(home, root, "root-own")
    assert tool(child, "list")["entries"] == []
    assert tool(child, "delete", [str(r)])["unknown"] == [str(r)] and r.exists()


def test_another_chat_is_never_reachable(home):
    other, mine = A(chat="chat-2"), A()
    d = made(home, other, "theirs")
    assert tool(mine, "list")["entries"] == []
    out = tool(mine, "delete", [str(d)])
    assert out["unknown"] == [str(d)] and d.exists()
    assert [e["path"] for e in tool(other, "list")["entries"]] == [str(d)]


def test_a_grandchilds_keep_reaches_the_grandparent_and_the_child(home):
    root, child, gc = A(), A(subagent_id="sa-1"), A(subagent_id="sa-2", parent="sa-1")
    d = made(home, gc, "g")
    assert cp.decide(gc, [str(d)], "keep", "the report the user asked for")["ok"]
    assert cp.pending(root) == [] and cp.pending(child) == []  # the grandchild still runs
    cp.mark_finished(gc)
    assert [e["path"] for e in cp.pending(child)] == [str(d)]
    assert cp.pending(root) == []  # the child still runs: its gate comes first
    assert cp.decide(child, [str(d)], "keep", "kept, needed by the report")["ok"]
    assert cp.pending(child) == []
    cp.mark_finished(child)
    assert [e["path"] for e in cp.pending(root)] == [str(d)]
    # a child that finishes without touching it still hands the grandchild's keep up
    other = A(subagent_id="sa-5", parent="sa-1")
    e2 = made(home, other, "g2")
    cp.decide(other, [str(e2)], "keep", "output")
    cp.mark_finished(other)
    assert {e["path"] for e in cp.pending(root)} == {str(d), str(e2)}
    assert cp.decide(root, [str(d), str(e2)], "keep", "the final report")["ok"]
    assert cp.pending(root) == []


def test_a_parents_gate_lists_a_childs_keeps(home):
    root, child = A(), A(subagent_id="sa-1", goal="Write the report")
    d = made(home, child, "report")
    cp.decide(child, [str(d)], "keep", "the report the user asked for")
    cp.mark_finished(child)
    messages = []
    verdict = apply_stop_gates(root, {"role": "assistant", "content": "done"}, final_response="done",
                               messages=messages, conversation_history=[], pending_verification_response=None,
                               pending_verification_response_previewed=False)
    assert verdict.continue_turn
    text = messages[-1]["content"]
    assert str(d) in text and "the report the user asked for" in text and "Write the report" in text
    assert 'leftovers(action="delete"' in text
    # the parent decides: the gate is quiet
    assert tool(root, "keep", [str(d)], "the report, for the user")["ok"]
    assert cp.pending(root) == []


def test_keep_and_delete_redecide_an_earlier_keep(home):
    root, child = A(), A(subagent_id="sa-1")
    d, e = made(home, child, "a"), made(home, child, "b")
    cp.decide(child, [str(d), str(e)], "keep", "output")
    cp.mark_finished(child)
    assert tool(root, "keep", [str(d)], "now the release artifact")["ok"]
    dec = {x["path"]: x["decision"] for x in cp.load("chat-1")["entries"]}
    assert dec[str(d)]["reason"] == "now the release artifact" and dec[str(d)]["by"] == "chat-1"
    assert tool(root, "delete", [str(e)])["deleted"] == [str(e)] and not e.exists() and d.exists()


def test_a_keep_a_day_old_is_listed_again_at_the_next_final_answer(home):
    root = A()
    d, h, u = made(home, root, "old"), made(home, root, "handed"), made(home, root, "userkept")
    cp.decide(root, [str(d)], "keep", "the build output")
    cp.decide(root, [str(h)], "hand_over", "the user may want it")
    cp.decide(root, [str(u)], "keep", "the build output")
    data = cp.load("chat-1")
    for e in data["entries"]:  # made in an earlier session: a keep of this session never goes stale
        e["decision"]["time"], e["decision"]["session"] = time.time() - 25 * 3600, "an-earlier-session"
    cp._save("chat-1", data)
    cp.user_mark("chat-1", [str(u)], kept=True)
    assert [e["path"] for e in cp.pending(root)] == [str(d)]
    text = cp.notice_text(cp.pending(root), "chat-1")
    assert "kept" in text and "the build output" in text and "1d" in text
    assert tool(root, "keep", [str(d)], "still the output")["ok"]
    assert cp.pending(root) == []
    data = cp.load("chat-1")
    for e in data["entries"]:
        if e["path"] == str(d):
            e["decision"]["time"] = time.time() - 23 * 3600
    cp._save("chat-1", data)
    assert cp.pending(root) == []


def test_delete_refuses_what_could_hold_anything_not_agent_made(home, monkeypatch):
    root, child = A(), A(subagent_id="sa-1")
    outer = home / ".cache" / "outer"
    outer.mkdir()
    cp.record(root, [{"path": str(outer), "dir": True}], "terminal")
    inner = outer / "inner"
    inner.mkdir()
    # another lane's item inside the root's folder (a recorded child below a recorded parent is kept as a record
    # of its own only when the parent is not known to exist; force it)
    data = cp.load("chat-1")
    data["entries"].append({"path": str(inner), "by": "sa-9", "exists": True, "exact": True, "dir": True})
    data["tree"]["sa-9"] = "sa-8"
    data["tree"]["sa-8"] = "chat-1"
    cp._save("chat-1", data)
    out = tool(child, "delete", [str(outer)])
    assert out["unknown"] == [str(outer)]
    out = tool(root, "delete", [str(outer)])  # the root owns sa-9, so the item is in its scope
    assert out["deleted"] == [str(outer)] and not outer.exists()
    # not exact (a device report shared with another command)
    shared = home / ".cache" / "shared"
    shared.mkdir()
    cp.record(root, [{"path": str(shared), "dir": True, "exact": False}], "terminal")
    out = tool(root, "delete", [str(shared)])
    assert not out["ok"] and str(shared) in out["refused"] and shared.exists()
    # a path the user kept on the Leftovers page
    k = made(home, root, "usermine")
    cp.user_mark("chat-1", [str(k)], kept=True)
    out = tool(root, "delete", [str(k)])
    assert str(k) in out["refused"] and k.exists()
    # $HOME and the folders above it
    data = cp.load("chat-1")
    for p in (home, home.parent):
        data["entries"].append({"path": str(p), "by": "chat-1", "exists": True, "exact": True, "dir": True})
    cp._save("chat-1", data)
    out = tool(root, "delete", [str(home), str(home.parent), str(home / ".cache")])
    assert home.exists() and home.parent.exists() and not out["deleted"]


def test_a_running_subagents_items_are_not_deleted_by_its_parent(home, monkeypatch):
    root, child = A(), A(subagent_id="sa-1")
    d = made(home, child, "live")
    monkeypatch.setattr(cp, "_running_subagents", lambda: {"sa-1"})
    out = tool(root, "delete", [str(d)])
    assert str(d) in out["refused"] and d.exists()
    cp.mark_finished(child)
    monkeypatch.setattr(cp, "_running_subagents", set)
    assert tool(root, "delete", [str(d)])["deleted"] == [str(d)]


def test_a_git_worktree_is_removed_with_its_registration(home):
    repo = home / ".cache" / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q",
                    "--allow-empty", "-m", "i"], check=True)
    wt = home / ".cache" / "wt"
    subprocess.run(["git", "-C", str(repo), "worktree", "add", "-q", "--detach", str(wt)], check=True)
    root = A()
    cp.record(root, [{"path": str(wt), "dir": True}], "terminal")
    assert tool(root, "delete", [str(wt)])["deleted"] == [str(wt)] and not wt.exists()
    assert str(wt) not in subprocess.run(["git", "-C", str(repo), "worktree", "list"], capture_output=True,
                                         text=True, check=True).stdout


def test_the_tidy_review_is_an_injected_kind_and_names_the_items(home):
    assert LEFTOVERS_REVIEW in KINDS
    root, child = A(), A(subagent_id="sa-1")
    d = made(home, child, "r")
    cp.decide(child, [str(d)], "keep", "output")
    cp.mark_finished(child)
    req = cp.review_request("chat-1")
    assert req["kind"] == LEFTOVERS_REVIEW and str(d) in req["text"]
    assert "only" in req["text"] and "leftovers" in req["text"] and "report" in req["text"].lower()
    assert cp.review_request("chat-none") is None
    mine = made(home, root, "m")
    cp.decide(root, [str(mine)], "keep", "fresh")
    # a keep decided a minute ago is still reviewed on the user's request
    assert str(mine) in cp.review_request("chat-1")["text"]


def test_a_device_error_on_the_home_probe_is_reported_not_called_the_home_folder(home, monkeypatch):
    """A full disk makes ``printf $HOME`` fail on the device: the refusal says so and decides nothing."""
    root = A()
    d = made(home, root, "scratch")
    real = bash(home)

    def run(script):
        if script == 'printf %s "$HOME"':
            return 1, "bash: cannot create temp file: No space left on device"
        return real(script)

    monkeypatch.setattr(cp, "agent_run", lambda _agent: run)
    out = tool(root, "delete", [str(d)])
    why = out["refused"][str(d)]
    assert "No space left on device" in why and "is, or holds" not in why
    assert d.exists()
    assert "decision" not in next(e for e in cp.load("chat-1")["entries"] if e["path"] == str(d))


def test_a_subagent_ended_by_a_restart_is_not_running_and_its_items_delete(home):
    """The tree still lists a child that a restart ended with no final result; nothing live runs it."""
    root, child = A(), A(subagent_id="sa-restarted")
    d = made(home, child, "orphan")
    assert "sa-restarted" not in (cp.load("chat-1").get("finished") or [])
    assert tool(root, "delete", [str(d)])["deleted"] == [str(d)]


def _live_delegation(ad):
    with ad._records_lock:
        ad._records["deleg_leftover1"] = {"delegation_id": "deleg_leftover1", "status": "running",
                                          "session_key": "chat-1", "parent_session_id": "S-chat-1"}


def _end_delegation(ad):
    with ad._records_lock:
        ad._records.pop("deleg_leftover1", None)


def test_a_live_delegation_still_protects_a_subagent_carried_over_a_restart(home):
    from tools import async_delegation as ad
    root, child = A(), A(subagent_id="sa-carried")
    d = made(home, child, "carried")
    cp.mark_handed_off(child)  # the restart stopped it at a step boundary: the next gateway resumes it
    _live_delegation(ad)
    try:
        assert str(d) in tool(root, "delete", [str(d)])["refused"] and d.exists()
        cp.mark_running(child)  # resumed
        assert "sa-carried" not in (cp.load("chat-1").get("handed_off") or [])
    finally:
        _end_delegation(ad)


def test_another_childs_live_delegation_does_not_make_a_stopped_child_run(home):
    """A stopped child (no final result recorded, not handed off) is not running just because a sibling's
    delegation is: only the creating subagent itself counts."""
    from tools import async_delegation as ad
    root, stopped, other = A(), A(subagent_id="sa-stopped"), A(subagent_id="sa-handheld")
    d = made(home, stopped, "gba-target")
    made(home, other, "handheld")
    _live_delegation(ad)
    try:
        out = tool(root, "delete", [str(d)])
        assert out["deleted"] == [str(d)] and not out["refused"] and not d.exists()
    finally:
        _end_delegation(ad)


def test_every_item_the_tidy_prompt_lists_for_the_chat_can_be_decided_by_it(home):
    """A subagent whose parent subagent made nothing (so is not in the tree) still made the chat's item."""
    root, child = A(), A(subagent_id="sa-rebase", parent="sa-parent-never-recorded")
    d = made(home, child, "hx-rebase")
    request = cp.review_request("chat-1")
    assert str(d) in request["text"]
    assert any(e["path"] == str(d) for e in tool(root, "list")["entries"])
    assert tool(root, "keep", [str(d)], "work product")["decided"] == [str(d)]
    assert tool(root, "delete", [str(d)])["deleted"] == [str(d)]


def test_delete_of_path_removed_by_agent_settles_gone(home):
    a = A()
    d = made(home, a, "selfrm")
    import shutil
    shutil.rmtree(d)
    r = tool(a, "delete", [str(d)])
    assert r["ok"] is True and not r["refused"] and not r["unknown"], r
    assert cp.pending(a) == []
    assert tool(a, "list")["count"] == 0


def test_list_settles_vanished_path_as_gone(home):
    a = A()
    d = made(home, a, "selfrm2")
    import shutil
    shutil.rmtree(d)
    assert tool(a, "list")["count"] == 0
    assert cp.pending(a) == []
    e = next(x for x in cp.load(cp.chat_key(a))["entries"] if x["path"] == str(d))
    assert e["exists"] is False


def test_offline_probe_is_not_gone(home, monkeypatch):
    a = A()
    d = made(home, a, "offline")
    import shutil
    shutil.rmtree(d)
    def dead(script):
        raise OSError("device offline")
    monkeypatch.setattr(cp, "agent_run", lambda _a: dead)
    tool(a, "list")
    e = next(x for x in cp.load(cp.chat_key(a))["entries"] if x["path"] == str(d))
    assert e.get("exists", True) is True


def test_delete_after_refresh_marked_gone_clears(home):
    a = A()
    d = made(home, a, "refreshgone")
    import shutil
    shutil.rmtree(d)
    cp.refresh(a, bash(home), [e for e in cp.load(cp.chat_key(a))["entries"] if e["path"] == str(d)])
    r = tool(a, "delete", [str(d)])
    assert r["ok"] is True and not r["unknown"] and not r["refused"], r


def test_delete_uses_the_devices_own_remove_when_no_command_can_start(home, monkeypatch):
    """A full disk starts no command (every command needs a spool folder), so a delete that runs ``rm`` through the
    backend fails exactly when the user needs the space. The device plugin's file_remove needs no command."""
    import sys
    import types

    agent = A()
    d = made(home, agent, "big")
    asked = []

    def remove_for_session(session, path):
        asked.append((session, path))
        import shutil
        shutil.rmtree(path)
        return True

    def no_commands(script):
        if "rm -rf" in script:
            raise AssertionError("a command ran to delete: " + script)
        return bash(home)(script)

    monkeypatch.setitem(sys.modules, "hermes_device_core", types.SimpleNamespace(remove_for_session=remove_for_session))
    monkeypatch.setattr(cp, "agent_run", lambda _agent: no_commands)
    out = tool(agent, "delete", [str(d)])
    assert out["deleted"] == [str(d)], out
    assert out["methods"] == {str(d): "file_remove"}
    assert asked == [("chat-1", str(d))]
    assert not d.exists()


def test_a_device_that_cannot_remove_by_itself_falls_back_to_the_command(home, monkeypatch):
    import sys
    import types

    agent = A()
    d = made(home, agent, "old")
    monkeypatch.setitem(sys.modules, "hermes_device_core", types.SimpleNamespace(remove_for_session=lambda *_a: None))
    out = tool(agent, "delete", [str(d)])
    assert out["deleted"] == [str(d)], out
    assert out["methods"] == {str(d): "rm"}
    assert not d.exists()


def test_a_device_refusing_the_remove_keeps_the_entry_with_its_reason(home, monkeypatch):
    import sys
    import types

    agent = A()
    d = made(home, agent, "guarded")

    class BindError(Exception):
        message = "device pc refused to remove: the path holds the home folder"

    def refuse(*_a):
        raise BindError()

    monkeypatch.setitem(sys.modules, "hermes_device_core", types.SimpleNamespace(remove_for_session=refuse, BindError=BindError))
    out = tool(agent, "delete", [str(d)])
    assert out["deleted"] == []
    assert out["methods"] == {}
    assert "home folder" in out["refused"][str(d)], out
    assert d.exists()

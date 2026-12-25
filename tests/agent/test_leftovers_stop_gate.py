"""Before an agent reports done it is shown what it created that still exists (agent/turn_stop_gates.py), once
per turn, as Hermes' notice (never as the user's words). What is still undecided at the next final answer is
handed to the user as it is; nothing is deleted."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent.authorship import authorship_of
from agent.turn_stop_gates import apply_stop_gates
from tools import created_paths as cp


def _agent(subagent_id=None, parent=None, turn="turn-1"):
    return SimpleNamespace(
        session_id="S-1", _inherited_conversation_id="chat-1", _subagent_id=subagent_id,
        _parent_subagent_id=parent, _current_task_id="t-left", _current_turn_id=turn,
        _interim_content_was_streamed=lambda _text: False, _emit_interim_assistant_message=lambda _msg: None,
        _flush_messages_to_session_db=lambda *_a: None)


def _stop(agent, messages):
    return apply_stop_gates(agent, {"role": "assistant", "content": "done"}, final_response="done",
                            messages=messages, conversation_history=[], pending_verification_response=None,
                            pending_verification_response_previewed=False)


@pytest.fixture()
def work(tmp_path, monkeypatch):
    from tools.terminal_tool_lifecycle import cleanup_all_environments
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("HERMES_VERIFY_ON_STOP", "0")
    monkeypatch.setenv("HERMES_LEFTOVERS_ON_STOP", "1")
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setattr(cp, "_running_subagents", set)
    monkeypatch.setattr(cp, "refresh_soon", cp.refresh_now)
    root = tmp_path / "home" / ".cache"
    root.mkdir(parents=True)
    cleanup_all_environments()
    yield root
    cleanup_all_environments()


def test_notice_lists_what_still_exists_and_never_decides_for_the_agent(work):
    agent = _agent()
    kept, gone = work / "wt", work / "gone"
    kept.mkdir()
    (kept / "f").write_text("x" * 3000)
    cp.record(agent, [{"path": str(kept), "dir": True}, {"path": str(gone)}], "terminal", "git worktree add wt")
    messages = [{"role": "user", "content": "build it"}]

    verdict = _stop(agent, messages)
    assert verdict.continue_turn and verdict.final_response is None
    notice = messages[-1]
    assert notice["role"] == "user" and notice["content"].startswith(cp.NOTICE_TITLE), notice
    assert authorship_of(notice) == {"by": "hermes", "kind": "leftovers_gate"}
    assert f"{kept}/ (" in notice["content"] and str(gone) not in notice["content"]
    assert messages[-2]["content"] == "done"


def test_an_agent_that_ignores_the_list_is_asked_once_more_then_the_turn_ends(work, caplog):
    agent = _agent()
    (work / "wt").mkdir()
    cp.record(agent, [{"path": str(work / "wt"), "dir": True}], "terminal")
    messages = []
    with caplog.at_level("WARNING", logger="agent.turn_stop_gates"):
        verdict = _stop(agent, messages)
        assert verdict.continue_turn and verdict.final_response is None
        assert authorship_of(messages[-1]) == {"by": "hermes", "kind": "leftovers_gate"}
        # no change after the round: the gate never loops, the turn ends
        verdict = _stop(agent, messages)
        assert not verdict.continue_turn and verdict.final_response == "done"
    assert sum("letting the turn end" in r.message for r in caplog.records) == 1
    entry = cp.load("chat-1")["entries"][0]
    assert "decision" not in entry and cp.pending(agent)


def test_a_handed_over_item_ends_the_turn(work):
    agent = _agent()
    (work / "wt").mkdir()
    cp.record(agent, [{"path": str(work / "wt"), "dir": True}], "terminal")
    messages = []
    assert _stop(agent, messages).continue_turn
    cp.decide(agent, [str(work / "wt")], "hand_over", "a worktree the user may still want")
    verdict = _stop(agent, messages)
    assert not verdict.continue_turn and verdict.final_response == "done"
    decision = cp.load("chat-1")["entries"][0]["decision"]
    assert decision["action"] == "keep" and decision["handed_over"] is True


def test_no_card_text_says_the_agent_could_not_decide(work):
    agent = _agent()
    (work / "x").mkdir()
    cp.record(agent, [{"path": str(work / "x"), "dir": True}], "terminal")
    messages = []
    for _ in range(3):
        _stop(agent, messages)
    data = json.dumps(cp.load("chat-1"))
    assert "without deciding" not in data and "could not decide" not in data.lower()


class _Proc:
    def __init__(self, sid, owner):
        self.id, self.owner_task_id, self.exited = sid, owner, False


def test_a_subagent_waiting_on_its_own_job_is_not_finished(work):
    from tools.process_registry import process_registry as reg
    child = _agent("sa-0-wait")
    child._current_task_id = "sa-0-wait"
    tree = work / "hx-tidy"
    tree.mkdir()
    cp.record(child, [{"path": str(tree), "dir": True}], "terminal", "git worktree add hx-tidy")
    proc = _Proc("proc_ci_watch", "sa-0-wait")
    with reg._lock:
        reg._running[proc.id] = proc
    try:
        messages = []
        verdict = _stop(child, messages)
        assert not verdict.continue_turn and verdict.final_response == "done"
        assert messages == []
    finally:
        with reg._lock:
            reg._running.pop(proc.id, None)
    child._current_turn_id = "turn-2"
    for f in tree.iterdir():
        f.unlink()
    tree.rmdir()
    messages = []
    verdict = _stop(child, messages)
    assert not verdict.continue_turn and messages == []
    entry = cp.load("chat-1")["entries"][0]
    assert entry["exists"] is False and "decision" not in entry


def test_a_parent_with_a_live_subagent_is_not_finished(work, monkeypatch):
    from tools import approval_own_jobs
    root = _agent()
    (work / "r").mkdir()
    cp.record(root, [{"path": str(work / "r"), "dir": True}], "terminal")
    monkeypatch.setattr(approval_own_jobs, "_descendant_owners", lambda a: ({"sa-0-kid"}, {"sa-0-kid"}))
    assert not _stop(root, []).continue_turn
    monkeypatch.setattr(approval_own_jobs, "_descendant_owners", lambda a: (set(), set()))
    assert _stop(root, []).continue_turn


def test_deleted_and_decided_paths_end_the_turn(work):
    agent = _agent()
    scratch, product = work / "scratch", work / "product"
    scratch.mkdir()
    product.mkdir()
    cp.record(agent, [{"path": str(scratch), "dir": True}, {"path": str(product), "dir": True}], "terminal")
    messages = [{"role": "user", "content": "go"}]
    assert _stop(agent, messages).continue_turn
    scratch.rmdir()
    cp.decide(agent, [str(product)], "keep", "the build the user asked for")
    assert not _stop(agent, messages).continue_turn
    assert next(e for e in cp.load("chat-1")["entries"] if e["path"] == str(scratch))["exists"] is False


def test_a_subagent_sees_its_own_and_its_childrens_paths(work):
    child, grandchild, sibling = _agent("sa-1"), _agent("sa-2", parent="sa-1"), _agent("sa-3")
    grandchild._delegate_goal = "Profile the build"
    for who, name in ((child, "c"), (grandchild, "g"), (sibling, "s")):
        (work / name).mkdir()
        cp.record(who, [{"path": str(work / name), "dir": True}], "terminal")
        cp.mark_finished(who)
    messages = [{"role": "user", "content": "task"}]
    assert _stop(child, messages).continue_turn
    text = messages[-1]["content"]
    assert f"{work / 'c'}/" in text and f"{work / 'g'}/" in text and "by Profile the build" in text and "sa-2" not in text
    assert str(work / "s") not in text


def test_off_switch(work, monkeypatch):
    agent = _agent()
    (work / "a").mkdir()
    cp.record(agent, [{"path": str(work / "a"), "dir": True}], "terminal")
    monkeypatch.setenv("HERMES_LEFTOVERS_ON_STOP", "0")
    assert not _stop(agent, []).continue_turn


def test_nothing_created_means_no_notice(work):
    messages = [{"role": "user", "content": "hi"}]
    assert not _stop(_agent(), messages).continue_turn
    assert messages == [{"role": "user", "content": "hi"}]


def test_a_new_turn_asks_again(work):
    agent = _agent()
    (work / "a").mkdir()
    cp.record(agent, [{"path": str(work / "a"), "dir": True}], "terminal")
    messages = []
    assert _stop(agent, messages).continue_turn
    cp.record(agent, [{"path": str(work / "b")}], "terminal")
    (work / "b").write_text("b")
    agent._current_turn_id = "turn-2"
    assert _stop(agent, messages).continue_turn


def test_a_subagent_with_an_open_watch_is_not_finished_then_deletes_later(work):
    from tools.delegate_tool_wait import waits_of
    child = _agent("sa-0-roll")
    tree = work / "hx-upload"
    (tree / "talaria").mkdir(parents=True)
    cp.record(child, [{"path": str(tree), "dir": True}], "terminal", "git -C x worktree add hx-upload/talaria")
    waits_of(child).append({"session_id": "proc_roll", "command": "roll.sh", "note": "", "since": 0, "deadline": 9e9})
    messages = []
    assert not _stop(child, messages).continue_turn and messages == []
    waits_of(child).clear()
    (tree / "talaria").rmdir()
    tree.rmdir()
    child._current_turn_id = "turn-2"
    assert not _stop(child, messages).continue_turn and messages == []


def test_a_temporary_keep_at_the_real_finish_resumes_the_agent(work):
    agent = _agent()
    (work / "up").mkdir()
    cp.record(agent, [{"path": str(work / "up"), "dir": True}], "terminal")
    data = cp.load("chat-1")
    data["entries"][0]["decision"] = {"action": "keep", "reason": "needed until the rollout finishes"}
    cp._save("chat-1", data)
    messages = []
    assert _stop(agent, messages).continue_turn
    assert "not a decision" in messages[-1]["content"]


def test_a_parent_never_hears_of_a_running_subagents_paths(work):
    root, kid = _agent(), _agent("sa-0-472a75b5")
    (work / "hx-agentsend").mkdir()
    cp.record(kid, [{"path": str(work / "hx-agentsend"), "dir": True}], "terminal")
    messages = [{"role": "user", "content": "go"}]
    assert not _stop(root, messages).continue_turn
    assert len(messages) == 1


class _Unit:
    def __init__(self):
        import threading
        self.done, self.delivered, self.handed_off = threading.Event(), False, False


def test_no_notice_while_a_subagent_of_the_agent_is_live(work):
    from tools.delegate_tool_subunits import UNITS_ATTR
    root = _agent()
    (work / "own").mkdir()
    cp.record(root, [{"path": str(work / "own"), "dir": True}], "terminal")
    unit = _Unit()
    setattr(root, UNITS_ATTR, [unit])
    messages = []
    assert not _stop(root, messages).continue_turn and messages == []
    unit.done.set()
    assert not _stop(root, messages).continue_turn and messages == []
    unit.delivered = True
    assert _stop(root, messages).continue_turn and messages[-1]["content"].startswith(cp.NOTICE_TITLE)


def test_the_notice_never_asks_for_the_answer_the_user_already_got(work):
    """The answer that triggered the gate is already shown (interim); asking for 'your final answer again' made
    the model restate the whole reply, so the user saw it twice (weather chat, 2026-12-06)."""
    agent = _agent()
    (work / "x").mkdir()
    cp.record(agent, [{"path": str(work / "x"), "dir": True}], "terminal")
    for attempt in (1, 2):
        text = cp.notice_text(cp.pending(agent), "S-1", attempt=attempt)
        assert "final answer again" not in text and "answer again" not in text, text
        assert "already" in text and "do not repeat" in text.lower(), text


def _stop_with(agent, messages, text):
    return apply_stop_gates(agent, {"role": "assistant", "content": text}, final_response=text,
                            messages=messages, conversation_history=[], pending_verification_response=None,
                            pending_verification_response_previewed=False)


REPORT = "## Findings\n- cause: X\n- fix: pushed as abc123\n" + "detail " * 39 + "detail"


def test_a_subagents_report_survives_the_cleanup_reply_after_the_gate(work):
    """Tonight's sequence: report, gate asks to decide, the child deletes and answers with one sentence."""
    child = _agent("sa-0-report")
    child._current_task_id = "sa-0-report"
    tree = work / "hx-skillscan"
    tree.mkdir()
    cp.record(child, [{"path": str(tree), "dir": True}], "terminal", "git worktree add hx-skillscan")
    messages = []
    first = _stop_with(child, messages, REPORT)
    assert first.continue_turn
    cp.decide(child, [str(tree)], "delete", "done")
    tree.rmdir()
    last = _stop_with(child, messages, "Deleted ~/.cache/hx-skillscan/; the commits are already on main.")
    assert not last.continue_turn
    assert last.final_response.startswith(REPORT)
    assert last.final_response.endswith("the commits are already on main.")


def test_report_survives_several_gate_rounds_and_is_not_duplicated(work):
    child = _agent("sa-0-rounds")
    child._current_task_id = "sa-0-rounds"
    (work / "w").mkdir()
    cp.record(child, [{"path": str(work / "w"), "dir": True}], "terminal")
    messages = []
    assert _stop_with(child, messages, REPORT).continue_turn
    (work / "w3").mkdir()  # something changed since the first round, so the gate asks again
    cp.record(child, [{"path": str(work / "w3"), "dir": True}], "terminal")
    assert _stop_with(child, messages, "ok, I will decide now").continue_turn
    cp.decide(child, [str(work / "w"), str(work / "w3")], "hand_over", "worktree")
    last = _stop_with(child, messages, "Handed over the worktree.")
    assert last.final_response == REPORT + "\n\nok, I will decide now\n\nHanded over the worktree."
    # a final answer that already contains the report is not doubled
    child._current_turn_id = "turn-2"
    (work / "w2").mkdir()
    cp.record(child, [{"path": str(work / "w2"), "dir": True}], "terminal")
    assert _stop_with(child, [], REPORT).continue_turn
    cp.decide(child, [str(work / "w2")], "hand_over", "worktree")
    assert _stop_with(child, [], REPORT + "\nAlso handed over.").final_response == REPORT + "\nAlso handed over."


def test_a_main_chat_agent_keeps_its_own_final_answer(work):
    """The user already saw the interim answer; only a subagent's returned summary is the deliverable."""
    agent = _agent()
    (work / "m").mkdir()
    cp.record(agent, [{"path": str(work / "m"), "dir": True}], "terminal")
    assert _stop_with(agent, [], REPORT).continue_turn
    cp.decide(agent, [str(work / "m")], "hand_over", "worktree")
    assert _stop_with(agent, [], "Handed over.").final_response == "Handed over."


def test_a_schema_child_returns_its_valid_json_not_the_cleanup_reply(work):
    child = _agent("sa-0-schema")
    child._current_task_id = "sa-0-schema"
    child._delegate_output_schema = {"type": "object", "required": ["ok"]}
    (work / "s").mkdir()
    cp.record(child, [{"path": str(work / "s"), "dir": True}], "terminal")
    assert _stop_with(child, [], '{"ok": true}').continue_turn
    cp.decide(child, [str(work / "s")], "hand_over", "worktree")
    assert _stop_with(child, [], "Handed over.").final_response == '{"ok": true}'


def test_a_new_turn_forgets_the_held_report(work):
    child = _agent("sa-0-turns")
    child._current_task_id = "sa-0-turns"
    (work / "t").mkdir()
    cp.record(child, [{"path": str(work / "t"), "dir": True}], "terminal")
    assert _stop_with(child, [], REPORT).continue_turn
    child._current_turn_id = "turn-2"
    cp.decide(child, [str(work / "t")], "hand_over", "worktree")
    assert _stop_with(child, [], "Next turn answer.").final_response == "Next turn answer."


def test_handover_with_a_deferring_reason_is_final_and_never_listed_again(work):
    child = _agent("sa-0-loop")
    child._current_task_id = "sa-0-loop"
    root = _agent()
    (work / "fig").mkdir()
    cp.record(child, [{"path": str(work / "fig"), "dir": True}], "terminal")
    for _ in range(3):  # the same hand-over again is a no-op
        assert cp.decide(child, [str(work / "fig")], "hand_over", "figures; the user may look until Friday")["ok"]
    assert not cp.pending(child)
    assert not _stop(child, []).continue_turn
    data = cp.load("chat-1")
    data["finished"] = ["sa-0-loop"]
    cp._save("chat-1", data)
    assert not cp.pending(root)
    assert not _stop(root, []).continue_turn


def test_keep_naming_the_work_product_is_accepted(work):
    agent = _agent()
    (work / "out").mkdir()
    cp.record(agent, [{"path": str(work / "out"), "dir": True}], "terminal")
    assert not cp.decide(agent, [str(work / "out")], "keep", "needed until Friday")["ok"]
    assert cp.decide(agent, [str(work / "out")], "keep", "the work product, used until Friday")["ok"]
    assert not cp.pending(agent)

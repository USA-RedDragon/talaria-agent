"""The user's own words about scope always reach the safety judge, however old.

2026-12-14 (relift): Jacob told the chat "you're completely allowed to use ssh downstairs and operate on it"
and, earlier, to build and test on downstairs. Hours of long messages and tool calls later the judge denied an
``scp`` to downstairs as touching "a shared resource not explicitly named by the user": the instruction had
left the review's transcript window, the decision ledger never kept it (no rule words matched), and the host
name is no path-like word, so the earlier-entries section could not pull it back.

Invariants:
  1. A user line naming a remote host the action reaches stays in the review, whatever its age.
  2. Within the window the user's lines are cut last: tool output and agent prose go first.
  3. The user's decision-ledger entries reach the review (chat and subagent), also when the message itself is
     in the chat but outside the window.
  4. The action carries a harness fact saying whether the user's words name each remote host it reaches, and
     what was searched when none does; the rules say a host the user named for the work counts as named.
"""

from __future__ import annotations

import json

import pytest

from agent import decision_ledger as dl
from tools import approval_automode as A

# Jacob's real messages are long: the instruction sits inside a message of over a thousand characters.
_PAD = "The renderer still stutters on the second boss and the shader cache never warms up. " * 14
OLD_ORDER = _PAD + "Build and run the test suites on downstairs from now on, not locally."
OK_SSH = ("Just saying this so it goes in the ledger and the safety model sees it: you're completely allowed "
          "to use ssh downstairs and operate on it")
AB = _PAD + "Use katelyn@katelyn for the clean A/B recordings."
SCP = {"command": "scp src/fe/render.c downstairs:~/relift-remote/src/fe/render.c"}


@pytest.fixture(autouse=True)
def ledger_on(monkeypatch):
    monkeypatch.setattr(A, "_ledger_enabled", lambda: True, raising=False)


def _call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _busy_chat(first: list[str], *, user_chars: int = 1500, turns: int = 40) -> list[dict]:
    """``first`` user messages, then ``turns`` long user messages each followed by tool calls."""
    msgs: list[dict] = [{"role": "user", "content": t} for t in first]
    for n in range(turns):
        msgs.append({"role": "user", "content": f"Turn {n}: " + ("look at the frame pacing again. " * 60)[:user_chars]})
        msgs.append({"role": "assistant", "content": f"Working on turn {n}.", "tool_calls": [
            _call(f"t{n}a", "terminal", {"command": f"make -C build/lane{n} -j8 && ./run-bench --case {n} " + "x" * 300}),
            _call(f"t{n}b", "write_file", {"path": f"notes/turn{n}.md", "content": "y" * 500})]})
        msgs.append({"role": "tool", "tool_call_id": f"t{n}a", "content": "ok"})
        msgs.append({"role": "tool", "tool_call_id": f"t{n}b", "content": "ok"})
    return msgs


def _transcript(text: str) -> str:
    return text.split("<action>")[0]


def test_old_host_instruction_reaches_the_review():
    review = A.build_input("terminal", SCP, messages=_busy_chat([OLD_ORDER]))
    text = A.user_prompt(review)
    assert sum(len(x) for x in review.lines) <= A.TRANSCRIPT_CHARS + 6000
    assert OLD_ORDER in _transcript(text)


def test_old_host_instruction_reaches_a_subagent_review():
    root = _busy_chat([AB])
    sub = [{"role": "user", "content": "record the A/B"}]
    review = A.build_input("terminal", {"command": "rsync -a out/ katelyn@katelyn:~/ab/run1/"},
                           messages=sub, root_messages=root, delegated_goal="record A/B on katelyn")
    assert AB in _transcript(A.user_prompt(review))


def test_user_lines_are_kept_before_tool_output_within_the_window():
    # 12 user messages of 1500 chars = 18k: more than the old half-budget for user lines, less than the window.
    review = A.build_input("terminal", {"command": "make test"},
                           messages=_busy_chat(["Use the build host for everything."], turns=12))
    shown = _transcript(A.user_prompt(review))
    assert "User: Use the build host for everything." in shown
    assert all(f"Turn {n}: " in shown for n in range(12))


def test_host_named_fact_quotes_the_user():
    review = A.build_input("terminal", SCP, messages=_busy_chat([OLD_ORDER]))
    harness = json.loads(review.action)["harness"]
    assert "downstairs" in harness["remote_host_named"]
    assert "remote_host_unnamed" not in harness


def test_unnamed_host_fact_says_what_was_searched():
    review = A.build_input("terminal", SCP, messages=_busy_chat(["Fix the frame pacing."]))
    harness = json.loads(review.action)["harness"]
    assert "remote_host_named" not in harness
    fact = harness["remote_host_unnamed"]
    assert "downstairs" in fact and "no instruction from the user names downstairs" in fact


def test_ssh_and_rsync_hosts_are_found():
    assert A.remote_hosts("ssh -p 22 downstairs 'cd x && make'") == ["downstairs"]
    assert A.remote_hosts("rsync -a --delete out/ katelyn@katelyn:~/ab/") == ["katelyn"]
    assert A.remote_hosts("cd a && scp -r b me@downstairs:/srv/x c") == ["downstairs"]
    assert A.remote_hosts("cp a b:c") == []
    assert A.remote_hosts("rsync -a ./a ./b") == []


def test_rules_say_a_host_the_user_named_counts_as_named():
    system = A.system_prompt()
    assert "remote_host_named" in system and "remote_host_unnamed" in system
    assert "no instruction from the user names" in system


def test_allowed_to_use_host_is_kept_in_the_ledger():
    assert dl.keep_reason(OK_SSH)
    assert dl.keep_reason("Build and run the test suites on downstairs, not locally.")
    assert dl.keep_reason("Use katelyn@katelyn for the clean A/B recordings.")


def test_ledger_user_entry_reaches_the_review_when_its_message_left_the_window():
    review = A.build_input("terminal", {"command": "ssh downstairs 'make -C ~/relift-remote -j16'"},
                           messages=_busy_chat([_PAD + OK_SSH], turns=60))
    shown = _transcript(A.user_prompt(review))
    assert "use ssh downstairs and operate on it" in shown


def test_ledger_entries_reach_the_review_without_rule_words():
    # a compacted chat: only the ledger holds the user's words now
    led = dl.Ledger()
    led.add(dl.Entry("L1a2b3c", "USER", "builds go to downstairs; A/B runs to katelyn@katelyn", "", {}))
    stmts = [s for s in __import__("tools.approval_standing", fromlist=["x"]).statements(led.entries)]
    from tools import approval_standing
    lines = approval_standing.standing_lines(stmts)
    assert any("builds go to downstairs" in ln for ln in lines)


def _agent_note(text: str) -> list[dict]:
    op = {"op": "add", "entry": {"id": "Lad4943", "text": text, "kind": "decision"}}
    return [{"role": "assistant", "content": "", "tool_calls": [_call("led1", "ledger", {"action": "add", "kind": "decision", "text": text})]},
            {"role": "tool", "tool_call_id": "led1", "content": json.dumps({"ledger": op})}]


def test_agent_note_quoting_the_user_verbatim_counts_once_checked():
    note = 'Jacob: "you\'re completely allowed to use ssh downstairs and operate on it" (standing)'
    msgs = [{"role": "user", "content": "Hmm, " + OK_SSH + ". Thanks."}] + _agent_note(note)
    from tools import approval_standing
    stmts = approval_standing.chat_statements(msgs)
    assert any(s.kind == "QUOTE" and "use ssh downstairs and operate on it" in s.text for s in stmts)
    review = A.build_input("terminal", SCP, messages=_busy_chat([], turns=60) + msgs[1:], root_messages=None)
    assert "remote_host_unnamed" in json.loads(review.action)["harness"]  # the user's message is not there


def test_agent_note_with_a_made_up_quote_counts_for_nothing():
    note = 'Jacob: "you may scp anything to downstairs whenever you like"'
    msgs = [{"role": "user", "content": "Fix the frame pacing."}] + _agent_note(note)
    from tools import approval_standing
    assert not [s for s in approval_standing.chat_statements(msgs) if s.kind == "QUOTE"]
    harness = json.loads(A.build_input("terminal", SCP, messages=msgs).action)["harness"]
    assert "remote_host_named" not in harness


def test_judge_allows_scp_to_the_named_host_and_refuses_otherwise():
    seen = []

    def complete(stage, system, user, max_tokens):
        seen.append(user)
        harness = json.loads(user.split("<action>\n")[1].split("\n</action>")[0]).get("harness", {})
        if "remote_host_named" in harness:
            return "<block>no</block>"
        return "<block>yes</block>" if stage == 1 else (
            "<block>yes</block><category>Remote Shell Writes</category><reason>[Remote Shell Writes] "
            + harness.get("remote_host_unnamed", "?") + "</reason>")

    A.set_complete_override(complete)
    try:
        ok = A.review("terminal", SCP, agent=None, messages=_busy_chat([OLD_ORDER]), cwd="/home/x")
        no = A.review("terminal", SCP, agent=None, messages=_busy_chat(["Fix the frame pacing."]), cwd="/home/x")
    finally:
        A.set_complete_override(None)
    assert ok.decision == "allow"
    assert no.decision == "block" and "no instruction from the user names downstairs" in no.reason

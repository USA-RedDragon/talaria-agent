"""Every user-role row Hermes stores says who wrote it (agent/authorship.py): the person, or Hermes and what.

A client may show only what the person typed as their message. These tests fail when a code path stores a
user-role row without ``display_metadata.authorship`` (a scan of the call sites that write such rows, and the
store's own refusal in strict mode), and pin the authorship of each kind of row Hermes writes itself.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import authorship as A
from persistence.conversation.messages import NewMessage
from tests.fixtures.legacy_seed import append_message, create_session, owner_store

ROOT = Path(__file__).resolve().parents[2]
_SKIP_DIRS = {"tests", "evals", "website", "optional-skills", "skills", "scripts", "node_modules", ".venv", "apps",
              "web", "ui-tui", "tests-js", "docker", "nix"}


def _sources():
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT)
        if rel.parts[0] in _SKIP_DIRS or "tests" in rel.parts or any(part.startswith(".") for part in rel.parts):
            continue
        yield rel, ast.parse(path.read_text(encoding="utf-8"), filename=str(rel))


def _keywords(call):
    return {kw.arg for kw in call.keywords}


def _is_user_dict(node):
    if not isinstance(node, ast.Dict):
        return False
    return any(isinstance(k, ast.Constant) and k.value == "role" and isinstance(v, ast.Constant) and v.value == "user"
               for k, v in zip(node.keys, node.values))


def _dict_has(node, key):
    return any(k is None or (isinstance(k, ast.Constant) and k.value == key) for k in node.keys)


def _name(func):
    return func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""


def _is_admissions_verb(node):
    """``<store>.admissions.steer``: the storage verb that marks an admission steered, not an agent's steer."""
    owner = node.value
    return (isinstance(owner, ast.Name) and owner.id == "admissions") or (
        isinstance(owner, ast.Attribute) and owner.attr == "admissions")


# Calls that look at a method without calling it.
_INTROSPECTION = {"call_steer", "_accepts_keyword", "signature", "getattr", "callable", "hasattr", "isinstance"}


def _unstamped_user_dict_names(tree):
    """Names bound to a user-role dict literal with no display_metadata, per function: ``entry = {"role": "user",
    ...}`` handed to a writer by name must have its metadata set before (a subscript assignment) or in the literal."""
    bad = {}
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        names = {}
        for node in ast.walk(fn):
            if isinstance(node, ast.Assign) and _is_user_dict(node.value) and not _dict_has(node.value, "display_metadata"):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        names[target.id] = node.lineno
        for node in ast.walk(fn):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                            and isinstance(target.slice, ast.Constant) and target.slice.value == "display_metadata"):
                        names.pop(target.value.id, None)
        for name, line in names.items():
            bad.setdefault(fn, {})[name] = line
    return bad


def _offenders():
    """Call sites that write a user-role row (or hand text to a turn that becomes one) without authorship."""
    found = []
    for rel, tree in _sources():
        for fn, names in _unstamped_user_dict_names(tree).items():
            for node in ast.walk(fn):
                if (isinstance(node, ast.Call) and _name(node.func) in {"append_to_transcript", "append_message"}
                        and any(isinstance(a, ast.Name) and a.id in names for a in node.args)):
                    found.append(f"{rel}:{node.lineno} user-row dict handed to {_name(node.func)}() without authorship")
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name, kws, where = _name(node.func), _keywords(node), f"{rel}:{node.lineno}"
            if None in kws:  # **kwargs: the caller builds them; checked where they are built
                continue
            if name == "append_message" and isinstance(node.func, ast.Attribute):
                role = next((kw.value for kw in node.keywords if kw.arg == "role"), None)
                if role is None and len(node.args) > 1:
                    role = node.args[1]
                if (isinstance(role, ast.Constant) and role.value == "user"
                        and not kws & {"authorship", "display_metadata"}):
                    found.append(f"{where} SessionDB.append_message of a user row without authorship")
            elif name == "append_message" and len(node.args) > 1 and _is_user_dict(node.args[1]):
                if not _dict_has(node.args[1], "display_metadata"):
                    found.append(f"{where} transcript append of a user row without authorship")
            elif name == "NewMessage":
                role = next((kw.value for kw in node.keywords if kw.arg == "role"), None)
                if (isinstance(role, ast.Constant) and role.value == "user"
                        and not kws & {"authorship", "display_metadata"}):
                    found.append(f"{where} NewMessage of a user row without authorship")
            elif name == "_run_prompt_submit":
                # The TUI gateway's turn entry: a turn Hermes starts by itself (goal, heartbeat, loop tick) must say so.
                if not kws & {"user_authorship", "display_kind"}:
                    found.append(f"{where} _run_prompt_submit() without user_authorship or display_kind")
            elif name == "_dispatch_followup_turn":
                if "user_authorship" not in kws:
                    found.append(f"{where} _dispatch_followup_turn() without user_authorship")
            elif name == "append_to_transcript" and len(node.args) > 1 and _is_user_dict(node.args[1]):
                if not _dict_has(node.args[1], "display_metadata"):
                    found.append(f"{where} append_to_transcript of a user row without authorship")
            elif name == "steer" and isinstance(node.func, ast.Attribute) and node.args:
                if "authorship" not in kws:
                    found.append(f"{where} steer() without authorship (use agent.authorship.call_steer)")
            elif name in {"steer_subagent", "steer_record_locked", "steer_outcome"} and "authorship" not in kws \
                    and len(node.args) < 3:
                found.append(f"{where} {name}() without authorship")
            elif name == "run_conversation" and isinstance(node.func, ast.Attribute):
                if not kws & {"user_authorship", "persist_user_display_metadata"}:
                    found.append(f"{where} run_conversation() without user_authorship")
            elif name not in _INTROSPECTION and any(isinstance(a, ast.Attribute) and a.attr in {"run_conversation", "steer"}
                                              and not _is_admissions_verb(a) for a in node.args):
                # The method handed to an executor or a wrapper: its call's keywords must name the author.
                if not kws & {"user_authorship", "authorship"}:
                    found.append(f"{where} run_conversation/steer handed to {name}() without authorship")
    return found


# A transcript helper that receives the row from its caller, or a forwarder that passes the caller's kwargs.
_ALLOWED = {
    "agent/turn_facade.py run_conversation()",  # the forwarder: user_authorship rides its own parameter
}


def test_every_user_row_write_names_its_author():
    offenders = [o for o in _offenders()
                 if not any(o.startswith(a.split(" ", 1)[0]) and a.split(" ", 1)[1] in o for a in _ALLOWED)]
    assert not offenders, "user-role rows written without authorship:\n" + "\n".join(offenders)


def test_the_scan_sees_a_bare_write(tmp_path, monkeypatch):
    bad = ("db" ".append_message(sid, 'user', content='x')\n"
           "append_message(messages, {'role': 'user', 'content': 'x'})\n"
           "agent.steer('x')\n"
           "agent.run_conversation('x')\n"
           "pool.submit(ctx.run, agent.run_conversation, 'x')\n")
    bad += ("NewMessage(role='user', content='x')\n"
            "_run_prompt_submit(rid, sid, session, 'goal text')\n"
            "_dispatch_followup_turn(rid, sid, session, 'goal text', 'goal')\n"
            "store.append_to_transcript(sid, {'role': 'user', 'content': 'x'})\n"
            "def observe(store):\n"
            "    entry = {'role': 'user', 'content': 'x'}\n"
            "    store.append_to_transcript(sid, entry)\n")
    (tmp_path / "bad.py").write_text(bad)
    monkeypatch.setattr(sys.modules[__name__], "ROOT", tmp_path)
    assert len(_offenders()) == 10
    good = ("NewMessage(role='user', content='x', display_metadata={})\n"
            "_run_prompt_submit(rid, sid, session, 'x', user_authorship=typed())\n"
            "_dispatch_followup_turn(rid, sid, session, 'x', 'goal', user_authorship=injected(GOAL))\n"
            "def observe(store):\n"
            "    entry = {'role': 'user', 'content': 'x'}\n"
            "    entry['display_metadata'] = {}\n"
            "    store.append_to_transcript(sid, entry)\n")
    (tmp_path / "bad.py").write_text(good)
    assert _offenders() == []


def _goal_continuation_gaps(tree):
    """A goal turn Hermes queues must say who wrote it: a function that puts an event on the adapter FIFO
    (``_enqueue_fifo``) assigns its ``_authorship``, and a producer wake (``admit_route_wake``) names a producer
    whose kind ``gateway/session_authorship.py`` knows."""
    from gateway.session_authorship import _PRODUCER_KINDS
    gaps = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)]
        if any(_name(c.func) == "_enqueue_fifo" for c in calls) and not any(
                isinstance(n, ast.Attribute) and n.attr == "_authorship" and isinstance(n.ctx, ast.Store)
                for n in ast.walk(fn)):
            gaps.append(f"{fn.name}() queues a goal turn on the FIFO without _authorship")
        for call in calls:
            if _name(call.func) == "admit_route_wake":
                producer = call.args[4] if len(call.args) > 4 else None
                if not (isinstance(producer, ast.Constant) and producer.value in _PRODUCER_KINDS):
                    gaps.append(f"{fn.name}() admits a wake whose producer has no authorship kind")
    return gaps


def test_the_goal_continuation_call_sites_name_hermes_as_author():
    checked = 0
    for rel in ("gateway/run_goals.py", "gateway/session_commands.py"):
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        assert _goal_continuation_gaps(tree) == [], rel
        checked += sum(isinstance(n, ast.Call) and _name(n.func) in {"_enqueue_fifo", "admit_route_wake"}
                       for n in ast.walk(tree))
    assert checked >= 3  # run_goals' wake and FIFO fallback, the /goal command's admission


def test_the_goal_scan_sees_an_unattributed_continuation():
    bad = ast.parse("def go(self):\n    self._enqueue_fifo(k, event, adapter)\n"
                    "async def wake(self):\n    await admit_route_wake(r, a, s, text, 'mystery')\n")
    assert len(_goal_continuation_gaps(bad)) == 2
    good = ast.parse("def go(self):\n    event._authorship = injected(GOAL)\n    self._enqueue_fifo(k, event, adapter)\n"
                     "async def wake(self):\n    await admit_route_wake(r, a, s, text, 'goal-continuation')\n")
    assert _goal_continuation_gaps(good) == []


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    store = owner_store(tmp_path / "home")
    create_session(store, "s", source="cli")
    yield store
    store.close()


def _stored(db, session_id="s"):
    from tests.fixtures.storage_read import conversation
    return [m for m in conversation(db, session_id) if m["role"] == "user"]


def _meta(row):
    meta = row.get("display_metadata")
    return json.loads(meta) if isinstance(meta, str) else (meta or {})


def test_strict_store_refuses_a_user_row_without_authorship(db, monkeypatch):
    monkeypatch.setenv(A.STRICT_ENV, "1")
    with pytest.raises(A.AuthorshipMissing):
        db.messages.append("s", NewMessage.from_live({"role": "user", "content": "who wrote me?"}))
    with pytest.raises(A.AuthorshipMissing):
        db.messages.append_batch("s", [NewMessage.from_live({"role": "user", "content": "nor me"})])
    append_message(db, "s", "user", content="hi", authorship=A.typed())
    append_message(db, "s", "assistant", content="no authorship needed")


def test_lenient_store_stores_an_unattributed_row_as_hermes(db, monkeypatch):
    monkeypatch.delenv(A.STRICT_ENV, raising=False)
    db.messages.append("s", NewMessage.from_live({"role": "user", "content": "[IMPORTANT: something Hermes wrote]"}))
    assert _meta(_stored(db)[0])["authorship"] == {"by": "hermes", "kind": "unattributed"}


def test_typed_text_equal_to_content_is_not_repeated(db):
    append_message(db, "s", "user", content="plain", authorship=A.typed("plain"))
    append_message(db, "s", "user", content="typed\n\n[note for the model]", authorship=A.typed("typed"))
    rows = _stored(db)
    assert _meta(rows[0])["authorship"] == {"by": "user"}
    assert _meta(rows[1])["authorship"] == {"by": "user", "typed_text": "typed"}


def test_old_rows_keep_no_authorship(db, monkeypatch):
    monkeypatch.setenv(A.STRICT_ENV, "1")
    append_message(db, "s", "user", content="fresh", authorship=A.typed())
    copy = {"role": "user", "content": "written before authorship", "message_uid": "0123456789abcdef0123456789abcdef"}
    db.messages.append_batch("s", [NewMessage.from_live(copy)])
    assert "authorship" not in _meta(_stored(db)[-1])


def _admission(text, **payload):
    return {"request_id": payload.pop("request_id", "hub:1"), "payload": {"text": text, **payload}}


BATCH = ("[IMPORTANT: 2 background process results arrived while this session was busy. Treat them as one batch "
         "and give one consolidated response; preserve failures and actionable results.]")


@pytest.mark.parametrize("row,want", [
    (_admission("hello"), {"by": "user", "typed_text": "hello"}),
    (_admission("x", display_v1={"kind": "hidden"}), {"by": "hermes", "kind": "hidden"}),
    (_admission("[Agent message am_0123456789abcdef from build]\nhi", display_v1={"injected": "agent_message"}),
     {"by": "hermes", "kind": "agent_message"}),
    (_admission(BATCH + "\n\nproc a done\n\nproc b done", request_id='["completion","k","1"]', local_automation_v1={
        "identity": '["completion","k","1"]', "identities": ['["completion","a","1"]', '["completion","b","2"]']}),
     {"by": "hermes", "kind": "batch_header"}),
    (_admission("proc done", local_automation_v1={"identity": '["completion","k","1"]'}),
     {"by": "hermes", "kind": "process_notice"}),
    (_admission("[ASYNC DELEGATION ...]", local_automation_v1={"identity": '["async_delegation","d",""]'}),
     {"by": "hermes", "kind": "subagent_result"}),
    (_admission("job output", local_automation_v1={"identity": '["cron","k","u"]'}), {"by": "hermes", "kind": "cron"}),
    (_admission("still running", local_automation_v1={"identity": '["heartbeat","p","e"]', "heartbeat": True}),
     {"by": "hermes", "kind": "heartbeat"}),
    (_admission("plugin text", local_automation_v1={"identity": '["plugin","p","k","u"]'}),
     {"by": "hermes", "kind": "plugin"}),
    (_admission("continue", local_automation_v1={"identity": '["goal-continuation","k","u"]'}),
     {"by": "hermes", "kind": "goal"}),
    (_admission("task", kanban_card_v1={}), {"by": "hermes", "kind": "kanban"}),
])
def test_admission_authorship_by_kind(row, want):
    from gateway.session_authorship import admission_authorship
    assert admission_authorship(row) == want


def test_folded_completions_carry_the_batch_header_kind():
    from gateway.session_automation import _fold_completion
    from gateway.session_authorship import event_authorship
    event = SimpleNamespace(text="proc b done", internal=True, metadata={"automation_identities": [
        '["completion","b","2"]']}, message_id="m")
    waiting = {"request_id": '["completion","a","1"]', "payload": {"text": "proc a done", "local_automation_v1": {
        "identity": '["completion","a","1"]'}}}
    _fold_completion(event, waiting, '["completion","b","2"]')
    assert event.text.startswith("[IMPORTANT: 2 background process results")
    assert event_authorship(event) == {"by": "hermes", "kind": "batch_header"}


def test_injected_kind_is_committed_and_checked():
    from gateway.session_display import admit_display, restore_display
    from persistence.core.errors import AuthorityRefusal
    assert admit_display({"injected_kind": "agent_message"}) == {"display_v1": {"injected": "agent_message"}}
    assert restore_display({"injected": "agent_message"}) == {"injected": "agent_message"}
    for bad in ("user", "unattributed", "made_up"):
        with pytest.raises(AuthorityRefusal):
            admit_display({"injected_kind": bad})


def _agent():
    from agent.interrupt_control import InterruptControlMixin
    agent = type("A", (InterruptControlMixin,), {})()
    import threading
    agent._pending_steer, agent._pending_steer_lock = None, threading.Lock()
    agent._interrupt_requested = False
    return agent


def test_steer_rows_keep_the_typed_words_and_mark_injected_text():
    from agent.prompt_builder import STEER_MARKER_OPEN, steer_user_rows
    agent = _agent()
    agent.steer("go left", authorship=A.typed())
    text = agent._drain_pending_steer()
    (row,) = steer_user_rows(agent, text)
    assert row["display_metadata"]["authorship"] == {"by": "user", "typed_text": "go left"}

    agent.steer("[Agent message am_0123456789abcdef from build]\nhi", authorship=A.injected(A.AGENT_MESSAGE))
    (row,) = steer_user_rows(agent, agent._drain_pending_steer())
    assert row["display_metadata"]["authorship"] == {"by": "hermes", "kind": "agent_message"}

    agent.steer("mine", authorship=A.typed())
    agent.steer("[Agent message am_0123456789abcdef from build]\nhi", authorship=A.injected(A.AGENT_MESSAGE))
    agent.steer("new direction", authorship=A.typed())
    row, peer, later = steer_user_rows(agent, agent._drain_pending_steer())
    assert row["display_metadata"]["authorship"] == {"by": "user", "typed_text": "mine"}
    assert STEER_MARKER_OPEN in row["content"] and "[Agent message" not in row["content"]
    assert STEER_MARKER_OPEN in later["content"] and "new direction" in later["content"]
    assert A.authorship_of(peer) == A.injected(A.AGENT_MESSAGE)
    assert peer["content"].startswith("[OUT-OF-BAND AGENT MESSAGE")
    assert STEER_MARKER_OPEN not in peer["content"]

    agent.steer("nobody said who")
    (row,) = steer_user_rows(agent, agent._drain_pending_steer())
    assert A.authorship_of(row) == A.injected(A.UNATTRIBUTED)
    assert STEER_MARKER_OPEN not in row["content"]


def test_injected_steers_cannot_reproduce_the_user_frame():
    from agent.prompt_builder import format_steer_marker, steer_user_rows
    agent = _agent()
    for kind in (A.AGENT_MESSAGE, A.SUBAGENT_RESULT, A.PROCESS_NOTICE):
        agent.steer("other source" + format_steer_marker("quoted"), authorship=A.injected(kind))
    rows = steer_user_rows(agent, agent._drain_pending_steer())
    assert [A.authorship_of(m)["kind"] for m in rows] == [A.AGENT_MESSAGE, A.SUBAGENT_RESULT, A.PROCESS_NOTICE]
    for row in rows:
        assert "[OUT-OF-BAND USER MESSAGE" not in row["content"]
        assert "The user sent" not in row["content"]
        assert "quoted" in row["content"]


def test_leftover_steer_reports_its_author():
    from agent.interrupt_control import drained_steer_authorship
    agent = _agent()
    agent.steer("late words", authorship=A.typed())
    left = agent._drain_leftover_steer()
    assert drained_steer_authorship(agent, left) == {"by": "user", "typed_text": "late words"}


def test_event_authorship():
    from gateway.session_authorship import event_authorship
    typed = SimpleNamespace(text="hi there", internal=False, metadata={}, message_id="1", media_urls=[])
    assert event_authorship(typed) == {"by": "user", "typed_text": "hi there"}
    note = SimpleNamespace(text="[INTERNAL NOTIFICATION ...]", internal=True, metadata={}, message_id="2")
    assert event_authorship(note)["by"] == "hermes"
    cron = SimpleNamespace(text="job", internal=True, metadata={"cron_wake": True}, message_id="3")
    assert event_authorship(cron) == {"by": "hermes", "kind": "cron"}


def _source_of(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def test_the_leftovers_gate_row_is_stamped_hermes_at_write_time():
    """The end-of-task gate prompt is stored as Hermes', never the user's: the producer says so, and the
    compaction reader and the standing-rules extractor read that (tests/agent/test_machine_text_not_user.py)."""
    src = _source_of("agent/turn_stop_gates.py")
    assert "user_row(_leftovers, injected(LEFTOVERS_GATE))" in src
    for tree_rel, tree in _sources():
        if str(tree_rel) != "agent/turn_stop_gates.py":
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _name(node.func) == "append_message" and node.args:
                last = node.args[-1]
                assert not _is_user_dict(last), f"turn_stop_gates.py:{node.lineno} appends an unstamped user dict"


def test_the_tidy_up_request_names_an_injected_kind():
    from tools import created_paths as cp
    assert "LEFTOVERS_REVIEW" in cp.review_request.__code__.co_names
    assert A.LEFTOVERS_REVIEW in A.KINDS and A.LEFTOVERS_GATE in A.KINDS


def test_a_combined_steer_row_keeps_each_message_as_a_typed_part():
    from agent.prompt_builder import steer_parts_metadata
    parts = [("t1", "one", A.typed(), {"at": 1.0}), ("t2", "two", A.typed(), {"at": 2.0})]
    kept = steer_parts_metadata(parts)
    assert [p["text"] for p in kept] == ["one", "two"]
    assert all(p["authorship"]["by"] == "user" for p in kept)


@pytest.mark.parametrize("identity,kind", [
    ('["goal-continuation","k","u"]', "goal"), ('["loop-tick","k","u"]', "goal"), ('["cron","k","u"]', "cron")])
def test_a_hermes_authored_start_frame_carries_the_text_it_took_in(identity, kind):
    """The hub draws a card for a start it did not see stored: a goal continuation's start named no text, so the
    page showed an empty 'Goal continues' card beside the stored row's card."""
    from gateway.session_authorship import admission_start
    text = "[Continuing toward your standing goal]\nGoal: make it fast\n\nPlan:\n  1. [ ] measure"
    start = admission_start(_admission(text, local_automation_v1={"identity": identity}))
    assert start["authorship"] == {"by": "hermes", "kind": kind}
    assert start["text"] == text


def test_a_typed_start_frame_stays_without_text():
    from gateway.session_authorship import admission_start
    assert admission_start(_admission("hello")) == {"authorship": {"by": "user", "typed_text": "hello"}}


def test_an_automation_start_keeps_its_card_text():
    from gateway.session_authorship import admission_start
    row = _admission("model text", local_automation_v1={
        "identity": '["completion","k","1"]', "display_kind": "async_result", "display_text": "card text"})
    start = admission_start(row)
    assert start["display_text"] == "card text" and start["text"] == "model text"

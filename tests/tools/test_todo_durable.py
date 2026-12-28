"""The todo list is a durable planning tool: always loaded, stored in state.db on every call, nested to
any depth with notes and owners, shared between a parent and its subagents, carried through every
compaction and restart, and readable over the gateway (tools/todo_durable.py, the store's session_todos)."""

import json
import weakref
from types import SimpleNamespace

import pytest

from tools.todo_tool import MAX_TODO_RESULT_CHARS, TODO_INJECTION_HEADER, TODO_SCHEMA, TodoStore, todo_tool
from tests.fixtures.legacy_seed import create_session, end_session, owner_store


@pytest.fixture
def db(tmp_path):
    with owner_store(tmp_path) as database:
        yield database


class _Agent(SimpleNamespace):
    """A stand-in AIAgent (weak-referenceable, as the spawn tree's parent refs need)."""


def _agent(db, session_id, **extra):
    return _Agent(session_id=session_id, _session_db=db, persistence=db, _todo_store=TodoStore(), **extra)


def _call(agent, **kwargs):
    return json.loads(todo_tool(store=agent._todo_store, agent=agent, **kwargs))


def _compact(db, old, new):
    """One compaction: the old segment ends 'compression' and the new one continues it."""
    create_session(db, new, source="cli", parent_session_id=old)
    end_session(db, old, "compression")


# (1) Always loaded, and the description says when to use it.

def test_todo_list_is_not_deferred_by_default():
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    from tools.tool_search import is_deferrable_tool_name

    defer = frozenset(DEFAULT_CONFIG["tools"]["tool_search"]["defer"])
    assert "todo_list" not in defer
    assert not is_deferrable_tool_name("todo_list", defer, frozenset())


def test_description_says_when_to_use_it_and_that_it_survives():
    text = TODO_SCHEMA["description"]
    for phrase in ("more than a few steps", "delegation plan", "'all N items'", "compaction", "restart"):
        assert phrase in text
    item = TODO_SCHEMA["parameters"]["properties"]["todos"]["items"]["properties"]
    assert {"notes", "owner", "parent"} <= set(item)
    assert "blocked" in item["status"]["enum"]


def test_a_narrowed_subagent_keeps_the_todo_list():
    from tools.delegate_tool_toolsets import _resolve_child_toolsets

    parent = SimpleNamespace(enabled_toolsets=["hermes-cli"], disabled_toolsets=[])
    enabled, _ = _resolve_child_toolsets(parent, ["terminal", "file"], "leaf")
    assert "todo" in enabled


# (2) Durable storage in state.db, never the transcript.

def test_todo_writes_prepare_once_outside_writer(db, monkeypatch):
    from tests.fixtures.storage_holder import raw_holder
    from tools import todo_durable

    create_session(db, 'large', source='cli')
    agent = _agent(db, 'large')
    holder = raw_holder(db)
    execute = holder._execute_write
    writes = []
    locked = []
    inside = False

    def trace(fn, *args, **kwargs):
        def observed(conn):
            nonlocal inside
            writes.append(1)
            inside = True
            try:
                return fn(conn)
            finally:
                inside = False
        return execute(observed, *args, **kwargs)

    def mutate(store):
        locked.append(inside)
        return store.write([{'id': 'a', 'content': 'plan', 'status': 'pending'}], merge=True)

    monkeypatch.setattr(holder, '_execute_write', trace)
    todo_durable.transact(db, 'large', agent._todo_store, mutate)
    todo_durable.transact(db, 'large', agent._todo_store, lambda s: None)
    assert db.sessions.get_todos('large')['todos'] == agent._todo_store.read()
    assert (len(writes), locked) == (1, [False])


def test_concurrent_todo_change_replays_against_exact_latest_row(db, monkeypatch):
    import sqlite3
    from tests.fixtures.storage_holder import raw_holder

    create_session(db, 'race', source='cli')
    agent = _agent(db, 'race')
    initial = [{'id': 'a', 'content': 'plan', 'status': 'pending'}]
    assert _call(agent, todos=initial)['durable']
    holder = raw_holder(db)
    execute = holder._execute_write
    incoming = [dict(initial[0], content='another writer')]

    def race(fn, *args, **kwargs):
        monkeypatch.setattr(holder, '_execute_write', execute)
        with sqlite3.connect(holder.db_path) as other:
            other.execute('UPDATE session_todos SET todos_json=? WHERE session_id=?', (json.dumps(incoming), 'race'))
        return execute(fn, *args, **kwargs)

    monkeypatch.setattr(holder, '_execute_write', race)
    assert _call(agent, todos=[{'id': 'a', 'status': 'completed'}], merge=True)['durable']
    assert db.sessions.get_todos('race')['todos'] == [dict(incoming[0], status='completed')]


def test_a_fresh_agent_reads_the_stored_list(db):
    create_session(db, "s1", source="cli")
    first = _agent(db, "s1")
    out = _call(first, todos=[{"id": "a", "content": "plan", "status": "in_progress"}])
    assert out["durable"] is True
    # A restart: a new database handle and a new agent, no transcript at all.
    reopened = owner_store(db.scope.profile_dir)
    try:
        fresh = _agent(reopened, "s1")
        assert [i["id"] for i in _call(fresh)["todos"]] == ["a"]
    finally:
        reopened.close()


def test_a_list_bigger_than_the_transcript_cap_survives(db):
    create_session(db, "big", source="cli")
    agent = _agent(db, "big")
    todos = [{"id": f"i{n}", "content": "x" * 3000, "status": "pending", "notes": "n" * 3000} for n in range(200)]
    out = todo_tool(todos=todos, store=agent._todo_store, agent=agent)
    assert len(out) > MAX_TODO_RESULT_CHARS  # transcript hydration drops a result this size
    fresh = _agent(db, "big")
    assert len(_call(fresh)["todos"]) == 200


def test_turn_start_loads_the_stored_list_before_the_transcript(db):
    from agent.turn_context import _hydrate_from_history

    create_session(db, "t", source="cli")
    _call(_agent(db, "t"), todos=[{"id": "a", "content": "stored", "status": "pending"}])
    fresh = _agent(db, "t", _user_turn_count=1)
    fresh._hydrate_todo_store = lambda history: pytest.fail("the stored list must win")
    _hydrate_from_history(fresh, [{"role": "user", "content": "hi"}])
    assert fresh._todo_store.read()[0]["content"] == "stored"


def test_a_rejected_write_stores_nothing(db):
    create_session(db, "r", source="cli")
    agent = _agent(db, "r")
    _call(agent, todos=[{"id": "a", "content": "one", "status": "in_progress"}])
    bad = _call(agent, todos=[{"id": "b", "content": "two", "status": "in_progress"}], merge=True)
    assert "error" in bad
    assert [i["id"] for i in db.sessions.get_todos("r")["todos"]] == ["a"]


# (3) Any depth, stable ids, notes, owners, blocked, one in_progress per agent.

def test_nesting_to_any_depth_with_notes_owner_and_blocked(db):
    create_session(db, "n", source="cli")
    agent = _agent(db, "n")
    chain = [{"id": f"d{n}", "content": f"level {n}", "status": "pending",
              **({"parent": f"d{n - 1}"} if n else {})} for n in range(40)]
    _call(agent, todos=chain)
    _call(agent, todos=[{"id": "d39", "status": "blocked", "notes": "waits on CI run 123"},
                        {"id": "d20", "owner": "sa-0-abc"}], merge=True)
    items = {i["id"]: i for i in _call(_agent(db, "n"))["todos"]}
    assert len(items) == 40 and items["d39"]["parent"] == "d38"
    assert items["d39"]["status"] == "blocked" and items["d39"]["notes"] == "waits on CI run 123"
    assert items["d20"]["owner"] == "sa-0-abc"
    _call(agent, todos=[{"id": "d20", "owner": ""}], merge=True)
    assert "owner" not in {i["id"]: i for i in _call(agent)["todos"]}["d20"]


def test_one_in_progress_per_agent_and_parallel_lanes_by_owner(db):
    create_session(db, "p", source="cli")
    agent = _agent(db, "p")
    lanes = [{"id": f"lane{n}", "content": f"lane {n}", "status": "in_progress", "owner": f"sa-{n}"}
             for n in range(3)]
    out = _call(agent, todos=[*lanes, {"id": "mine", "content": "merge results", "status": "in_progress"}])
    assert out["summary"]["in_progress"] == 4
    clash = _call(agent, todos=[{"id": "lane9", "content": "x", "status": "in_progress", "owner": "sa-1"}],
                  merge=True)
    assert "both in_progress" in clash["error"]


# (4) Subagents: own lists, the parent's view, assigned items.

def _spawn(db, parent, child_sid, subagent_id):
    create_session(db, child_sid, source="subagent", parent_session_id=parent.session_id,
                      model_config={"_delegate_from": parent.session_id, "_subagent_id": subagent_id})
    child = _agent(db, child_sid, _parent_session_id=parent.session_id, _subagent_id=subagent_id)
    child._delegate_parent_ref = weakref.ref(parent)
    return child


def test_a_child_updates_its_assigned_items_and_the_parent_sees_it(db):
    create_session(db, "P", source="cli")
    parent = _agent(db, "P")
    _call(parent, todos=[{"id": "lane", "content": "port module", "status": "in_progress", "owner": "sa-1"},
                         {"id": "other", "content": "someone else", "status": "pending", "owner": "sa-2"}])
    child = _spawn(db, parent, "C", "sa-1")
    seen = _call(child, list_name="parent")
    assert seen["assigned_to_you"] == ["lane"]
    done = _call(child, list_name="parent", todos=[{"id": "lane", "status": "completed", "notes": "commit abc123"},
                                              {"id": "lane.1", "content": "follow-up", "status": "pending",
                                               "parent": "lane"}])
    assert "error" not in done
    refused = _call(child, list_name="parent", todos=[{"id": "other", "status": "completed"}])
    assert "not assigned to you" in refused["error"]
    items = {i["id"]: i for i in _call(parent)["todos"]}
    assert items["lane"]["status"] == "completed" and items["lane"]["notes"] == "commit abc123"
    assert items["lane.1"]["owner"] == "sa-1" and items["other"]["status"] == "pending"


def test_the_parent_reads_a_running_and_a_finished_childs_list(db):
    from tools import delegate_tool_registry as registry

    create_session(db, "P", source="cli")
    parent = _agent(db, "P")
    child = _spawn(db, parent, "C", "sa-7")
    _call(child, todos=[{"id": "1", "content": "read code", "status": "completed"},
                        {"id": "2", "content": "write fix", "status": "in_progress"}])
    with registry._active_subagents_lock:
        registry._active_subagents["sa-7"] = {"subagent_id": "sa-7", "agent": child, "status": "running",
                                              "owner_agent_session_id": "P"}
    try:
        listed = registry._list_payload(parent)["subagents"][0]
        assert listed["todo"]["current"] == [{"id": "2", "content": "write fix"}]
        assert listed["todo"]["counts"]["completed"] == 1
        running = _call(parent, subagent_id="sa-7")
        assert running["subagent_status"] == "running" and len(running["todos"]) == 2
    finally:
        with registry._active_subagents_lock:
            registry._active_subagents.pop("sa-7", None)
    end_session(db, "C", "completed")
    finished = _call(parent, subagent_id="sa-7")
    assert finished["subagent_status"] == "finished" and [i["id"] for i in finished["todos"]] == ["1", "2"]
    assert "error" in _call(parent, subagent_id="sa-nope")


# (5) Compaction: the handoff carries the open items in full and the done ones as a count.

def test_injection_has_open_items_notes_and_a_done_count():
    store = TodoStore()
    store.write([{"id": "1", "content": "done thing", "status": "completed"},
                 {"id": "2", "content": "phase", "status": "in_progress"},
                 {"id": "2.1", "content": "waits", "status": "blocked", "parent": "2", "notes": "on review"},
                 {"id": "3", "content": "dropped", "status": "cancelled"}])
    text = store.format_for_injection()
    assert "2. phase (in_progress)" in text and "[!] 2.1. waits (blocked)" in text and "notes: on review" in text
    assert "done thing" not in text and "1 completed and 1 cancelled" in text


def test_compaction_on_a_fresh_agent_carries_the_stored_list(db):
    from agent.conversation_compression import _fold_todo_snapshot

    create_session(db, "s0", source="cli")
    _call(_agent(db, "s0"), todos=[{"id": "a", "content": "keep me", "status": "pending"}])
    _compact(db, "s0", "s1")
    fresh = _agent(db, "s1")  # the gateway builds one per message; its store starts empty
    compressed = [{"role": "user", "content": "summary"}, {"role": "assistant", "content": "ok"}]
    _fold_todo_snapshot(fresh, compressed)
    assert any(TODO_INJECTION_HEADER in str(m.get("content")) and "keep me" in str(m.get("content"))
               for m in compressed)


# (6) The relift case: days of work, hundreds of subagents, many compactions and restarts.

def test_a_master_plan_survives_many_compactions_restarts_and_subagents(db):
    create_session(db, "seg0", source="cli")
    expected = {}
    segment = "seg0"
    for day in range(25):
        handle = owner_store(db.scope.profile_dir)  # a gateway restart before every round
        try:
            parent = _agent(handle, segment)
            phase = f"phase{day}"
            batch = [{"id": phase, "content": f"phase {day}", "status": "pending"}]
            for n in range(8):  # one lane per subagent
                batch.append({"id": f"{phase}.{n}", "content": f"lane {n}", "status": "in_progress",
                              "parent": phase, "owner": f"sa-{day}-{n}"})
            assert "error" not in _call(parent, todos=batch, merge=True)
            for n in range(8):
                child = _spawn(handle, parent, f"child-{day}-{n}", f"sa-{day}-{n}")
                status = "completed" if n % 3 else "blocked"
                out = _call(child, list_name="parent", todos=[{"id": f"{phase}.{n}", "status": status,
                                                         "notes": f"result {day}/{n}"}])
                assert "error" not in out
                expected[f"{phase}.{n}"] = status
            expected[phase] = "pending"
        finally:
            handle.close()
        nxt = f"seg{day + 1}"
        _compact(db, segment, nxt)
        segment = nxt
    final = _agent(owner_store(db.scope.profile_dir), segment)
    try:
        items = {i["id"]: i for i in _call(final)["todos"]}
        assert {k: v["status"] for k, v in items.items()} == expected
        assert items["phase3.4"]["notes"] == "result 3/4"
        text = final._todo_store.format_for_injection()
        assert all(f"phase{d}.0." in text for d in range(25))  # every blocked lane is still in the handoff
    finally:
        final._session_db.close()


# (7) The gateway: a read call and an event.

@pytest.fixture
def authority(tmp_path):
    from gateway.session_authority import LiveSession, SessionAuthority
    from gateway.session_controls import AuthorityConnection
    home = tmp_path / "gw"
    home.mkdir()
    with owner_store(home) as database:
        create_session(database, "s", source="test")
        epoch = database.runtime.begin_epoch(instance_id="current")
        owner = SessionAuthority(SimpleNamespace(_draining=False), profile_id="owned", instance_id="current",
                                 epoch=epoch, persistence=database)
        owner.sessions["s"] = LiveSession(None, "route")
        yield AuthorityConnection(owner, object(), {"user_id": "owner"}), owner, database


@pytest.mark.asyncio
async def test_gateway_reads_the_list_and_publishes_a_subagents_change(authority):
    from tools import todo_durable
    from tui_gateway.contracts.registry import CANONICAL_METHODS

    connection, owner, database = authority
    try:
        empty = await connection.dispatch({"id": 1, "method": "session.todos", "params": {"session_id": "s"}})
        assert empty["result"]["todo_state"] is None
        frames = []
        owner.sessions["s"].event_stream.observers.add(frames.append)
        store = TodoStore()
        todo_durable.transact(database, "s", store, lambda s: s.write(
            [{"id": "x", "content": "assigned", "status": "completed", "owner": "sa-1"}]), origin="subagent")
        events = [f["params"] for f in frames if f["params"]["type"] == "todo.updated"]
        assert events and events[-1]["payload"]["todos"][0]["id"] == "x"
        read = await connection.dispatch({"id": 2, "method": "session.todos", "params": {"session_id": "s"}})
        CANONICAL_METHODS["session.todos"].result.model_validate(read["result"])
        assert read["result"]["todo_state"]["todos"][0]["status"] == "completed"
    finally:
        await connection.close()


def test_a_cold_resume_shows_the_stored_list_after_compactions(db):
    from tui_gateway.tool_progress import _todo_state_from_db

    create_session(db, "c0", source="cli")
    _call(_agent(db, "c0"), todos=[{"id": "a", "content": "plan", "status": "pending"}])
    _compact(db, "c0", "c1")
    _compact(db, "c1", "c2")  # no todo result is left in any transcript
    assert _todo_state_from_db(db, "c2")["todos"][0]["id"] == "a"


def test_the_model_facing_call_reaches_the_durable_list(db):
    """The inline executor passes the agent and maps the schema's ``list`` and ``subagent_id``."""
    from agent.inline_tool_executors import _RAW_INLINE_TOOL_EXECUTORS

    create_session(db, "P", source="cli")
    parent = _agent(db, "P")
    run = _RAW_INLINE_TOOL_EXECUTORS["todo_list"]
    run(parent, {"todos": [{"id": "a", "content": "lane", "status": "pending", "owner": "sa-9"}]}, None)
    child = _spawn(db, parent, "C", "sa-9")
    out = json.loads(run(child, {"list": "parent"}, None))
    assert out["assigned_to_you"] == ["a"]
    assert db.sessions.get_todos("P")["todos"][0]["owner"] == "sa-9"


def test_a_store_without_snapshot_is_left_alone(db):
    """A plugin's or test's store with only format_for_injection/has_items never breaks a turn or compaction."""
    create_session(db, "f", source="cli")
    _call(_agent(db, "f"), todos=[{"id": "a", "content": "x", "status": "pending"}])
    from tools.todo_durable import sync as todo_durable_sync

    fake = SimpleNamespace(format_for_injection=lambda: None, has_items=lambda: False)
    assert todo_durable_sync(_Agent(session_id="f", _session_db=db, persistence=db, _todo_store=fake)) is False

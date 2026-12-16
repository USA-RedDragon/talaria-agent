"""delegate_task(action='continue'): run a FINISHED child again on its own conversation.

The child is rebuilt from what its registry record retained when it finished (``_resume_spec``: route incl. profile
home, toolsets, the goal/context its system prompt came from, model, session id, and the provider and endpoint it ran
on, which the rebuild must resolve to again), its history is loaded from its saved transcript, and ``message`` is its
next user turn. It keeps its subagent_id AND its session id (the transcript
appends, like ``--resume``), and runs as a new one-task call through the normal delegate_task dispatch, so delivery,
the stale monitor and restart recovery are the spawn path's. After a restart or crash the registry is empty and the
durable record (``delegate_tool_resumable``) is the source. The backend checks availability; only the original
model and endpoint may run. Either way the child resumes in the cwd and worktree it stopped in.
A continue is a normal dispatch: closed-chat refusal, capacity, depth and the spawn pause all apply.

A finished child of this conversation with neither record (spawned before records existed, or one that could not be
written) is rebuilt from its stored session (``_stored_spec``) only when it carries the route identity."""

from __future__ import annotations

import contextlib
import logging
import time
from pathlib import Path
from typing import Any, Iterator, Optional

from tools import delegate_tool_config
from tools.delegate_tool_config import _get_max_concurrent_children, _get_max_spawn_depth
from tools.registry import tool_error

logger = logging.getLogger("tools.delegate_tool")  # log-record parity with the origin module

_NOT_FOUND = (
    "No finished subagent '{sid}' in this conversation's spawn tree can be continued (unknown id, not yours, or no "
    "longer retained). Spawn a new task instead."
)


def _claim_resume(sid: str, parent_agent: Any) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Take the finished child's resume spec out of its record, so a second continue can never run the same
    conversation twice at once (the attribution stub stays). ``(spec, None)`` or ``(None, error)``."""
    from tools.delegate_tool_registry import (
        _active_subagents, _active_subagents_lock, _owns_subagent_record, _recent_subagents,
    )
    with _active_subagents_lock:
        live, record = _active_subagents.get(sid), _recent_subagents.get(sid)
    if live is not None and _owns_subagent_record(live, parent_agent):
        return None, f"Subagent '{sid}' is still running: use action='steer' to send it this message."
    if record is None or not _owns_subagent_record(record, parent_agent):
        return None, _NOT_FOUND.format(sid=sid)
    with _active_subagents_lock:
        if _recent_subagents.get(sid) is not record:
            return None, _NOT_FOUND.format(sid=sid)
        if record.get("state") != "resumable":
            return None, (f"Subagent '{sid}' is still stopping: its previous run has not exited yet. "
                          "Try again shortly; if this persists, spawn a new task.")
        spec = record.pop("resume", None)
    return (spec, None) if spec else (None, _NOT_FOUND.format(sid=sid))


def _release_resume(sid: str, spec: dict[str, Any]) -> None:
    """Hand an unused spec back (the continue was refused before anything ran)."""
    from tools.delegate_tool_registry import _active_subagents_lock, _recent_subagents
    with _active_subagents_lock:
        record = _recent_subagents.get(sid)
        if record is not None:
            record.setdefault("resume", spec)


@contextlib.contextmanager
def _transcript_store(parent_agent: Any) -> Iterator[Any]:
    """A handle on the store the parent's children write to (``_open_child_session_db``), or None. Never the
    parent's own object: a gateway parent holds an async wrapper whose methods are coroutines."""
    from persistence_assembly import Persistence, open_persistence, profile_scope
    parent_db = getattr(parent_agent, "_session_db", None)
    db_path = getattr(parent_db, "db_path", None)
    if isinstance(parent_db, Persistence):
        scope = parent_db.scope
    elif isinstance(db_path, (str, Path)):
        scope = profile_scope(home=Path(db_path).parent)
    else:
        yield None
        return
    with open_persistence(scope) as store:
        yield store


def _conversation(store: Any, session_id: str) -> list[dict[str, Any]]:
    """The child's saved transcript as the conversation its next turn replays (a user;user wedge healed)."""
    from persistence.conversation.messages import ConversationRequest
    return [m.as_openai_message() for m in store.messages.read_conversation(
        session_id, ConversationRequest(repair_alternation=True))]


def _refusal(parent_agent: Any) -> Optional[str]:
    from agent.oneshot_footprint import agent_is_oneshot
    from agent.runtime_session_store import RuntimeSessionStore, is_worker_process
    from tools.delegate_tool_registry import is_spawn_paused
    if agent_is_oneshot(parent_agent):
        # The same frozen fact that strips live control from its schema: its children are joined inside the call.
        return "action='continue' is unavailable in one-shot sessions. Spawn a new task instead."
    if is_worker_process() or isinstance(getattr(parent_agent, "_session_db", None), RuntimeSessionStore):
        # A managed worker reserves every child's row through its owner; resuming one is not supported there.
        return "action='continue' is unavailable in managed worker sessions. Spawn a new task instead."
    if is_spawn_paused():
        return ("Delegation spawning is paused. Clear the pause via the TUI (`p` in /agents) or the "
                "`delegation.pause` RPC before retrying.")
    depth, max_spawn = getattr(parent_agent, "_delegate_depth", 0), _get_max_spawn_depth(parent_agent)
    if isinstance(depth, int) and depth >= max_spawn:  # the same limit a spawn from here hits
        return f"Delegation depth limit reached (depth={depth}, max_spawn_depth={max_spawn})."
    return None


def _durable_spec(sid: str, record: dict[str, Any], parent_agent: Any) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Validate the saved identity with the same backend, credential and policy checks as spawn."""
    from tools.delegate_tool_routes import resolve_task_routes
    if not record.get("session_id"):
        return None, f"Subagent '{sid}' cannot be rebuilt. Spawn a new task instead."
    routes, err = resolve_task_routes([{}], delegate_tool_config._load_config(), parent_agent, saved=record)
    if err or not routes or routes[0].error:
        why = err or (routes[0].error if routes else "no route")
        return None, f"Subagent '{sid}' cannot continue on its stored route: {why.rstrip('.')}. Spawn a new task instead."
    return {**record, "route": routes[0], "endpoint": tuple(record["endpoint"])}, None


def _claim(sid: str, parent_agent: Any, auto: bool = False,
           ) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]], Optional[str]]:
    """``(spec, durable_record, error)``: the in-process record while it is retained, else the durable one. The
    durable claim is the single gate for both: a refusal there refuses the continue even when this caller holds the
    in-process spec (a second continue that fell through to the row, or one from another process, owns it). *auto*:
    the scheduler already claimed the row (``delegate_tool_auto_resume._claim``); this takes that claim over."""
    from tools.delegate_tool_resumable import claim as claim_durable
    spec, err = _claim_resume(sid, parent_agent)
    if spec is None and err != _NOT_FOUND.format(sid=sid):
        return None, None, err
    if auto:
        from tools.delegate_tool_auto_resume import CANCELLED, take_claim
        from tools.delegate_tool_resumable import _db_path_for
        record = take_claim(_db_path_for(parent_agent), sid)
        durable_err = None if record is not None else CANCELLED
    else:
        record, durable_err = claim_durable(parent_agent, sid)
    if durable_err:  # the durable row is the one gate: another continue holds it (here or in another process)
        if spec is not None:
            _release_resume(sid, spec)
        return None, None, durable_err
    if spec is not None or record is not None:
        # The live registry is not a credential cache: recheck quota and route availability here too.
        from tools.delegate_tool_resumable import release, route_identity
        live = spec
        if live is not None and live["route"].request is None:
            # Internal explicit routes have no backend request. Keep the original bundle and endpoint guard.
            from tools.delegate_tool_routes import _exact_route
            try:
                spec = {**live, "route": _exact_route(live["route"], live, parent_agent)}
            except ValueError as exc:
                spec, err = None, f"{exc}. Spawn a new task instead."
        else:
            saved = {**live, **route_identity(live, live["model"])} if live is not None else record
            spec, err = _durable_spec(sid, saved, parent_agent)
        if spec is None:
            if live is not None:
                _release_resume(sid, live)
            if record is not None:
                release(parent_agent, sid, record)
            return None, None, err
    if spec is None and record is None and not auto and err == _NOT_FOUND.format(sid=sid):
        spec, stored_err = _stored_spec(sid, parent_agent)
        err = stored_err or err
    return (spec, record, None) if spec else (None, None, err)


def _conversation_ids(store: Any, parent_agent: Any) -> list[str]:
    """The caller's conversation: every segment of its compression lineage (a child stored under an older segment
    is still this conversation's)."""
    sid = getattr(parent_agent, "session_id", None)
    if not isinstance(sid, str) or not sid:
        return []
    try:
        return [*store.lineage.lineage(store.lineage.tip(sid) or sid), sid]
    except Exception:
        return [sid]


def _worktree_workspace(sid: str, parent_agent: Any) -> Optional[dict[str, Any]]:
    """The worktree a child ran in under ``delegation.worktree_isolation`` (``.worktrees/subagent-<sid>`` of the
    parent's repo), checked out again from its kept branch when its end removed it; None for a child that had none."""
    import os
    import subprocess
    from tools import subagent_worktree
    from tools.terminal_tool import get_session_cwd
    base = get_session_cwd(getattr(parent_agent, "_current_task_id", None)) or os.getcwd()
    if not subagent_worktree.local_backend_active():
        return None
    try:
        root = subagent_worktree.resolve_repo_root(base)
        if not root:
            return None
        name = f"subagent-{sid.replace('/', '-')}"
        path = os.path.join(root, ".worktrees", name)
        if not os.path.isdir(path):
            branch = f"hermes-subagent/{name}"
            if subagent_worktree._run_git(["rev-parse", "--verify", "--quiet", f"refs/heads/{branch}"], cwd=root).returncode:
                return None
            if subagent_worktree._run_git(["worktree", "add", path, branch], cwd=root).returncode:
                return None
        return {"cwd": path, "worktree": None}
    except (OSError, subprocess.SubprocessError):
        return None


def _stored_spec(sid: str, parent_agent: Any) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """A continue spec rebuilt from the child's stored session, for a finished child with no in-process and no durable
    record (spawned before records existed, or its record could not be written): its brief (or first user message),
    and its stamped route. ``(None, None)`` when no child of this conversation has that id."""
    from tools.delegate_tool_sessions import stored_child_brief, stored_child_session
    with _transcript_store(parent_agent) as store:
        if store is None:
            return None, None
        session_id = stored_child_session(store, sid, _conversation_ids(store, parent_agent))
        if not session_id:
            return None, None
        if not _conversation(store, session_id):
            return None, (f"Subagent '{sid}' cannot be continued: its stored session holds no conversation. "
                          "Spawn a new task instead.")
        row = store.sessions.get(session_id)
        goal, context = stored_child_brief(store, session_id)
        if not goal:  # spawned before the brief was stamped: the first thing it was asked
            first = next((m.get("content") for m in _conversation(store, session_id) if m.get("role") == "user"), None)
            goal = first if isinstance(first, str) and first.strip() else "(goal not recorded)"
    identity = (row.model_config or {}).get("_delegate_route") if row else None
    spec, err = _durable_spec(sid, {**(identity if isinstance(identity, dict) else {}), "goal": goal,
                                    "context": context, "toolsets": None, "session_id": session_id}, parent_agent)
    if spec is not None:
        spec["workspace"] = _worktree_workspace(sid, parent_agent)
    return spec, err


def _segment_tip(db: Any, sid: str, session_id: str) -> str:
    """The newest segment of the child's conversation: with ``compression.in_place: false`` a rotation after the
    record was written moved the child on from *session_id* (``get_compression_tip`` skips delegate children)."""
    if db is None:
        return session_id
    from tools.delegate_tool_sessions import stored_child_session
    return stored_child_session(db, sid, [session_id]) or session_id


def _start(
    sid: str, message: str, spec: dict[str, Any], parent_agent: Any, background: bool,
    record: Optional[dict[str, Any]] = None, run_origin: str = "continue",
) -> tuple[Optional[str], Optional[str]]:
    """Rebuild, hydrate and dispatch the continued child: ``(tool result JSON, None)`` or ``(None, error)`` when
    it was refused before anything ran."""
    from tools.delegate_tool import (
        _build_children, _configured_max_iterations, _oneshot_spawn_budget, _parent_live_home,
    )
    from tools.delegate_tool_dispatch import _Batch, _capture_origin, _run_batch
    from tools.delegation_live_log import create_live_transcripts

    route = spec["route"]
    if run_origin == "auto":  # the scheduler has no turn to join a result into: it only ever detaches
        from tools.delegate_tool_dispatch import _resolve_async_wake_sid
        origin = _capture_origin()
        if _resolve_async_wake_sid(origin[0], origin[4]) is None:
            return None, "Not continued: this session cannot receive a detached result."
    with _transcript_store(parent_agent) as db:
        session_id = _segment_tip(db, sid, spec["session_id"])
        history = _conversation(db, session_id) if db is not None else []
        if not history:
            return None, f"Subagent '{sid}' has no saved transcript to continue from. Spawn a new task instead."
        err = _oneshot_spawn_budget(parent_agent, 1)
        if err:
            return None, err
        task_list = [{"goal": message}]  # the run's user turn; the system prompt is rebuilt from the original goal
        live_home = _parent_live_home(parent_agent)
        live_id, writers, paths = create_live_transcripts(
            task_list, None, model=route.creds["model"], provider=spec["endpoint"][0], home=live_home,
        )
        origin = _capture_origin()  # before the build: child construction clobbers the session-id binding
        children, err = _build_children(
            [{"goal": spec["goal"], "context": spec.get("context")}], [None], [route], top_role="leaf",
            max_iterations=_configured_max_iterations(delegate_tool_config._load_config()), parent_agent=parent_agent,
            live_deleg_id=live_id, live_writers=writers,
            rebuild=[{"toolsets": spec.get("toolsets") or None,
                      "subagent_id": sid, "session_id": session_id, "expect_endpoint": spec.get("endpoint")}],
        )
        if err:
            return None, err
        db.sessions.reopen(session_id)  # its close() ended it; the continued child's close() ends it again
        children[0][2]._delegate_continue_history = history
        children[0][2]._delegate_run_origin = run_origin  # a parent's own continue ends automatic resumes of it
        from tools.delegate_tool_resumable import hold_claim, last_workspace
        children[0][2]._delegate_continue_workspace = spec.get("workspace") or last_workspace(parent_agent, sid)
        if record is not None:  # a run that fails before it records itself hands the claim back
            hold_claim(children[0][2], parent_agent, sid, record)
        if run_origin == "auto":  # the last word is the parent's: a stop, /stop, /new or replacement since the claim
            from tools.delegate_tool_auto_resume import confirm_start
            from tools.delegate_tool_resumable import _db_path_for
            if cancelled := confirm_start(_db_path_for(parent_agent), sid):
                from tools.delegate_tool_child_run import _close_child, _detach_child
                children[0][2]._delegate_claim = None
                _detach_child(parent_agent, children[0][2])
                _close_child(children[0][2], "Failed to close a cancelled continue's child")
                return None, cancelled
    batch = _Batch(
        task_list, [(0, task_list[0], children[0][2])], parent_agent, route.creds, None, "leaf",
        _get_max_concurrent_children(parent_agent), live_id, writers, paths, *origin, time.monotonic(), live_home=live_home,
        detached_only=run_origin == "auto",
    )
    return _run_batch(batch, background), None


def continue_subagent(subagent_id: Optional[str], message: Optional[str], parent_agent: Any, *, background: bool,
                      auto: bool = False) -> str:
    """delegate_task(action='continue'): validate ownership and finished state, then run ``message`` as the
    child's next turn. Returns the usual dispatch handle (new delegation_id, same subagent_id) or, where the
    session joins children inline, the joined result. ``auto``: the ``delegation.auto_resume`` scheduler's
    continue (``delegate_tool_auto_resume``), the same claim and dispatch on a stand-in for the parent."""
    sid, text = (subagent_id or "").strip(), (message or "").strip()
    if not sid or not text:
        return tool_error("action='continue' requires subagent_id (a finished child of yours) and a non-empty "
                          "'message' (its next instruction).")
    refusal = _refusal(parent_agent)
    if refusal:
        return tool_error(refusal)
    spec, record, err = _claim(sid, parent_agent, auto)
    if spec is None:
        return tool_error(err or _NOT_FOUND.format(sid=sid))
    try:
        result, err = _start(sid, text, spec, parent_agent, background, record, "auto" if auto else "continue")
    except Exception as exc:
        logger.warning("delegate_task continue of %s failed before dispatch", sid, exc_info=True)
        result, err = None, f"Could not continue subagent '{sid}': {exc}"
    if result is None:
        _release_resume(sid, spec)
        if record is not None:
            from tools.delegate_tool_resumable import release
            release(parent_agent, sid, record)
        return tool_error(err)
    return result

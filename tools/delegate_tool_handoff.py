"""Background subagents that survive a graceful gateway restart (``delegation.restart_handoff``).

At dispatch, ``unit_handoff`` records what a later gateway needs to rebuild each child of a background unit:
its stored session and ``subagent_id``, goal, context, role and the route it ran on (without secrets), plus the
dispatching agent's route and session context. On a restart stop the gateway calls
``async_delegation.hand_off_for_restart``: each child stops at a clean point (out of its tool call, or at the
grace bound) and keeps its tool state, so the background processes it started are handed off with the gateway's
own (``terminal.process_handoff_backends``). At the next gateway's start, ``resume_handed_off_delegations``
rebuilds every unfinished child on its saved route and continues its stored transcript under the same delegation
id. The unit then completes like any other: one completion event, the usual delivery.

A tool call cut by the restart reads as interrupted in the child's transcript: the agent loop writes a cancelled
result naming the gateway restart, and a call the process died inside gets a synthetic interrupted result here
before the child continues.
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Optional

from tools.delegate_tool_child_run import (
    _close_child, _detach_child, _fabricated_entry, _release_handed_off_child, _signal_child_stop,
)

from agent.turn_boundary_handoff import mark_restarting_child

logger = logging.getLogger("tools.delegate_tool")  # log-record parity with the origin module

RESTART_TOOL_REASON = "gateway restart"
RESUME_MESSAGE = (
    "[The gateway restarted while you were working on this task. Your conversation so far is above. A tool call "
    "that was running when it stopped is marked as interrupted: check its effects before you run it again. A "
    "terminal command that was still running was moved to the background instead, and its result names the "
    "process: read its real exit code and output with the process tool (poll or wait) before you go on. "
    "Check background processes you started with the process tool before you rely on them: some may have stopped "
    "with the gateway. Continue the task.]"
)
CUT_TOOL_RESULT = (
    "Interrupted by a gateway restart before it returned; its outcome is unknown. Check its effects before you "
    "run it again."
)
_SPEC_VERSION = 1
# Credential-like names: any "key", "secret", "password", "auth", "cookie" or "credential", or ending in a
# singular "token" (``access_token``, but not ``max_tokens``).
_SECRET_KEY = re.compile(r"key|secret|passw|auth|cookie|credential|token$", re.IGNORECASE)
# The dispatching agent's fields a child's construction reads (tools/delegate_tool_config.py): never its key.
_PARENT_FIELDS = (
    "model", "provider", "requested_provider", "base_url", "api_mode", "acp_command", "acp_args", "enabled_toolsets",
    "disabled_toolsets", "reasoning_config", "max_tokens", "openrouter_min_coding_score", "providers_allowed",
    "providers_ignored", "providers_order", "provider_sort", "provider_require_parameters", "provider_data_collection",
    "capabilities",
)


class _NotResumable(Exception):
    """Why one child cannot be resumed; it is then reported interrupted, as without a handoff."""


def _jsonable(value: Any) -> Any:
    try:
        return json.loads(json.dumps(value, default=str))
    except (TypeError, ValueError):
        return None


def _strip_secrets(value: Any) -> tuple[Any, bool]:
    """``(value without secret-named keys at any depth, whether any were dropped)``."""
    if isinstance(value, dict):
        out, dropped = {}, False
        for key, item in value.items():
            if isinstance(key, str) and _SECRET_KEY.search(key):
                dropped = dropped or item not in (None, "")
                continue
            if key == "base_url" and isinstance(item, str) and "?" in item:
                dropped = True  # a query string can carry a key
                continue
            out[key], inner = _strip_secrets(item)
            dropped = dropped or inner
        return out, dropped
    if isinstance(value, list):
        items = [_strip_secrets(item) for item in value]
        return [item for item, _ in items], any(inner for _, inner in items)
    return value, False


# ── Dispatch: what the next gateway needs ───────────────────────────────────
def unit_handoff(unit: Any, slot_key: Optional[str]) -> tuple[Optional[dict], Optional[Callable]]:
    """``(spec, handoff_fn)`` for one background unit, or ``(None, None)`` when the unit is not handed off
    (``delegation.restart_handoff`` off, a multiplexed secondary profile, or nothing usable to record)."""
    from tools.delegate_tool_config import _get_restart_handoff, _get_worktree_isolation
    if not _get_restart_handoff() or _get_worktree_isolation():
        return None, None  # a child's isolated worktree is finalized when it stops: nothing to resume into
    from hermes_constants import get_hermes_home, get_routing_process_hermes_home, hermes_home_key
    if hermes_home_key(get_hermes_home()) != hermes_home_key(get_routing_process_hermes_home()):
        return None, None  # only the launch profile's ledger is adopted at the next start
    try:
        spec = _unit_spec(unit, slot_key)
    except Exception:
        logger.warning("delegation.restart_handoff: could not record a background unit; it stops with the gateway",
                       exc_info=True)
        return None, None
    return spec, _handoff_fn({i: child for i, _, child in unit.children})


def _unit_spec(unit: Any, slot_key: Optional[str]) -> dict[str, Any]:
    parent = unit.parent_agent
    children = {}
    for i, task, child in unit.children:
        route = getattr(child, "_delegate_task_route", None)
        if route is None:
            raise ValueError(f"task {i} has no recorded route")
        children[str(i)] = {
            "goal": task["goal"], "context": task.get("context"), "role": task.get("role"),
            "subagent_id": getattr(child, "_subagent_id", None), "session_id": getattr(child, "session_id", None),
            "route": _route_spec(route),
            "task": _jsonable({k: v for k, v in task.items() if k != "images"}),
            "output_schema": _jsonable(getattr(child, "_delegate_output_schema", None)),
            "images": _jsonable(list(getattr(child, "_delegate_images", None) or [])) or None,
            "transcript": getattr(child, "_live_transcript_path", None),
            "max_iterations": getattr(child, "max_iterations", None)}
    return {
        "version": _SPEC_VERSION, "parent": _parent_snapshot(parent), "session": _session_snapshot(parent),
        "children": children, "top_role": unit.top_role, "max_children": unit.max_children,
        "task_count": len(unit.task_list), "live_deleg_id": unit.live_deleg_id,
        "slot_key": slot_key}


def _route_spec(route: Any) -> dict[str, Any]:
    """A route as the next gateway resolves it again: the provider's answer, never a credential. A route that
    carried one is asked of the provider again at resume (``reask``)."""
    from agent.delegation_provider import ROUTE_KEYS
    spec: dict[str, Any] = {"backend": route.backend, "label": route.label}
    if isinstance(route.request, dict):  # what ``action='continue'`` re-routes with, after this restart too
        spec["request"] = _jsonable(route.request)
    if route.profile_home is not None:
        return {**spec, "profile_home": str(route.profile_home)}
    clean, dropped = _strip_secrets(
        {k: v for k, v in (route.routing_cfg or {}).items() if k in ROUTE_KEYS and k != "label"})
    return {**spec, "route": _jsonable(clean) or {}, **({"reask": True} if dropped else {})}


def _parent_snapshot(parent: Any) -> dict[str, Any]:
    from agent.prompt_cache_scope import conversation_id
    from tools.delegate_tool_progress import _resolve_workspace_hint
    snap = {name: _jsonable(getattr(parent, name, None)) for name in _PARENT_FIELDS}
    overrides, dropped = _strip_secrets(_jsonable(getattr(parent, "request_overrides", None)) or {})
    snap.update(
        session_id=getattr(parent, "session_id", None), delegate_depth=getattr(parent, "_delegate_depth", 0),
        subagent_id=getattr(parent, "_subagent_id", None), conversation_id=conversation_id(parent),
        workspace=_resolve_workspace_hint(parent), request_overrides=None if dropped else overrides,
        current_task_id=_jsonable(getattr(parent, "_current_task_id", None)))
    from tools.delegate_tool_config import _inherit_parent_endpoint
    live_url, _ = _inherit_parent_endpoint(parent, getattr(parent, "base_url", None), None)
    if live_url:
        snap["base_url"] = live_url  # the endpoint the parent's client calls, as an inheriting child takes it
    chain, dropped = _strip_secrets(_jsonable(getattr(parent, "_fallback_chain", None)))
    snap["fallback_chain"] = None if dropped else chain
    from tools.delegate_tool_claude import parent_claude_account
    snap["claude_account"] = parent_claude_account(parent) or ""
    if snap["enabled_toolsets"] is None and getattr(parent, "valid_tool_names", None):
        snap["valid_tool_names"] = sorted(parent.valid_tool_names)
    try:
        from tools.terminal_tool import get_task_session_cwd
        snap["cwd"] = get_task_session_cwd(getattr(parent, "_current_task_id", None))
    except Exception:
        snap["cwd"] = None
    return snap


def _session_snapshot(parent: Any) -> dict[str, str]:
    """The dispatching turn's session context (platform, chat, user, route keys): what tools that route by the
    conversation read, such as a device terminal backend. Child construction rebinds HERMES_SESSION_ID to the
    child, so the parent's own id is stamped back."""
    try:
        from gateway.session_context import _SESSION_VARS
    except Exception:
        return {}
    snap = {var.name: value for var in _SESSION_VARS if isinstance(value := var.get(), str)}
    if getattr(parent, "session_id", None):
        snap["HERMES_SESSION_ID"] = str(parent.session_id)
    return snap


def _bind_session(snapshot: dict[str, str]) -> None:
    from gateway.session_context import _SESSION_VARS
    for var in _SESSION_VARS:
        if isinstance(snapshot.get(var.name), str):
            var.set(snapshot[var.name])
    from tools.approval_yolo import restore_route_yolo
    try:
        restore_route_yolo(snapshot.get("HERMES_SESSION_KEY") or "")
    except Exception:
        logger.warning("Could not restore the chat's approval bypass for a resumed subagent", exc_info=True)


# ── Restart: stop each child at a clean point ───────────────────────────────
def _in_tool(child: Any) -> bool:
    try:
        return bool(child.get_activity_summary().get("current_tool"))
    except Exception:
        return False


def _registry_progress(child: Any) -> dict[str, Any]:
    """The start time and tool count the child's registry record shows now. The next gateway carries both on, so a
    handed-off child's start, elapsed time and tool count do not restart."""
    from tools.delegate_tool_registry import _active_subagents, _active_subagents_lock
    subagent_id = getattr(child, "_subagent_id", None)
    if not isinstance(subagent_id, str) or not subagent_id:
        return {}
    with _active_subagents_lock:
        rec = _active_subagents.get(subagent_id) or {}
        started, count = rec.get("started_at"), rec.get("tool_count")
    out: dict[str, Any] = {}
    if isinstance(started, (int, float)) and not isinstance(started, bool) and started > 0:
        out["started_at"] = float(started)
    if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
        out["tool_count"] = count
    return out


def _child_state(child: Any) -> dict[str, Any]:
    """What the child reached that only this process knows: its working directory and current session id."""
    from tools.delegate_tool_wait import state_waits
    state: dict[str, Any] = {"session_id": getattr(child, "session_id", None), **_registry_progress(child)}
    tokens = getattr(child, "_handoff_compaction_tokens", None)
    if type(tokens) is int:
        state["compaction_tokens"] = tokens
    if waits := state_waits(child):
        state["waits"] = waits  # the next gateway goes on waiting for these processes
    if prompts := getattr(child, "_handoff_prompts", None):
        state["prompts"] = list(prompts)  # the next gateway re-raises them under the same id (``_restore_prompts``)
    try:
        from tools.delegate_tool_routes import child_profile_scope
        from tools.terminal_tool import get_session_cwd
        with child_profile_scope(child):
            state["cwd"] = get_session_cwd(getattr(child, "_subagent_id", None))
    except Exception:
        pass
    return state


def _child_threads(child: Any) -> set:
    tids = set()
    tracker = getattr(child, "_tool_worker_threads", None)
    lock = getattr(child, "_tool_worker_threads_lock", None)
    if tracker is not None and lock is not None:
        with lock:
            tids.update(tracker)
    if (tid := getattr(child, "_execution_thread_id", None)) is not None:
        tids.add(tid)
    return tids


def withdraw_parked(child: Any) -> bool:
    """The per-turn carry: a child parked on its own approval card is handed over now, as a chat turn parked on its
    prompt is (``gateway.turn_boundary._withdraw``). Only the next gateway can show and answer the card once the
    profile is released, so holding the child here kept the card unanswerable until the carry ceiling stopped it with
    a deny. The card's record goes with the child's state (``prompts``), its wait ends without a durable result
    (``turn_boundary_handoff.withdraw``), the child stops at that boundary, and the resumed child runs the call again
    and adopts the same card. True when it withdrew one."""
    if getattr(child, "_handoff_prompts", None):
        return False
    from tools.approval_gateway_wait import parked_on
    parked = parked_on(_child_threads(child))
    if not parked:
        return False
    child._handoff_prompts = [
        {"kind": "approval", "prompt_id": entry.data.get("request_id"), "session_key": session_key,
         "data": _jsonable(dict(entry.data)) or {}, "authority": _jsonable(dict(getattr(entry, "authority", None) or {}))}
        for session_key, entry in parked]
    from agent import turn_boundary_handoff as boundary
    boundary.withdraw(child)
    logger.info("Restart carry: subagent %s parked on approval %s; handed to the next gateway at once",
                getattr(child, "_subagent_id", None) or getattr(child, "session_id", None),
                ", ".join(str(p["prompt_id"]) for p in child._handoff_prompts))
    return True


def _restore_prompts(spec: dict) -> list:
    """Next gateway: register the approval cards a carried child was parked on under their old ids
    (``prompt_handoff.add_approval``), before it runs the call again; returns their ids."""
    from tools import prompt_handoff
    ids = []
    for prompt in spec.get("prompts") or []:
        if not isinstance(prompt, dict) or prompt.get("kind") != "approval" or not isinstance(prompt.get("data"), dict):
            continue
        try:
            prompt_handoff.add_approval(prompt["session_key"], prompt["data"], authority=prompt.get("authority"))
            ids.append((prompt["session_key"], prompt["data"].get("request_id")))
        except Exception:
            logger.warning("Could not restore a subagent's handed-off approval %s", prompt.get("prompt_id"),
                           exc_info=True)
    return ids


# After ``deadline`` a child still inside a tool call is asked to yield it (a foreground terminal command moves to
# the background, where the process handoff takes it to the next gateway); one that has not left it this much later
# (a tool or backend that cannot yield) is stopped and its call cancelled.
YIELD_SETTLE_SECONDS = 25.0


def _request_tool_yield(child: Any) -> None:
    from tools.interrupt import request_yield
    tracker = getattr(child, "_tool_worker_threads", None)
    lock = getattr(child, "_tool_worker_threads_lock", None)
    if tracker is None or lock is None:
        return
    with lock:
        tids = list(tracker)
    for tid in tids:
        request_yield(tid)


def _in_turn(child: Any) -> bool:
    """Whether the child is inside a turn now (a model call or a tool round): ``run_conversation`` binds its execution
    thread while it runs (``agent.turn_context.interrupt_scope_of_turn``). A child waiting on its processes or its own
    subagents, or one not started yet, is not."""
    return getattr(child, "_execution_thread_id", None) is not None


def _handoff_fn(children: dict[int, Any]) -> Callable[..., None]:
    """Stop each child as soon as it is not inside a tool call. At ``deadline`` a child still in one is asked to
    yield it, so a running terminal command keeps running as a background process the next gateway reattaches;
    ``YIELD_SETTLE_SECONDS`` later every child is stopped, and a call cut then is cancelled with the reason
    ``gateway restart``, which the child's transcript shows. A stopped child keeps its tool state
    (``_release_handed_off_child``).

    ``boundary_until`` (the per-turn carry, ``gateway.restart_turn_handoff_per_turn``): first carry each child in a
    turn to its next step boundary: unfinished model requests transfer to the successor, but a started tool round
    finishes here before the top of the next iteration (``agent.turn_boundary_handoff.request(tool_round=False)``),
    so the next gateway finds no cut tool call. A child not in a turn is stopped at once, as
    before. Children that have not reached a boundary by then go on to the steps above."""
    def hand_off(deadline: float, state: dict, boundary_until: Optional[float] = None) -> None:
        pending = dict(children)
        captured: set = set()
        lock = threading.Lock()
        helpers: dict[int, list] = {}

        def stop(index: int, child: Any) -> None:
            with lock:
                if index in captured:
                    return
                captured.add(index)
            for event in helpers.get(index, ()):  # its own subagents first reach their boundaries too
                event.wait(max(0.0, boundary_until - time.monotonic()) if boundary_until is not None else 0.0)
            state[str(index)] = _child_state(child)
            from tools.delegate_tool_subunits import hand_off as _hand_off_children, is_waiting
            if units := _hand_off_children(child):  # its own children go to the next gateway with it
                state[str(index)].update(units=units, waiting=is_waiting(child))
            mark_restarting_child(child)
            _signal_child_stop(child, tool_reason=RESTART_TOOL_REASON)

        if boundary_until is not None:
            from agent import turn_boundary_handoff as boundary
            from tools.delegate_tool_subunits import carry_to_boundaries
            for index, child in list(pending.items()):
                try:
                    helpers[index] = carry_to_boundaries(child)
                except Exception:
                    logger.debug("Could not carry a subagent's own subagents to their boundaries", exc_info=True)
            reached: dict[int, threading.Event] = {}
            for index, child in list(pending.items()):
                if not _in_turn(child):
                    continue
                event = threading.Event()
                mark_restarting_child(child)  # a wait it starts now ends at once; its helpers are kept

                def at_boundary(i=index, c=child, e=event) -> None:
                    c._handoff_capturing = True  # its stop may wait for its own subagents' boundaries
                    try:
                        stop(i, c)
                    finally:
                        # Cleanup suppresses capture errors. The run has ended even
                        # then; never strand the waiter behind _handoff_capturing.
                        e.set()
                child._handoff_capture = at_boundary  # its cleanup calls it once its run ended
                boundary.request(child, tool_round=False)
                reached[index] = event
            for index, child in list(pending.items()):
                if index not in reached:
                    stop(index, child)
                    del pending[index]
            carried = [pending[i] for i in reached] + [getattr(r, "child", None) for i in reached
                                                     for r in helpers.get(i, ()) if getattr(r, "child", None)]
            done = threading.Event()

            def watch_parked() -> None:
                # A carried child (or one of its own subagents) parked on its own approval now, or later in the carry,
                # is handed over at once instead of at the end of the boundary window.
                while not done.wait(0.1):
                    for c in carried:
                        try:
                            withdraw_parked(c)
                        except Exception:
                            logger.debug("Could not hand over a parked subagent", exc_info=True)
            watcher = threading.Thread(target=watch_parked, daemon=True, name="restart-carry-parked-approvals")
            watcher.start()
            from tools.delegate_tool_subunits import wait_while_carried
            try:
                for index, event in reached.items():
                    # Only while the child is still in its turn: one that left it without reaching its boundary is
                    # stopped below at once instead of holding the whole carry for the boundary window.
                    if wait_while_carried(event, pending[index], max(0.0, boundary_until - time.monotonic())):
                        del pending[index]
            finally:
                done.set()
            deadline = max(deadline, boundary_until)
        yielded = False
        while pending:
            now = time.monotonic()
            if now >= deadline and not yielded:
                for child in pending.values():
                    _request_tool_yield(child)
                yielded = True
            last = now >= deadline + YIELD_SETTLE_SECONDS
            for index, child in list(pending.items()):
                if last or not _in_tool(child):
                    stop(index, child)
                    del pending[index]
            if pending:
                time.sleep(0.25)
    return hand_off


# ── Next gateway: resume ────────────────────────────────────────────────────
# Rebuilding a handed-off child reads its whole stored transcript and builds an agent: a takeover that adopted a
# dozen units did them all in the same second, held the new gateway near a core and kept the store's writer busy
# while its listener came up. This many rebuilds run together, each paced to a quarter core; the others wait.
RESUME_BUILDS_AT_ONCE = 1
_resume_builds = threading.BoundedSemaphore(RESUME_BUILDS_AT_ONCE)


class _BuildBudget:
    """The CPU the resume rebuilds of this process used, whichever thread ran them, held to *share* of a core over
    the wall time since the first. A rebuild of each unit runs on that unit's own thread, so a pacer per unit let
    every unit's first rebuild run unpaced and a dozen units rebuilt back to back. A quiet spell starts it over."""
    QUIET_S = 30.0

    def __init__(self, share: float):
        self.share = share
        self._lock = threading.Lock()
        self._cpu = 0.0
        self._start: Optional[float] = None
        self._last = time.monotonic()

    def pace(self) -> None:
        with self._lock:
            now = time.monotonic()
            if self._start is None or now - self._last > self.QUIET_S:
                self._start, self._cpu, self._last = now, 0.0, now
                return
            ahead = self._cpu / self.share - (now - self._start)
        if ahead > 0:
            time.sleep(min(ahead, 10.0))
        with self._lock:
            self._last = time.monotonic()

    def charge(self, seconds: float) -> None:
        with self._lock:
            self._cpu += max(0.0, seconds)
            self._last = time.monotonic()


def _resume_budget_share() -> float:
    from gateway.standby_warm import STANDBY_WARM_CPU_SHARE
    return STANDBY_WARM_CPU_SHARE


_build_budget: Optional[_BuildBudget] = None


def _resume_pacer() -> _BuildBudget:
    global _build_budget
    if _build_budget is None:
        _build_budget = _BuildBudget(_resume_budget_share())
    return _build_budget


def resume_build_slot():
    """Held while a resumed unit rebuilds its children (not while they run)."""
    return _resume_builds


@contextlib.contextmanager
def _build_slot(waiting: Any = None):
    """The rebuild slot, taken while *waiting* (a context manager) is held: waiting for it is not running."""
    with contextlib.ExitStack() as stack:
        with waiting if waiting is not None else contextlib.nullcontext():
            stack.enter_context(resume_build_slot())
        yield


def resume_handed_off_delegations(only=None) -> int:
    """Gateway start: run every unit the previous gateway handed off (only those of ``only`` when given). With
    ``delegation.restart_handoff`` now off, each unit is delivered at once with its unfinished children interrupted,
    as without a handoff."""
    from tools.async_delegation import adopt_handed_off_delegations
    from tools.delegate_tool_config import _get_restart_handoff
    return adopt_handed_off_delegations(_resume_unit if _get_restart_handoff() else _not_resumed, only=only)


def _not_resumed(unit: dict) -> tuple:
    from tools.async_delegation import _handoff_fallback_result
    result = _handoff_fallback_result(
        unit, unit["kept"], "Interrupted by a gateway restart; delegation.restart_handoff is off, so it was not resumed.")
    return (lambda: result), None, None, None


def _resume_unit(unit: dict) -> tuple:
    if (unit.get("handoff") or {}).get("version") != _SPEC_VERSION:
        raise ValueError("unknown restart handoff record")
    resumed = _ResumedUnit(unit)
    return resumed.run, resumed.interrupt, resumed.progress, resumed.hand_off


class _ResumeParent:
    """The dispatching agent as a resumed child's construction reads it, rebuilt from the handoff record. Its
    credential is resolved again only for a child that inherits the parent's route (``inherit_endpoint``)."""

    def __init__(self, snap: dict[str, Any], session_db: Any):
        for name in _PARENT_FIELDS:
            setattr(self, name, snap.get(name))
        if snap.get("valid_tool_names"):
            self.valid_tool_names = list(snap["valid_tool_names"])
        self.session_id = snap.get("session_id")
        self._delegate_depth = int(snap.get("delegate_depth") or 0)
        self._subagent_id = snap.get("subagent_id")
        self._inherited_conversation_id = snap.get("conversation_id")
        self.terminal_cwd, self.cwd = snap.get("workspace"), None
        self.request_overrides = dict(snap.get("request_overrides") or {})
        self._fallback_chain = snap.get("fallback_chain")
        self._delegate_claude_account = snap.get("claude_account") if isinstance(snap.get("claude_account"), str) else None
        self.api_key, self._client_kwargs, self.client, self._credential_pool = None, {}, None, None
        self.prefill_messages, self._print_fn, self.tool_progress_callback = None, None, None
        self._session_db, self._memory_manager = session_db, None
        self._current_task_id = snap.get("current_task_id")
        self._active_children, self._active_children_lock = [], threading.Lock()
        self._interrupt_requested = False
        self.session_estimated_cost_usd, self.session_cost_source, self.session_cost_status = 0.0, "none", "unknown"
        self._endpoint_error: Optional[str] = None
        self._endpoint_checked = False

    def inherit_endpoint(self, required: bool) -> None:
        """Resolve the parent's credential for its own endpoint. ``required`` (a child that inherits the whole
        route) refuses the resume when that endpoint no longer resolves to the one the parent ran on."""
        if not self._endpoint_checked:
            self._endpoint_checked = True
            try:
                from hermes_cli.runtime_provider import resolve_runtime_provider
                runtime = resolve_runtime_provider(requested=self.requested_provider or self.provider,
                                                   target_model=self.model)
                if str(runtime.get("base_url") or "").rstrip("/") != str(self.base_url or "").rstrip("/"):
                    raise ValueError("the parent's endpoint resolves elsewhere now")
                self.api_key = runtime.get("api_key") or None
                self._client_kwargs = {"api_key": self.api_key, "base_url": self.base_url}
            except Exception as exc:
                self._endpoint_error = str(exc)
        if required and self._endpoint_error:
            raise _NotResumable(f"cannot resolve the parent's route again: {self._endpoint_error}")


class _ResumedUnit:
    """One adopted unit: rebuild its unfinished children, run them, join with the children that had finished."""

    def __init__(self, unit: dict):
        self.unit, self.spec, self.kept = unit, unit["handoff"], dict(unit["kept"])
        self.delegation_id = unit["delegation_id"]
        self.children: dict[int, Any] = {}
        self._stopped = self._handing_off = False
        # ``(session_key, request_id)`` of the approval cards its children were handed over parked on.
        self.parked: list = []

    def interrupt(self) -> None:
        self._stopped = True
        for child in list(self.children.values()):
            _signal_child_stop(child, "Async delegation cancelled")

    def progress(self) -> tuple:
        from tools.delegate_tool_dispatch import _batch_progress_token
        return _batch_progress_token(list(self.children.values()))

    def hand_off(self, deadline: float, state: dict, boundary_until: Optional[float] = None) -> None:
        self._stopped = self._handing_off = True  # a child not built yet stays unfinished for the next gateway
        _handoff_fn(dict(self.children))(deadline, state, boundary_until=boundary_until)

    def run(self) -> dict[str, Any]:
        from persistence_assembly import open_persistence, profile_scope
        _bind_session(self.spec.get("session") or {})
        goals = list(self.unit.get("goals") or [])
        indexes = list(self.unit.get("task_indexes") or range(len(goals)))
        results: dict[int, dict] = {i: self.kept[i] for i in indexes if i in self.kept}
        with open_persistence(profile_scope()) as db:
            parent = _ResumeParent(self.spec.get("parent") or {}, db)
            built = []
            with _build_slot(self.unit.get("stall_hold")):  # the rebuilds only: the children run outside it
                pacer = _resume_pacer()
                for i in (i for i in indexes if i not in results):
                    if self._stopped:
                        break
                    pacer.pace()
                    child_spec = (self.spec.get("children") or {}).get(str(i))
                    try:
                        if child_spec is None:
                            raise _NotResumable("the handoff record has no entry for it")
                        if (answered := self._answered_entry(i, child_spec, db)) is not None:
                            results[i] = answered
                            continue
                        used = time.thread_time()
                        try:
                            child = self._build(i, child_spec, parent, db)
                        finally:
                            pacer.charge(time.thread_time() - used)
                    except Exception as exc:
                        logger.warning("Async delegation %s: task %d cannot be resumed: %s", self.delegation_id, i, exc)
                        results[i] = _fabricated_entry(
                            i, "interrupted", f"Interrupted by a gateway restart and could not be resumed: {exc}", None)
                        continue
                    self.children[i] = child
                    built.append((i, {"goal": child_spec["goal"]}, child))
            if self._stopped:  # stopped while building: nothing runs here
                for _, _, child in built:
                    _detach_child(parent, child)
                    if self._handing_off:  # unfinished: its tool state stays for the next gateway
                        mark_restarting_child(child)
                        _release_handed_off_child(child)
                    else:
                        _close_child(child, "Failed to close a resumed subagent that was stopped")
                built = []
            try:
                combined = self._execute(built, goals, parent) if built else {}
            finally:
                if self.parked:
                    # A card whose call never ran again (the child stopped first) leaves the chat with its unit.
                    from tools import prompt_handoff
                    for session_key, request_id in self.parked:
                        prompt_handoff.drop_unadopted(session_key, request_id)
        for entry in combined.get("results") or []:
            results[entry["task_index"]] = entry
        for i in indexes:
            results.setdefault(i, _fabricated_entry(i, "interrupted", "Stopped before it was resumed", None))
        out = {**combined, "results": [results[i] for i in indexes],
               "total_duration_seconds": round(time.time() - (self.unit.get("dispatched_at") or time.time()), 2)}
        if self.spec.get("live_deleg_id"):
            out["delegation_id"] = self.spec["live_deleg_id"]
        return out

    def _execute(self, built: list, goals: list, parent: Any) -> dict[str, Any]:
        from tools.delegate_tool_dispatch import _Batch, _execute_and_aggregate
        task_count = int(self.spec.get("task_count") or len(goals))
        writers: list = [None] * task_count
        paths: list = [""] * task_count
        for i, _task, child in built:
            if i < task_count:
                writers[i] = getattr(child, "_delegate_live_writer", None)
                paths[i] = getattr(child, "_live_transcript_path", None) or ""
        batch = _Batch(
            [{"goal": goals[i] if i < len(goals) else ""} for i in range(task_count)], built, parent,
            {"model": None, "provider": None}, None, self.spec.get("top_role") or "leaf",
            int(self.spec.get("max_children") or len(built)), self.spec.get("live_deleg_id"), writers, paths,
            "", self.unit.get("origin_ui_session_id") or "", None, None, False, time.monotonic(),
            unit_id=self.delegation_id)
        combined = _execute_and_aggregate(batch, honor_parent_interrupt=False)
        if combined.get("live_transcripts"):
            combined["live_transcripts"] = [p for p in combined["live_transcripts"] if p]
        for _, _, child in built:
            _detach_child(parent, child)
        return combined

    def _answered_entry(self, index: int, spec: dict, db: Any) -> Optional[dict[str, Any]]:
        """The finished entry of a child whose stored turn already ended with its final answer, else None: a restart
        that caught it between that answer and its unit's join must not wake it to repeat itself. A child with a job
        it handed off, its own subagents, or a message to act on still resumes."""
        if spec.get("waits") or spec.get("units") or spec.get("waiting"):
            return None
        from tools.delegate_tool_sessions import stored_child_session
        subagent_id = spec.get("subagent_id")
        session_id = (stored_child_session(db, subagent_id, [self.unit.get("parent_session_id") or ""])
                      if subagent_id else None) or spec.get("session_id")
        if not session_id or db.sessions.get(session_id) is None:
            return None
        from tools.delegate_tool_continue import _conversation
        rows = _conversation(db, session_id)
        tail = rows[-1] if rows else {}
        from agent.turn_failure_copy import is_final_answer_row
        if not is_final_answer_row(tail):
            return None
        from session_rules.turns import flatten_message_text
        text = flatten_message_text(tail.get("content")).strip()
        if not text or text == "Operation interrupted.":
            return None
        from tools.delegate_tool_carried import retire_if_idle
        if not retire_if_idle(self.delegation_id, subagent_id):
            return None
        started = spec.get("started_at")
        duration = round(time.time() - started, 2) if isinstance(started, (int, float)) and started > 0 else 0
        return {"task_index": index, "status": "completed", "exit_reason": "completed", "summary": text,
                "error": None, "api_calls": 0, "duration_seconds": duration}

    def _build(self, index: int, spec: dict, parent: _ResumeParent, db: Any) -> Any:
        from tools.delegate_tool import _configured_max_iterations, _normalize_role, _route_overrides
        from tools.delegate_tool_config import _load_config
        from tools.delegate_tool_continue import _conversation
        from tools.delegate_tool_results import _build_child_preserving_parent_tools
        from tools.delegate_tool_sessions import stored_child_session
        from tools.delegate_tool_tuning import pin_child_service_tier
        from tools.delegation_output_schema import append_output_contract
        subagent_id = spec.get("subagent_id")
        session_id = (stored_child_session(db, subagent_id, [self.unit.get("parent_session_id") or ""])
                      if subagent_id else None) or spec.get("session_id")
        row = db.sessions.get(session_id) if session_id else None
        if row is None:
            raise _NotResumable("its stored session is missing")
        if row.ended_at and row.end_reason != "compression":
            db.sessions.reopen(session_id)
        # A child handed over while parked on an approval card: the call it waited in runs again here and adopts the
        # same card (registered now under its old id), instead of reading as cut.
        parked = _restore_prompts(spec)
        if parked:
            self.parked.extend(parked)
        else:
            cut = _close_cut_tool_calls(db, session_id)
            if cut:
                logger.info("Async delegation %s: task %d had %d tool call(s) cut by the restart", self.delegation_id,
                            index, cut)
        history = _conversation(db, session_id)
        cfg = _load_config()
        route = self._route(index, spec, parent, cfg)
        schema = spec.get("output_schema")
        context = append_output_contract(spec.get("context"), schema) if isinstance(schema, dict) else spec.get("context")
        child = _build_child_preserving_parent_tools(
            task_index=index, goal=spec["goal"], context=context, toolsets=None, model=route.creds["model"],
            max_iterations=spec.get("max_iterations") or _configured_max_iterations(cfg),
            task_count=int(self.spec.get("task_count") or 1), parent_agent=parent,
            role=_normalize_role(spec.get("role") or self.spec.get("top_role")),
            resume_session_id=session_id, subagent_id=subagent_id, **_route_overrides(route))
        child._handoff_unit_id = self.delegation_id
        pin_child_service_tier(child, route.creds)
        if isinstance(schema, dict):
            child._delegate_output_schema = schema
        if spec.get("images") and not history:
            child._delegate_images = list(spec["images"])
        self._attach_transcript(index, spec, child)
        if route.report() is not None:
            child._delegate_route = route.report()
        child._delegate_task_route = route
        if live := self.spec.get("live_deleg_id"):
            child._delegation_id = live
            if isinstance(ident := getattr(child, "_progress_identity_ref", None), dict):
                ident["delegation_id"] = live
        self._carry_progress(child, spec, history)
        # No stored turn means the child never started its conversation: it starts on its goal.
        # A handoff turn is transient. Never overwrite the builder's continue spec or retain history in it.
        if isinstance(getattr(child, "_delegate_resume", None), dict):
            child._delegate_resume["route"] = route
        child._delegate_handoff_turn = {"cwd": spec.get("cwd")}
        if history:
            child._delegate_handoff_turn.update(history=history, message=RESUME_MESSAGE)
        if parked and history:
            child._delegate_handoff_turn["pending_calls"] = True  # replay its last step's calls
        from tools.delegate_tool_wait import restore
        restore(child, spec.get("waits"))
        from tools.delegate_tool_subunits import restore as restore_children
        restore_children(child, spec.get("units"), waiting=spec.get("waiting") is True)
        return child

    def _carry_progress(self, child: Any, spec: dict, history: list) -> None:
        """The resumed child keeps its original start (recorded when the last gateway stopped it, else the unit's
        dispatch time) and counts tools on from the stored count (else the tool results of its stored transcript),
        so its row, elapsed time and tool count carry on across the restart instead of starting over."""
        started, count = spec.get("started_at"), spec.get("tool_count")
        if not isinstance(started, (int, float)) or isinstance(started, bool) or started <= 0:
            started = self.unit.get("dispatched_at")
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            count = sum(1 for m in history if isinstance(m, dict) and m.get("role") == "tool")
        if isinstance(started, (int, float)) and not isinstance(started, bool) and started > 0:
            child._delegate_started_at = float(started)
        child._delegate_tool_count = count
        if history and type(spec.get("compaction_tokens")) is int:
            child._handoff_compaction_tokens = spec["compaction_tokens"]

    def _attach_transcript(self, index: int, spec: dict, child: Any) -> None:
        path = spec.get("transcript")
        if not path:
            return
        from tools.delegation_live_log import LiveTranscriptWriter, wrap_progress_callback
        writer = LiveTranscriptWriter.reopen(self.spec.get("live_deleg_id") or self.delegation_id, index, path)
        if writer.path is not None and writer._ok:
            child.tool_progress_callback = wrap_progress_callback(getattr(child, "tool_progress_callback", None), writer)
            child._live_transcript_path = str(writer.path)
            child._delegate_live_writer = writer

    def _route(self, index: int, spec: dict, parent: _ResumeParent, cfg: dict) -> Any:
        """The route the child ran on, from the record; the provider is asked again only for a route that carried
        a credential, and its answer must match the recorded one."""
        from tools.delegate_tool_routes import _profile_route, _route_to_task_route
        saved = spec.get("route") or {}
        backend, label = saved.get("backend") or "default", saved.get("label")
        request = saved.get("request") if isinstance(saved.get("request"), dict) else None
        if saved.get("profile_home"):
            return replace(_profile_route(Path(saved["profile_home"])), backend=backend, label=label, request=request)
        route = dict(saved.get("route") or {})
        if saved.get("reask"):
            route = _ask_again(index, spec, route, backend, cfg)
        else:
            from tools.delegate_tool_claude import follow_chat_on_resume, resumed_claude_account
            account = resumed_claude_account(parent)
            followed = follow_chat_on_resume(route, account)
            if followed != route:
                route, parent._delegate_claude_account = followed, account  # its own helpers follow the chat too
        if not route.get("profile"):
            parent.inherit_endpoint(required=not route.get("provider") and not route.get("base_url"))
        if label:
            route["label"] = label
        return replace(_route_to_task_route(route, parent, {}, cfg, backend), request=request)


def _ask_again(index: int, spec: dict, saved: dict, backend: str, cfg: dict) -> dict[str, Any]:
    """Route a task again on its backend (under the parent's bound session context) and accept the answer only when
    it is the recorded route plus the credentials the record left out."""
    from tools.delegate_tool_routes import _active_provider, _declared_parameters, _route_one, _with_inherited_fallback
    config = {**cfg, "backend": backend}
    provider = _active_provider(config)
    fresh = _with_inherited_fallback(
        _route_one(provider, _declared_parameters(provider, config), index, spec.get("task") or {"goal": spec["goal"]},
                   config), config)
    if _jsonable(_strip_secrets({k: v for k, v in fresh.items() if k != "label"})[0]) != saved:
        raise _NotResumable(f"delegation backend '{backend}' routes it differently now")
    return {k: v for k, v in fresh.items() if k != "label"}


def _close_cut_tool_calls(db: Any, session_id: str) -> int:
    """A transcript that ends inside a tool round (the process died while the call ran) gets an interrupted result
    for each unanswered call, so the child sees the cut instead of losing the call. Returns how many."""
    from persistence.conversation.messages import ConversationRequest, NewMessage
    messages = [m.as_openai_message() for m in db.messages.read_conversation(session_id, ConversationRequest())]
    last = next((i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") != "tool"), None)
    if last is None or messages[last].get("role") != "assistant" or not messages[last].get("tool_calls"):
        return 0
    answered = {str(m.get("tool_call_id") or "") for m in messages[last + 1:]}
    cut = 0
    for call in messages[last]["tool_calls"]:
        call = call if isinstance(call, dict) else {}
        call_id = str(call.get("id") or call.get("call_id") or "")
        if not call_id or call_id in answered:
            continue
        name = (call.get("function") or {}).get("name") or call.get("name")
        db.messages.append(session_id, NewMessage.from_live({
            "role": "tool", "content": json.dumps({"status": "interrupted", "error": CUT_TOOL_RESULT}),
            "tool_name": name, "tool_call_id": call_id}))
        cut += 1
    return cut

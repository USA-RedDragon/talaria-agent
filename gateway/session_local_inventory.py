"""Main's banner / status-bar inventory for a canonical local session.

``tui_gateway/server.py::_session_info`` on main put the session's tools (by toolset), skills (by
category), MCP servers, version / release date, update notice, git branch, project and provider on
every ``session.info`` / create / resume ``info``; the Ink banner (``components/branding.tsx``) and
the classic CLI banner (``hermes_cli/banner.py::build_welcome_banner``) render them. A canonical
session's agent is built on its first turn, so the inventory is computed here from the session's
frozen policy (the toolsets that turn will run with), with main's own builders, in the owner
process. Every builder does I/O (skills tree walk, tool ``check_fn`` probes, git), so callers run
:func:`session_inventory` off the owner loop (:func:`snapshot_info`).
"""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
import copy
import dataclasses
import hashlib
import json
import logging
import threading
import time

logger = logging.getLogger(__name__)

_update_prefetch_started = False


def _start_update_prefetch():
    """Main's TUI gateway started the passive update check at import; the owner starts it once,
    on the first snapshot, so ``update_behind`` reports like main's banner instead of staying null."""
    global _update_prefetch_started
    if _update_prefetch_started:
        return
    _update_prefetch_started = True
    from hermes_cli.banner import prefetch_update_check
    prefetch_update_check()


def _grouped(tools):
    """``{toolset: [tool names]}`` exactly as main's ``_session_info`` grouped ``agent.tools``."""
    from model_tools import get_toolset_for_tool
    grouped: dict[str, list[str]] = {}
    for tool in tools or []:
        name = tool["function"]["name"]
        grouped.setdefault(get_toolset_for_tool(name) or "other", []).append(name)
    return grouped


def _policy_tools(policy, config):
    """The tool list the session's next agent build loads (``agent/agent_init.py`` tool snapshot):
    the policy's toolsets minus the configured, platform-gated and one-shot disabled ones."""
    import model_tools
    from agent.skill_utils import parse_config_string_list
    from toolsets import session_disabled_toolsets, session_platform_tool_drops
    enabled = list(policy.current_toolsets(config))
    disabled = session_disabled_toolsets(
        parse_config_string_list((config.get("agent") or {}).get("disabled_toolsets")) or None, policy.platform,
        oneshot=policy.source == "oneshot")
    tools = model_tools.get_tool_definitions(enabled_toolsets=enabled, disabled_toolsets=disabled, quiet_mode=True)
    drops = set(session_platform_tool_drops(policy.platform))
    return enabled, [tool for tool in tools or [] if tool["function"]["name"] not in drops]


def _project(cwd):
    """``tui_gateway/server.py::_project_info_for_cwd``: the named project owning *cwd*, or None."""
    if not str(cwd or "").strip():
        return None
    from hermes_cli import projects_db as pdb
    try:
        with pdb.connect_closing() as conn:
            project = pdb.project_for_path(conn, cwd)
    except Exception:  # health: allow BLE001 -- main's resolver: an unreadable projects.db names no project
        logger.debug("failed to resolve project for cwd", exc_info=True)
        return None
    return None if project is None else {
        "id": project.id, "slug": project.slug, "name": project.name, "primary_path": project.primary_path}


def _cli_startup_notices(enabled):
    """The lines main's HermesCLI printed under its banner, computed where the tools run: the toolset
    availability warning (``cli.py::_show_tool_availability_warnings``). The classic CLI renders them
    with its own console."""
    notices: dict = {"tool_availability_warnings": []}
    with contextlib.suppress(Exception):
        from hermes_cli.tool_availability_notices import (
            current_terminal_backend, filter_to_enabled_toolsets, tool_availability_warning_lines)
        from model_tools import check_tool_availability
        from tools.terminal_tool import terminal_backend_unavailable_reason
        from toolsets import resolve_toolset
        _, unavailable = check_tool_availability()
        unavailable = filter_to_enabled_toolsets(unavailable, enabled or [], resolve_toolset)
        notices["tool_availability_warnings"] = tool_availability_warning_lines(
            unavailable, terminal_reason=terminal_backend_unavailable_reason(),
            terminal_backend=current_terminal_backend())
    return notices


def _unknown_toolsets(enabled, config):
    """Main's "Unknown toolsets" startup warning (``HermesCLI._init_toolsets``), judged where the plugins
    load: the session's toolset names the profile's registry, MCP servers, plugin toolsets and platform
    bundles cannot place (an uninstalled plugin's stale ``platform_toolsets`` entry)."""
    if "all" in enabled or "*" in enabled:
        return []
    with contextlib.suppress(Exception):
        from hermes_cli.toolset_validation import saved_toolset_resolver
        known = saved_toolset_resolver(config)
        return [name for name in enabled if not known(name)]
    return []


def _cli_skills():
    """``hermes_cli.banner.get_available_skills`` as main's classic CLI computed it: ``cmd_chat`` pins
    ``HERMES_KANBAN_BOARD`` before HermesCLI starts, so ``environments: [kanban]`` skills are offered.
    The owner never sets that env; the kanban relevance is scoped to this scan (a ContextVar), which the
    skill catalog caches apart from the other surfaces' view, so each session's inventory (every hub viewer
    reconnecting after a restart asks for one) does not scan the skill trees again."""
    from tools import skills_tool
    from tools.kanban_toolset_context import scoped_kanban_toolset_selection
    with scoped_kanban_toolset_selection(["kanban"]):
        found = skills_tool.find_all_skills()
    grouped: dict[str, list[str]] = {}
    for skill in found:
        grouped.setdefault(skill.get("category") or "general", []).append(skill["name"])
    return grouped


def _session_provider(view, config=None):
    from hermes_cli.runtime_provider_custom import session_provider_identity
    return session_provider_identity(getattr(view, "provider", None), getattr(view, "requested_provider", None),
                                     getattr(view, "base_url", None), getattr(view, "model", None), config=config)


#: The banner sections every session of a profile shares (its git branch and project by folder, the tool
#: snapshot of a policy, the availability of a toolset list, the skills, MCP servers and notices) are reused
#: for this long once built. The hub re-attaches every chat it watches one after the other when its socket
#: moves to the gateway that took over (a ``session.resume`` each), and each resume built them all again: on a
#: busy node that was most of each resume, the chats behind it waited (a streaming reply among them paused for
#: seconds) and the API turns of that moment waited for the CPU. A cold ``session.info`` builds them anew.
INVENTORY_REUSE_S = 10.0
_REUSE_MAX = 512
_reused: dict = {}
_reuse_locks: dict = {}
_reuse_guard = threading.Lock()
_reuse_window = contextvars.ContextVar("inventory_reuse_s", default=0.0)


def _policy_key(policy):
    """The frozen policy as a key, without the session's own reference to its secrets (the inventory reads
    ``policy.config(secrets=False)``), so sessions alike but for it share; None when it cannot be one."""
    if policy is None:
        return None
    try:
        if getattr(policy, "config_secret_ref", None) is not None:
            policy = dataclasses.replace(policy, config_secret_ref=None)
        hash(policy)
    except (TypeError, ValueError):
        return False
    return policy


def _config_key(config):
    """What a section read of the session's resolved config: a config edit builds it anew."""
    try:
        return hashlib.sha1(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()
    except (TypeError, ValueError):
        return False


def _section(authority, name, key, build):
    """``build()``, or a copy of what it returned for the same profile, *name* and *key* within the reuse
    window of this call (none outside :func:`reused_session_inventory`). Callers of one key wait for one build."""
    window = _reuse_window.get()
    if window <= 0 or key is False or (isinstance(key, tuple) and any(part is False for part in key)):
        return build()
    from gateway.session_poll_cache import poll_generation
    # Git and projects.db know nothing about state.db. A transcript write (or
    # a contended generation probe) must not spawn Git and reopen projects.db
    # per viewer. Keep the same per-authority, per-folder expiry and cold bypass.
    generation = None if name in ('branch', 'project') else poll_generation(authority)
    if generation is not None and name in ('availability', 'cli_notices'):
        from tools.registry import check_fn_cache_epoch, registry
        key = key, registry.current_scope_key(), registry._generation, check_fn_cache_epoch()
        window = 60.0
    full = (id(authority), getattr(authority, "profile_id", None), name, key, generation)
    try:
        hash(full)
    except TypeError:
        return build()
    with _reuse_guard:
        lock = _reuse_locks.setdefault(full, threading.Lock())
    with lock:
        hit = _reused.get(full)
        if hit is not None and time.monotonic() - hit[0] < window:
            return copy.deepcopy(hit[1])
        value = build()
        with _reuse_guard:
            if len(_reused) >= _REUSE_MAX:
                now = time.monotonic()
                stale = [k for k, (t, _) in _reused.items() if now - t >= window] or list(_reused)[: _REUSE_MAX // 2]
                for k in stale:
                    _reused.pop(k, None)
                    if k != full:
                        _reuse_locks.pop(k, None)
            _reused[full] = (time.monotonic(), value)
        return copy.deepcopy(value)


def forget_reused_inventories() -> None:
    """Drop every reused section (tests; a change the next resume must show at once)."""
    with _reuse_guard:
        _reused.clear()
        _reuse_locks.clear()


def session_inventory(authority, policy, agent, cwd):
    """Main's banner/status fields for one session. Each section degrades to main's empty value on
    its own, so one failing builder never blanks the others (main wrapped each in ``suppress``)."""
    from gateway.session_authorities import owner_scope
    from tui_gateway import git_probe
    pkey = _policy_key(policy)
    info: dict = {"tools": {}, "skills": {}, "mcp_servers": [], "version": "", "release_date": "",
                  "update_behind": None, "update_command": "",
                  "branch": _section(authority, "branch", cwd, lambda: git_probe.branch(cwd)) if cwd else "",
                  "project": _section(authority, "project", cwd, lambda: _project(cwd))}
    with owner_scope(authority):
        config = policy.config(authority, secrets=False) if policy is not None else {}
        ckey = _config_key(config) if _reuse_window.get() > 0 else None
        if agent is not None:
            from agent.voice_turn_route import session_runtime_view
            info["provider"] = _session_provider(session_runtime_view(agent), config if policy is not None else None)
            info["tools"] = _grouped(getattr(agent, "tools", None))
            info["system_prompt"] = getattr(agent, "_cached_system_prompt", "") or ""
            compressor = getattr(agent, "context_compressor", None)
            if compressor is not None and getattr(compressor, "context_length", None):
                info["context_length"] = compressor.context_length
            enabled = list(getattr(agent, "enabled_toolsets", None) or [])
        else:
            info["provider"] = str((config.get("model") or {}).get("provider") or "")
            enabled = []
            if policy is not None:
                def _tool_snapshot():
                    names, tools = _policy_tools(policy, config)
                    return names, _grouped(tools)

                try:
                    enabled, grouped = _section(authority, "policy_tools", (pkey, ckey), _tool_snapshot)
                    info["tools"] = grouped
                except Exception:  # health: allow BLE001 -- main's suppress: the banner shows no tools, not an error
                    logger.warning("session inventory: tool snapshot failed", exc_info=True)
        info["enabled_toolsets"] = sorted(enabled)
        toolsets = tuple(enabled)
        with contextlib.suppress(Exception):
            # The classic CLI banner colours lazy (yellow) / disabled (red) tools from this.
            from hermes_cli.banner import compute_toolset_availability
            info["tool_availability"] = _section(authority, "availability", (ckey, toolsets),
                                                 lambda: compute_toolset_availability(enabled))
        if policy is not None and policy.source == "cli":
            info.update(_section(authority, "cli_notices", (pkey, ckey, toolsets), lambda: {
                **_cli_startup_notices(enabled), "unknown_toolsets": _unknown_toolsets(enabled, config)}))
        with contextlib.suppress(Exception):
            if policy is not None and policy.source == "cli":
                info["skills"] = _section(authority, "cli_skills", ckey, _cli_skills)
            else:
                from hermes_cli.banner import get_available_skills
                info["skills"] = _section(authority, "skills", ckey, get_available_skills)
        with contextlib.suppress(Exception):
            from tools.mcp_tool_discovery import get_mcp_status
            info["mcp_servers"] = _section(authority, "mcp", ckey, get_mcp_status)
    with contextlib.suppress(Exception):
        from hermes_cli import __release_date__
        from hermes_cli.version_info import get_version_info
        info.update(version=get_version_info().base_version, release_date=__release_date__)
    with contextlib.suppress(Exception):
        from hermes_cli.banner import get_update_result
        from hermes_cli.config import recommended_update_command
        _start_update_prefetch()
        # Two assignments, as on main: a failing command lookup still reports update_behind.
        info["update_behind"] = get_update_result(timeout=0.5)
        info["update_command"] = _section(authority, "update_command", None, recommended_update_command)
    return info


def reused_session_inventory(authority, policy, agent, cwd, *, reuse_s=None):
    """:func:`session_inventory` whose profile-wide sections built within *reuse_s* seconds
    (:data:`INVENTORY_REUSE_S`) stand; the agent's own sections are read each time."""
    token = _reuse_window.set(INVENTORY_REUSE_S if reuse_s is None else reuse_s)
    try:
        return session_inventory(authority, policy, agent, cwd)
    finally:
        _reuse_window.reset(token)


async def snapshot_info(authority, ref, *, reuse=True, for_input=False, generation=None, check_row=False):
    """``local_session_info`` plus main's inventory, the builders run off the owner loop. *reuse*: the profile-wide
    sections built moments ago stand (``reused_session_inventory``); a cold ``session.info`` builds them anew."""
    from gateway.session_authorities import require_serving
    from gateway.session_local import local_session_info
    from gateway.session_policy import policy_for_source
    from gateway.session_usage import snapshot_usage
    from persistence.core.errors import AuthorityRefusal
    live = authority.sessions[ref.session_id]
    source, route = live.source, live.route

    def build():
        from gateway.session_poll_cache import poll_snapshot
        if check_row:
            # The live poll needs a logical row even when its displayed title comes
            # from a rotated target. Check it in this worker, before any projection.
            from gateway.session_persistence import authority_persistence
            if authority_persistence(authority).sessions.get(ref.session_id, compact=True) is None:
                raise AuthorityRefusal('not_found')
            require_serving(authority)
        fence = generation
        if fence is None and reuse and getattr(authority, 'persistence', None) is not None:
            fence = authority.persistence.sessions.read_generation()
        with poll_snapshot(authority, fence):
            return fields()

    def fields():
        if authority.sessions.get(ref.session_id) is not live or live.source is not source or live.route != route:
            raise AuthorityRefusal('not_found')
        info = local_session_info(authority, ref)
        policy = policy_for_source(authority.runner, source)
        agent = authority.agent(ref)
        if for_input:
            from agent.voice_turn_route import session_runtime_view
            from gateway.session_authorities import owner_scope
            with owner_scope(authority):
                config = policy.config(authority, secrets=False) if policy is not None else None
                provider = (_session_provider(session_runtime_view(agent), config) if agent is not None
                            else str(((config or {}).get('model') or {}).get('provider') or ''))
            inventory = {'provider': provider}
        else:
            inventory = reused_session_inventory(authority, policy, agent, info.get('cwd'), reuse_s=None if reuse else 0.0)
        return info, inventory, snapshot_usage(authority, ref, agent)

    try:
        info, inventory, usage = await asyncio.to_thread(build)
    except KeyError:
        if authority.sessions.get(ref.session_id) is not live:
            raise AuthorityRefusal('not_found') from None
        raise
    require_serving(authority)
    if authority.sessions.get(ref.session_id) is not live or live.source is not source or live.route != route:
        raise AuthorityRefusal('not_found')
    if info.get('tool_count') is None:
        # A lazy session: the tools its first turn loads (the banner's own count).
        info['tool_count'] = sum(len(names) for names in (inventory.get('tools') or {}).values())
    if usage is not None:
        info['usage'] = usage
    return {**inventory, **info}


def agent_inventory(agent) -> dict:
    """The banner fields only a built agent knows (main's ``_session_info`` read them off it): the
    tools it loaded, its cached system prompt (the ``▸ System Prompt`` row), provider and context
    length. Cheap attribute reads, safe on the agent thread at turn end."""
    info: dict = {}
    with contextlib.suppress(Exception):
        from agent.voice_turn_route import session_runtime_view
        info["provider"] = _session_provider(session_runtime_view(agent))
    with contextlib.suppress(Exception):
        info["tools"] = _grouped(getattr(agent, "tools", None))
    info["system_prompt"] = getattr(agent, "_cached_system_prompt", "") or ""
    compressor = getattr(agent, "context_compressor", None)
    if compressor is not None and getattr(compressor, "context_length", None):
        info["context_length"] = compressor.context_length
    return info


def publish_settled_info(turn, agent) -> None:
    """Main's end-of-turn ``session.info`` (``session_workdir._emit_settled_session_info``) for a local
    viewer: the first turn builds the agent, so this is when the banner's ``▸ System Prompt`` row, the
    agent's tool list and provider first become known. Never breaks the turn.

    A ``model_override`` admission (``/model --once``, ``/moa``) built its agent on the one-turn
    route. That agent must not become the route Desktop, the TUI, and resume read. Drop it from
    the cache (released once this turn's running slot clears) and publish the model and provider
    of the policy route, both from one read of the profile."""
    if agent is None:
        return
    with contextlib.suppress(Exception):
        from gateway.session_cli_turn import cli_turn
        from gateway.session_contract import SessionRef
        from gateway.session_local import local_session_info
        from gateway.session_policy import policy_for_source
        authority, session_id, _generation = turn._approval_owner
        message_id = getattr(getattr(turn, "_ctx", None), "inbound_message_id", None)
        one_turn = bool(cli_turn(message_id).get("model_override"))
        live = None
        if one_turn:
            sessions = getattr(authority, "sessions", None)
            live = sessions.get(session_id) if hasattr(sessions, "get") else None
            evict = getattr(getattr(turn, "_runner", None), "_evict_cached_agent", None)
            if live is not None and callable(evict):
                try:
                    evict(live.route, release_after_turn=True)
                except Exception:
                    logger.debug("one-turn agent cache drop failed", exc_info=True)
        ref = SessionRef(authority.profile_id, session_id)
        info = {**agent_inventory(agent), **local_session_info(authority, ref)}
        if one_turn and live is not None:
            try:
                runner = getattr(authority, "runner", None) or turn._runner
                policy = policy_for_source(runner, live.source)
            except Exception:
                logger.debug("one-turn policy route unavailable", exc_info=True)
                policy = None
            if policy is not None:
                config, info["model"] = policy.effective(authority, secrets=False)
                section = config.get("model")
                provider = section.get("provider") if isinstance(section, dict) else None
                if provider:
                    info["provider"] = provider
        turn._publish_execution("session.info", info)

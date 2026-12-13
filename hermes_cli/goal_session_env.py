"""Run /goal quality gates on the session's own terminal environment.

A chat bound to a device (or an ssh/container backend) keeps its project on that machine: the
declared session workspace is not a directory on the Hermes host, and a gate run here would check
nothing. This module sends a gate through the same environment the agent's terminal tool uses, with
the same pre-exec and approval guards, and reports the exit code, output tail and timeout the way
the local ``run_gate`` does. Local (host filesystem) sessions never reach it.
"""

from __future__ import annotations

import json
import logging
import posixpath
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)

# The device router (the Talaria device plugin, v0.32.55 and later) marks a command that never ran
# because its device is not connected with this value in the result's ``not_run`` field.
NOT_RUN_DEVICE_OFFLINE = "device_offline"
_OFFLINE_EXIT = 255  # what older routers return for such a command, with no marker


@dataclass
class GateRun:
    passed: bool
    exit_code: int
    tail: str


class GateNotRun(Exception):
    """The gate did not run. ``offline``: its environment is unreachable now (a later check may
    run it, nothing was spent); otherwise a guard refused it (the user must act)."""

    def __init__(self, reason: str, *, offline: bool = False):
        super().__init__(reason)
        self.reason, self.offline = reason, offline


def _is_offline(result: dict[str, Any]) -> bool:
    marker = result.get("not_run")
    if marker is not None:
        return marker == NOT_RUN_DEVICE_OFFLINE
    # TODO(remove once the Talaria plugin with the ``not_run`` marker has shipped, one release after
    # v0.32.55): routers without the marker are told only by their message text.
    out = str(result.get("output") or "")
    return result.get("returncode") == _OFFLINE_EXIT and "not connected" in out and "did not run" in out


def _offline_reason(output: str) -> str:
    text = output.strip().strip("[]")
    return text or "the session's environment is not connected"


def remote_env(task_id: str, *, create: bool = True) -> Optional[Any]:
    """The session's terminal environment when it is another machine's (a device, ssh), else None.
    Never creates a local or container environment: their backends answer None from configuration."""
    from tools import terminal_tool as tt
    from tools.environments.base import env_uses_host_filesystem

    try:
        env_type = str(tt._get_env_config().get("env_type") or "local")
        # Container backends (docker, modal) keep their old behaviour: the gate runs on the host in the
        # workspace the container mounts. A machine backend (a device, ssh) has no such mount.
        if env_type == "local" or tt._is_container_backend(env_type):
            return None
        plan = tt._plan_execution("true", task_id=task_id, timeout=None, background=False, _host_local=False)
        if create:
            env = tt._acquire_env(plan, task_id)
        else:
            with tt._env_lock:
                env = tt._lookup_active_env(plan.effective_task_id, task_id)
    except Exception:
        logger.debug("goal gates: no session environment for %s", task_id, exc_info=True)
        return None
    return None if env is None or env_uses_host_filesystem(env) else env


def remote_anchor(path: str, task_id: str) -> str:
    """*path* as an absolute path on the session's remote machine, or "" when the session is local
    (or the path needs no anchor). A relative path starts where the session's commands last ended,
    else in the workspace the chat declared, which is a folder of that machine, not of this host."""
    if not path or path.startswith("~") or posixpath.isabs(path) or remote_env(task_id, create=False) is None:
        return ""
    from agent.runtime_cwd import scoped_session_cwd
    from tools.terminal_tool import get_session_cwd

    for base in (get_session_cwd(task_id), scoped_session_cwd()):
        if base and posixpath.isabs(str(base)):
            return posixpath.normpath(posixpath.join(str(base), path))
    return ""


@contextmanager
def session_scope(session_id: str) -> Iterator[None]:
    """Name *session_id* as the running session while a gate runs: the device router picks the
    chat's machine from it, and the goal check runs outside the turn that set it."""
    from gateway.session_context import scoped_current_session_id

    with scoped_current_session_id(session_id):
        yield


def _blocked_reason(exc: Any) -> str:
    try:
        data = json.loads(exc.result_json)
    except (TypeError, ValueError, AttributeError):
        return str(exc)
    why = data.get("error") or data.get("description") or data.get("status") or "refused"
    if data.get("approval_pending"):
        why = f"waiting for approval: {data.get('description') or 'command flagged'}"
    return str(why)


def run_on_session_env(command: str, *, timeout: int, task_id: str, env: Any, tail_chars: int) -> GateRun:
    """Run one gate command on *env* under the terminal tool's guards. Raises ``GateNotRun``."""
    from tools import terminal_tool as tt

    plan = tt._plan_execution(command, task_id=task_id, timeout=timeout, background=False, _host_local=False)
    session_key = tt.session_cwd_key(task_id, task_id)
    try:
        cwd = tt._resolve_command_cwd(workdir=None, default_cwd=plan.cwd, session_key=session_key,
                                      env_type=plan.env_type, env=env)
        tt._pre_exec_block(command, env=env, env_type=plan.env_type, cwd=cwd, workdir=None,
                           session_key=session_key)
        tt._run_approval_guards(command, plan.env_type, plan.config, force=False)
    except tt._Rejected as exc:
        raise GateNotRun(_blocked_reason(exc)) from exc
    try:
        result = env.execute(command, timeout=timeout, cwd=cwd, bounded_capture=True, allow_cwd_fallback=True)
    except Exception as exc:
        if type(exc).__name__ == "EnvironmentConnectionError":
            raise GateNotRun(str(exc), offline=True) from exc
        return GateRun(False, -1, f"[gate could not run: {type(exc).__name__}: {exc}]")
    if not isinstance(result, dict):
        return GateRun(False, -1, f"[gate could not run: unexpected result {type(result).__name__}]")
    if _is_offline(result):
        raise GateNotRun(_offline_reason(str(result.get("output") or "")), offline=True)
    output = str(result.get("output") or "")
    code = result.get("returncode")
    code = result.get("exit_code") if code is None else code
    if result.get("hermes_timed_out") or code == 124:
        return GateRun(False, -1, (output + f"\n[gate timed out after {timeout}s]")[-tail_chars:])
    if not isinstance(code, int):
        return GateRun(False, -1, (output + "\n[gate ended without an exit code]")[-tail_chars:])
    return GateRun(code == 0, code, output[-tail_chars:])

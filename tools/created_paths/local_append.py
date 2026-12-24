"""Conservative HOME evidence for a ready local Bash append preflight.

The process HOME alone is not the command HOME: Bash can run a startup hook,
source a task/ancestor snapshot, and restore per-profile values. Only skip the
HOME shell when the real spawn environment and a plain own snapshot agree.
Never evaluate the file or carry an observed home between commands.
"""

from __future__ import annotations

import os
import re
import stat
import sys
from dataclasses import dataclass
from typing import Any, Callable

Run = Callable[[str], tuple[int, str]]


@dataclass(frozen=True)
class _LocalCommandRun:
    run: Run
    plain_home: Callable[[], str]

    def __call__(self, script: str) -> tuple[int, str]:
        return self.run(script)


def env_run(env: Any, cwd: str | None = None) -> Run:
    from tools.environments.local import LocalEnvironment

    def run(script: str) -> tuple[int, str]:
        res = env.execute(script, cwd=cwd or "", timeout=60)
        return int(res.get("returncode", 1) or 0), str(res.get("output", "") or "")

    # A subclass might confine paths or customize startup even though it is local.
    if type(env) is LocalEnvironment and sys.platform == "linux" and env._snapshot_ready:
        return _LocalCommandRun(run, lambda: _plain_local_home(env, cwd or env.cwd))
    return run


def plain_append_home(run: Run, command: str, candidates: dict) -> str:
    """Only consider a single resolved absolute append. Candidate extraction stays unchanged."""
    paths = candidates["paths"]
    if (type(run) is _LocalCommandRun and ">>" in command and len(paths) == 1 and paths[0][0] == "abs"
            and not (candidates["parents"] or candidates["mktemp"] or candidates["volumes"])):
        return run.plain_home()
    return ""


# The non-executable subset of Bash `export -p` this optimization understands:
# plain scalars only, without expansions, attributes, functions or aliases.
_EXPORT = re.compile(rb'declare -x ([A-Za-z_][A-Za-z_0-9]*)(?:="((?:[^"\\$`\x00-\x1f]|\\["\\$`])*)")?')
_GENERATION = re.compile(rb'__hermes_sgen=[0-9a-f]{32}')
_SIMPLE_HOME = re.compile(r'/[^"\\$`\s]*(?: [^"\\$`\s]+)*')
_MAX_SNAPSHOT_BYTES = 64 * 1024
_STARTUP_NAMES = {"ENV", "SHELLOPTS", "BASHOPTS", "POSIXLY_CORRECT", "IFS", "CDPATH", "GCONV_PATH", "LOCPATH"}
_STARTUP_PREFIXES = ("BASH_", "LD_", "DYLD_", "_HERMES_RUNTIME_PASSTHROUGH_")


def _changes_startup(name: str) -> bool:
    return name in _STARTUP_NAMES or name.startswith(_STARTUP_PREFIXES)


def _snapshot_home(path: str) -> str:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as snapshot:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                or info.st_mode & 0o077 or not 0 < info.st_size <= _MAX_SNAPSHOT_BYTES):
            return ""
        data = snapshot.read(_MAX_SNAPSHOT_BYTES + 1)
    if len(data) != info.st_size or not data.endswith(b"\n"):
        return ""
    lines = data[:-1].split(b"\n")
    if _GENERATION.fullmatch(lines[0]):
        lines = lines[1:]
    if lines[-3:] == [b"shopt -s expand_aliases", b"set +e", b"set +u"]:
        lines = lines[:-3]  # The fixed bootstrap epilogue, not user shell code.
    home = ""
    for line in lines:
        match = _EXPORT.fullmatch(line)
        if match is None or _changes_startup(match[1].decode("ascii")):
            return ""
        if match[1] == b"HOME":
            if home or match[2] is None:
                return ""
            home = match[2].decode("utf-8")
            if not _SIMPLE_HOME.fullmatch(home):
                return ""
    return home


def _plain_local_home(env, cwd: str) -> str:
    from tools.environments.local import _find_bash, _make_run_env

    if (not env._snapshot_ready or not cwd.startswith("/")
            or (os.getuid(), os.getgid()) != (os.geteuid(), os.getegid())):
        return ""
    try:
        # The in-memory secret declarations restore only their own names after the snapshot.
        # Any credential-shaped export lands there (the gateway's config bridge always exports
        # an empty TERMINAL_DOCKER_SHARED_CONTAINER_KEY), so only HOME or a startup name defers.
        if any(name == "HOME" or _changes_startup(name) for name in env._secret_handoff.names()):
            return ""
        if not (home := _snapshot_home(env._shell_state_paths()[0])):
            return ""
        # Resolve through the executor. Only the standard Bash, not a custom
        # wrapper or sh fallback, has the startup/snapshot rules below.
        bash = _find_bash()
        if (not os.path.isabs(bash) or os.path.basename(bash) != "bash"
                or os.path.realpath(bash) not in ("/usr/bin/bash", "/bin/bash")):
            return ""
        if os.path.realpath(cwd) != cwd or not os.path.isdir(cwd) or not os.access(cwd, os.X_OK, effective_ids=True):
            return ""
        if "HOME" in env._snapshot_excluded_passthrough_names():
            return ""
        # Check the real launch env, including the current profile and client.
        # An inherited BASH_ENV can even make HOME readonly before sourcing.
        run_env = _make_run_env(env.env)
        if home != run_env.get("HOME") or any(
            not isinstance(name, str) or not isinstance(value, str)
            or _changes_startup(name) or value.startswith("() {")
            for name, value in run_env.items()
        ):
            return ""
        return home
    except (OSError, ValueError, RuntimeError):
        return ""

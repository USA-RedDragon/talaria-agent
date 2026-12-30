from __future__ import annotations

import functools
import posixpath
import re
import shlex
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping

from tools.created_paths.command_text import split_words

Run = Callable[[str], tuple[int, str]]

_XDG_CACHE_DIRS = ("go-build", "golangci-lint", "pip", "uv", "pnpm", "ccache", "zig", "tinygo", "mozilla")
_HOME_CACHE_DIRS = (
    "go/pkg/mod", ".cargo/registry", ".cargo/git", ".rustup", ".npm", ".local/share/pnpm",
    ".gradle/caches", ".m2/repository", ".config/talaria/tmp",
)
_ENV_DIRS = {
    "GOCACHE": ("",), "GOMODCACHE": ("",), "GOLANGCI_LINT_CACHE": ("",),
    "GOPATH": ("pkg/mod",), "npm_config_cache": ("",), "NPM_CONFIG_CACHE": ("",),
    "CARGO_HOME": ("registry", "git"), "RUSTUP_HOME": ("",), "PIP_CACHE_DIR": ("",), "UV_CACHE_DIR": ("",),
    "ZIG_GLOBAL_CACHE_DIR": ("",), "CCACHE_DIR": ("",), "GRADLE_USER_HOME": ("caches",),
    "PNPM_HOME": ("store",), "npm_config_store_dir": ("",), "NPM_CONFIG_STORE_DIR": ("",),
    "XDG_DATA_HOME": ("pnpm/store",), "XDG_CACHE_HOME": _XDG_CACHE_DIRS,
}
_TOOL_DIRS = dict.fromkeys(("go_build_cache", "go_module_cache", "pnpm_store", "npm_cache"), ("",))
_ABSOLUTE_ENV = {"GOCACHE", "GOMODCACHE", "GOPATH", "GOLANGCI_LINT_CACHE", "XDG_CACHE_HOME", "XDG_DATA_HOME", *_TOOL_DIRS}
_ALL_DIRS = _ENV_DIRS | _TOOL_DIRS
_REFERENCE = re.compile(r"^~(?=/|$)|^\$(?:HOME\b|\{HOME\})(?=/|$)")
_ASSIGNMENT = re.compile(r"^([A-Za-z_][A-Za-z_0-9]*)=(.*)$")


def within(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def cached_trace(entry: dict, roots: frozenset) -> bool:
    path = entry.get("path")
    return entry.get("source") == "trace" and isinstance(path, str) and bool(roots) and _inside_any(path, roots)


@functools.lru_cache(maxsize=256)
def _prefixes(roots: frozenset) -> frozenset:
    return frozenset(r.rstrip("/") + "/" for r in roots)


def _inside_any(path: str, roots: frozenset) -> bool:
    """``any(within(path, root) for root in roots)``, by the path's own prefixes."""
    if path in roots:
        return True
    prefixes = _prefixes(roots)
    i = path.find("/")
    while i >= 0:
        if path[:i + 1] in prefixes:
            return True
        i = path.find("/", i + 1)
    return False


def absolute_path(value: object) -> bool:
    return isinstance(value, str) and value.startswith("/") and not any(c in value for c in "\0\r\n\t")


def _usable_root(root: str, home: str) -> bool:
    return bool(root.rstrip("/")) and not (home and within(home, root))


def _path(value: str, home: str, cwd: str = "") -> str:
    if home:
        value = _REFERENCE.sub(lambda _: home, value)
    if not value or any(c in value for c in "$`\0\r\n\t"):
        return ""
    if cwd and absolute_path(cwd) and not value.startswith("~") and not absolute_path(value):
        value = posixpath.join(cwd, value)
    return posixpath.normpath(value) if absolute_path(value) else ""


def cache_roots(home: str, env: Mapping[str, str] | None = None, cwd: str = "") -> set[str]:
    roots = set()
    if absolute_path(home):
        roots.update(posixpath.join(home, part) for part in _HOME_CACHE_DIRS)
        roots.update(posixpath.join(home, ".cache", part) for part in _XDG_CACHE_DIRS)
    for key, value in (env or {}).items():
        if key == "GOPATH":
            value = value.split(":", 1)[0]
        base = _path(value, home, "" if key in _ABSOLUTE_ENV else cwd)
        if base:
            if key == "pnpm_store" and re.fullmatch(r"v[0-9]+", posixpath.basename(base)):
                base = posixpath.dirname(base)
            roots.update(posixpath.join(base, part) if part else base for part in _ALL_DIRS[key])
    return {root for root in roots if _usable_root(root, home)}


def command_cache_roots(command: str, home: str, cwd: str = "") -> set[str]:
    """Resolve only literal shell assignments; never execute or expand arbitrary command text."""
    return set(_plan_roots(_command_plan(command), home, cwd))


@functools.lru_cache(maxsize=4096)
def _plan_roots(plan: tuple, home: str, cwd: str = "") -> frozenset:
    roots: set[str] = set()
    for cd, env in plan:
        if cd is not None:
            cwd = _path(cd, home, cwd)
        else:
            roots.update(cache_roots(home, dict(env), cwd))
    return frozenset(roots)


class CommandPlans:
    """Keep parsed assignments with a loaded ledger, not the HOME they resolved against."""

    def __init__(self):
        self._plans = {}
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    def __len__(self):
        return len(self._plans)

    def remember(self, command):
        with self._lock:
            plan = self._plans.get(command)
            if plan is None:
                self.misses += 1
                plan = self._plans[command] = _command_plan(command)
            else:
                self.hits += 1
            return plan

    def roots(self, command, home):
        return _plan_roots(self.remember(command), home)


_CACHE_ASSIGNMENT = re.compile("(?:" + "|".join(_ENV_DIRS) + ")=")


@functools.lru_cache(maxsize=1 << 15)
def _command_plan(command: str) -> tuple:
    """The ``cd`` targets and cache assignments of ``command`` in order, read once per command text; empty when it
    assigns no cache folder."""
    if "=" not in command or not _CACHE_ASSIGNMENT.search(command.replace("'", "").replace('"', "").replace("\\", "")):
        return ()
    plan: list[tuple] = []
    assigns = False
    for words in split_words(command) or ():
        if words[0] == "cd" and len(words) == 2:
            plan.append((words[1], None))
            continue
        env = {}
        for word in words[1:] if words[0] in ("env", "export") else words:
            match = _ASSIGNMENT.fullmatch(word)
            if match is None:
                break
            key, value = match.groups()
            if key in _ENV_DIRS:
                env[key] = value
        if env:
            plan.append((None, tuple(env.items())))
            assigns = True
    return tuple(plan) if assigns else ()


_PROBE_ENV = "\n".join(f'''printf 'CACHE\\t%s\\t%s\\n' {key} "${{{key}-}}"''' for key in (*_ENV_DIRS, "HOME", "PWD"))
_PROBE_TOOLS = r'''
if command -v go >/dev/null 2>&1; then
    paths=$(GOTOOLCHAIN=local timeout 2 go env GOCACHE GOMODCACHE 2>/dev/null) && case "$paths" in
    *'
'*) printf 'CACHE\tgo_build_cache\t%s\nCACHE\tgo_module_cache\t%s\n' "${paths%%'
'*}" "${paths#*'
'}" ;;
    esac
fi
if command -v pnpm >/dev/null 2>&1; then
    path=$(COREPACK_ENABLE_NETWORK=0 npm_config_manage_package_manager_versions=false npm_config_offline=true \
        timeout 2 pnpm store path 2>/dev/null) && printf 'CACHE\tpnpm_store\t%s\n' "$path"
fi
if command -v npm >/dev/null 2>&1; then
    path=$(timeout 2 npm --offline --logs-max=0 config get cache 2>/dev/null) && printf 'CACHE\tnpm_cache\t%s\n' "$path"
fi
true
'''


def backend_cache_env(run: Run) -> dict[str, str]:
    """Allowlisted values from the command backend, never the gateway's own environment."""
    try:
        status, output = run(f"(\n{_PROBE_ENV}\n{_PROBE_TOOLS}\n)")
    except Exception:
        return {}
    if status != 0:
        return {}
    env = {}
    for row in output.splitlines():
        parts = row.split("\t", 2)
        if len(parts) == 3 and parts[0] == "CACHE" and (parts[1] in _ALL_DIRS or parts[1] in ("HOME", "PWD")) and parts[2]:
            env[parts[1]] = parts[2]
    return env


def shell_batches(words: Iterable[tuple[str, ...]]) -> Iterator[tuple[list[tuple[str, ...]], str]]:
    batch: list[tuple[str, ...]] = []
    quoted: list[str] = []
    size = 0
    for item in words:
        arg = shlex.join(item)
        length = len(arg.encode("utf-8", errors="surrogatepass")) + 1
        if batch and (len(batch) == 64 or size + length > 16_000):
            yield batch, " ".join(quoted)
            batch, quoted, size = [], [], 0
        batch.append(item)
        quoted.append(arg)
        size += length
    if batch:
        yield batch, " ".join(quoted)


_MARKER_PROBE = r'''
while [ "$#" -ge 2 ]; do
    kind=$1; d=$2; shift 2
    if [ "$kind" = root ]; then
        resolved=$(cd -P -- "$d" 2>/dev/null && pwd -P) || continue
        printf 'CACHE_ROOT\t%s\n' "$resolved"
        continue
    fi
    for f in CACHEDIR.TAG README; do
        [ -f "$d/$f" ] && [ ! -L "$d/$f" ] || continue
        marker=$(head -c 160 -- "$d/$f" 2>/dev/null) || continue
        case "${marker%%'
'*}" in
            'Signature: 8a477f597d28d172789f06886806bc55') [ "$f" = CACHEDIR.TAG ] || continue ;;
            'This directory holds cached build artifacts from the Go build system.'|\
            'This directory holds cached build artifacts from golangci-lint.') [ "$f" = README ] || continue ;;
            *) continue ;;
        esac
        printf 'MARKED\t%s\n' "$d"; break
    done
done
'''


def discover_caches(run: Run, dirs: Iterable[str], home: str, known: set[str], checked: set[str],
                    budget: float | None = None) -> set[str]:
    """Resolve configured directories, and look for cache markers on the candidate ancestors on that backend.
    With ``budget``, no batch starts once that many seconds have passed; the rest waits for a later call."""
    ancestors: set[str] = set()
    for directory in dirs:
        while _usable_root(directory, home) and directory not in ancestors:
            ancestors.add(directory)
            directory = posixpath.dirname(directory)
    if not ancestors:
        return set()
    newly_found = set()
    queries = [("root", root) for root in sorted(known - checked)]
    queries.extend(("tag", path) for path in sorted(ancestors - checked - known))
    deadline = None if budget is None else time.monotonic() + budget
    for batch, args in shell_batches(queries):
        if deadline is not None and time.monotonic() >= deadline:
            break
        try:
            status, output = run(f"(\nset -- {args}\n{_MARKER_PROBE}\n)")
        except Exception:
            break
        if status != 0:
            break
        checked.update(path for _, path in batch)
        probed_dirs = {path for kind, path in batch if kind == "tag"}
        for row in output.splitlines():
            kind, _, path = row.partition("\t")
            marked = kind == "MARKED" and path in probed_dirs
            resolved = kind == "CACHE_ROOT" and absolute_path(path) and _usable_root(path, home)
            if marked or resolved:
                newly_found.add(path)
    return newly_found

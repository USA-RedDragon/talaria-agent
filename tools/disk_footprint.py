"""Tell an agent how much disk its files take, before the disk fills.

``tools/created_paths/`` records what a chat's agents created. This module keeps a lazily refreshed total of it
(a background ``du`` of changed paths, coalesced per chat, never in the step itself), the free space
of the filesystems those paths live on (``df`` on the device) and the largest regenerable folders (build output,
dependency folders). At the start of a step, ``inject`` adds one harness note (a Hermes-written user row, not the
user's words) when

* the agent's lane (its own files and its subagents') crossed ``footprint_warn_gb``, then every further step of
  that size, or
* a filesystem its files are on has less than ``footprint_min_free_pct`` or ``footprint_min_free_gb`` free, or
* (a parent) one of its subagents crossed a step.

Each crossing is announced once. Settings: ``leftovers.footprint_*`` in the config.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import posixpath
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Optional

from agent.phase_cpu import phase_function
from tools import created_paths as cp

logger = logging.getLogger(__name__)

GB = 1024 ** 3
REGENERABLE = ("target", "node_modules", "build", "dist", ".venv", "venv", "__pycache__", ".cache", ".gradle",
               ".next", ".tox")
_LOCK = threading.RLock()
_CACHE: dict[str, dict] = {}
_PENDING: dict[str, dict] = {}
_INFLIGHT: set[str] = set()
_NEXT: dict[str, float] = {}
DEBOUNCE_S = 15.0
RETRY_S = 60.0


@dataclass(frozen=True)
class Settings:
    enabled: bool = True
    step_bytes: int = 50 * GB
    min_free_pct: float = 15.0
    min_free_bytes: int = 50 * GB
    cache_s: float = 600.0

    @classmethod
    def defaults(cls) -> Settings:
        return cls()


def settings() -> Settings:
    d = Settings.defaults()
    try:
        from hermes_cli.config import load_config_readonly
        cfg = (load_config_readonly() or {}).get("leftovers") or {}
        if not isinstance(cfg, dict):
            return d

        def num(key: str, default: float) -> float:
            v = cfg.get(key, default)
            return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 else default

        return Settings(
            enabled=cfg.get("footprint_enabled", True) is not False,
            step_bytes=int(num("footprint_warn_gb", 50) * GB) or d.step_bytes,
            min_free_pct=num("footprint_min_free_pct", 15.0),
            min_free_bytes=int(num("footprint_min_free_gb", 50) * GB),
            cache_s=num("footprint_cache_s", 600.0),
        )
    except Exception:
        logger.debug("disk footprint: unreadable settings", exc_info=True)
        return d


def reset() -> None:
    with _LOCK:
        _CACHE.clear()
        _PENDING.clear()
        _decoded_state.cache_clear()
        _SUMMARY.clear()
        _INFLIGHT.clear()
        _NEXT.clear()


def fmt(n: float) -> str:
    n = float(n)
    for unit, size in (("TB", 1024 ** 4), ("GB", GB), ("MB", 1024 ** 2), ("KB", 1024)):
        if n >= size:
            v = n / size
            return f"{v:.1f} {unit}" if v < 100 else f"{v:.0f} {unit}"
    return f"{int(n)} B"


# --- measuring ------------------------------------------------------------------------------------------

def stale(agent: Any, now: Optional[float] = None) -> bool:
    c = _CACHE.get(cp.chat_key(agent))
    return c is None or (now if now is not None else time.time()) - c["at"] >= settings().cache_s


def _script(paths: list[str], regen_paths: list[str]) -> str:
    q = cp._q
    names = " -o ".join(f"-name {q(n)}" for n in REGENERABLE)
    return (
        "(set -- " + " ".join(q(p) for p in paths) + "; " + _STAT + "; for p do "
        "if [ -e \"$p\" ] || [ -L \"$p\" ]; then "
        "s=$(timeout 300 du -sk -- \"$p\" 2>/dev/null); s=${s%%[[:space:]]*}; "
        "if [ -n \"$s\" ]; then printf 'S\\t%s\\t%s\\n' \"$s\" \"$p\"; else printf 'T\\t0\\t%s\\n' \"$p\"; fi; "
        "printf 'F\\t%s\\t%s\\n' \"$(df -Pk -- \"$p\" 2>/dev/null | awk 'NR==2{m=$6; for(i=7;i<=NF;i++) m=m\" \"$i; "
        "printf \"%s\\t%s\\t%s\", $4, $2, m}')\" \"$p\"; "
        "else printf 'M\\t0\\t%s\\n' \"$p\"; fi; done; "
        "for p in " + " ".join(q(p) for p in regen_paths) + "; do "
        "timeout 300 find \"$p\" -xdev -maxdepth 8 -type d \\( " + names + " \\) -prune -print 2>/dev/null | head -300 | "
        "while IFS= read -r d; do s=$(timeout 120 du -sk -- \"$d\" 2>/dev/null); s=${s%%[[:space:]]*}; "
        "[ -n \"$s\" ] && printf 'R\\t%s\\t%s\\t%s\\n' \"$s\" \"$p\" \"$d\"; done; done); echo DONE")


def _batches(paths):
    batch, size = [], 0
    for path in paths:
        cost = len(cp._q(path).encode()) + 1
        if batch and (size + cost > 16384 or len(batch) >= 128):
            yield batch
            batch, size = [], 0
        batch.append(path)
        size += cost
    if batch:
        yield batch


def _same(entry, prior):
    if not prior or "covered" not in entry or "covered" not in prior:
        return entry == prior
    left, right = cp.cold.children(entry), cp.cold.children(prior)
    if left is right:
        return entry == prior
    if len(left) != len(right):
        return False
    if not isinstance(left, list) or not isinstance(right, list):
        left, right = tuple(left), tuple(right)
    return left == right and {**entry, "covered": None} == {**prior, "covered": None}


def _aligned(previous, before, after):
    """Fast path for copy-on-write replacements in place and appends, without rebuilding the path index."""
    before, after = cp.cold.stored(before), cp.cold.stored(after)
    if not isinstance(before, list) or not isinstance(after, list) or len(before) > len(after):
        return None
    updates = {}
    for old, new in zip(before, after):
        if old is new or (type(old) is tuple and type(new) is tuple):
            continue
        if not isinstance(new, dict) or not new.get("exists", True):
            return None
        p = new.get("path")
        if not isinstance(old, dict) or not isinstance(p, str) or previous.get(p) is not old:
            return None
        updates[p] = new
    for new in after[len(before):]:
        if not isinstance(new, dict) or not new.get("exists", True):
            continue
        p = new.get("path")
        if not cp._valid_path(p) or p.startswith(cp.VOLUME_PREFIX):
            return None
        if p in previous or p in updates:
            return None
        updates[p] = new
    return updates


def _changes(data: dict, old: dict, full: bool) -> tuple[dict, set, set, bool]:
    previous = old.get("rows", {})
    prior = old.get("data", {})
    finished = set(data.get("finished") or ()) - set(prior.get("finished") or ())
    dirty = set()
    unique = True
    updates = None
    removed = set()
    if not full and old.get("unique"):
        updates = {} if data["entries"] is prior["entries"] else _aligned(previous, prior["entries"], data["entries"])
    if updates is not None:
        rows = previous | updates if updates else previous
        dirty.update(p for p, entry in updates.items() if not _same(entry, previous.get(p)))
        if finished:
            dirty.update(p for p, entry in rows.items() if entry.get("by") in finished)
    else:
        rows = {}
        for entry in cp.cold.stored(data["entries"]):
            if not isinstance(entry, dict) or not entry.get("exists", True):
                continue
            p = entry.get("path")
            if not isinstance(p, str):
                unique = False
                continue
            prior_row = previous.get(p)
            if entry is not prior_row and not _same(entry, prior_row):
                if not cp._valid_path(p) or p.startswith(cp.VOLUME_PREFIX):
                    unique = False
                    continue
                dirty.add(p)
            elif full or entry.get("by") in finished:
                dirty.add(p)
            if p in rows:
                unique = False
            rows[p] = entry
        if previous and not full:
            removed = previous.keys() - rows.keys()
    if previous and not full and len(dirty) < len(rows):
        parents = set(map(posixpath.dirname, dirty))
        parents.update(map(posixpath.dirname, removed))
        for p in parents:
            if p in rows:
                dirty.add(p)
            dirty.update(parent for parent in cp._ancestors(p) if parent in rows)
    return rows, dirty, removed, unique


_STAT = "stat -c 'K\t%f\t%d:%i:%y:%z:%b:%B\t%n' -- \"$@\" 2>/dev/null"


def _probe(run, script: str) -> list[str]:
    code, out = run("echo FOOTPRINT; " + script)
    lines = out.splitlines()
    if code or not lines or lines[0] != "FOOTPRINT" or lines[-1] != "DONE":
        raise OSError("incomplete footprint probe")
    return lines[1:-1]


def _stamps(run, batch: list[str]) -> dict:
    script = "(set -- " + " ".join(map(cp._q, batch)) + "; " + _STAT + "); echo DONE"
    stamps = {}
    for line in _probe(run, script):
        f = line.split("\t")
        if len(f) == 4 and f[0] == "K" and f[1].startswith("8"):
            stamps[f[3]] = f[2]
    return stamps


def _measure(run, batch, big, result):
    pending = set(batch)
    for line in _probe(run, _script(batch, [p for p in batch if p in big])):
        f = line.split("\t")
        if len(f) == 4 and f[0] == "K" and f[1].startswith("8"):
            result["stamps"][f[3]] = f[2]
        if len(f) == 3 and f[0] in ("S", "M", "T"):
            pending.discard(f[2])
        try:
            if f[0] == "S" and len(f) == 3:
                result["sizes"][f[2]] = int(f[1]) * 1024
            elif f[0] == "M" and len(f) == 3:
                result["gone"].add(f[2])
            elif f[0] == "F" and len(f) == 5 and f[1] and f[2]:
                result["fs"][f[4]] = (f[3], int(f[1]) * 1024, int(f[2]) * 1024)
            elif f[0] == "R" and len(f) == 4:
                result["regen"].setdefault(f[2], []).append((f[3], int(f[1]) * 1024))
        except ValueError:
            continue
    if pending:
        raise OSError("missing footprint rows")


def _roots(rows, old, dirty, removed):
    """Keep the ledger order for probes. Only removing a visible root can expose old descendants."""
    previous = old.get("roots")
    if previous is None or not removed.isdisjoint(previous) or any(p.endswith("/") for p in removed):
        candidates = rows
    elif len(rows) + len(removed) == len(old["rows"]):
        return previous
    else:
        added = {p for p in dirty if p not in old["rows"]}
        candidates = dict.fromkeys(p for p in rows if p in previous or p in added)
    if any(p.endswith("/") for p in candidates):
        hidden = cp._Coverage.build(set(rows), None).hidden
        return dict.fromkeys(p for p in rows if p not in hidden)
    roots = set()
    last = None
    for p in sorted(candidates, key=lambda p: p + "/"):
        if last is None or not p.startswith(last):
            roots.add(p)
            last = p + "/"
    return dict.fromkeys(p for p in candidates if p in roots)


def refresh(agent: Any, run: Any, now: Optional[float] = None) -> bool:
    """Publish one complete measurement. Only trust directory sizes until their next descendant edit."""
    key = cp.chat_key(agent)
    if not key or run is None:
        return False
    now = now if now is not None else time.time()
    s = settings()
    data = cp._snapshot(key)
    with _LOCK:
        old = _CACHE.get(key, {})
        partial = _PENDING.get(key)
        if partial and now - partial["at"] < s.cache_s and partial["step"] == s.step_bytes:
            old = partial
    expired = not old or now - old["at"] >= s.cache_s
    full = not old or (expired and old["data"] is data) or s.step_bytes != old["step"]
    rows, dirty, removed, unique = _changes(data, old, full)
    roots = _roots(rows, {} if full else old, dirty, removed)
    if not full:
        prior = old["roots"]
        if prior is not roots:
            dirty.update(roots.keys() - prior.keys())
            removed.update(prior.keys() - roots.keys())
        dirty.update(old.get("remaining", ()))
        for root in roots:
            if root.endswith("/") and any(p.startswith(root.rstrip("/") + "/") for p in dirty | removed):
                dirty.add(root)
    dirty.intersection_update(roots.keys())
    big = {p for p in dirty if rows[p].get("dir") and int(rows[p].get("size") or 0) >= s.step_bytes // 5}
    result = {"at": now, "step": s.step_bytes, "unique": unique,
              "rows": rows, "data": data, "roots": roots, "home": old.get("home", "")}
    discard = dirty | removed if removed else dirty
    for name in ("sizes", "fs", "regen", "stamps"):
        previous = old.get(name, {})
        if full:
            result[name] = {}
        elif discard:
            result[name] = previous.copy()
            for p in discard:
                result[name].pop(p, None)
        else:
            result[name] = previous
    result["gone"] = set() if full else old["gone"]
    if not full and discard:
        result["gone"] = old["gone"] - discard
    try:
        changed = (p for p in roots if p in dirty) if dirty else ()
        for batch in _batches(changed):
            candidates = [] if full or expired else [
                p for p in batch if p in old["stamps"] and p not in old.get("remaining", ())
            ]
            stamps = _stamps(run, candidates) if candidates else {}
            pending = []
            for p in batch:
                if (p in stamps and stamps[p] == old["stamps"].get(p)
                        and p in old["sizes"] and p in old["fs"]):
                    result["stamps"][p] = stamps[p]
                    result["sizes"][p] = old["sizes"][p]
                    result["fs"][p] = old["fs"][p]
                else:
                    pending.append(p)
            if pending:
                _measure(run, pending, big, result)
            dirty.difference_update(batch)
        if rows and (full or not result["home"]):
            result["home"] = cp._home(run)
    except Exception:
        result["remaining"] = dirty
        if "remaining" in old and not full:
            result["at"] = old["at"]
        with _LOCK:
            _PENDING[key] = result
        logger.debug("disk footprint: probe failed", exc_info=True)
        return False
    with _LOCK:
        _PENDING.pop(key, None)
        _CACHE[key] = result
    return True


def _kick(agent: Any, now: float, data: Optional[dict] = None) -> None:
    from gateway.resume_admission import deferring
    if deferring():
        return
    key = cp.chat_key(agent)
    with _LOCK:
        if not key or key in _INFLIGHT or now < _NEXT.get(key, 0):
            return
        if data is not None and _CACHE.get(key, {}).get("data") is data:
            return
        _INFLIGHT.add(key)

    @phase_function("gateway.background.disk_footprint")
    def work() -> None:
        delay = RETRY_S
        try:
            if refresh(agent, cp.agent_run(agent), now=now):
                delay = DEBOUNCE_S
        except Exception:
            logger.debug("disk footprint: refresh failed", exc_info=True)
        finally:
            with _LOCK:
                _NEXT[key] = now + delay
                _INFLIGHT.discard(key)

    threading.Thread(target=contextvars.copy_context().run, args=(work,), name="disk-footprint", daemon=True).start()


# --- state: what was announced ------------------------------------------------------------------------------

def _state_file(key: str):
    from hermes_constants import get_hermes_home
    from pathlib import Path
    return Path(get_hermes_home()) / "disk_footprint" / (cp._SAFE_KEY.sub("_", key)[:200] + ".json")


@lru_cache(maxsize=8)
def _decoded_state(path, text: str) -> dict:
    return json.loads(text)


def _load_state(key: str) -> dict:
    try:
        path = _state_file(key)
        text = path.read_text(encoding="utf-8")
        d = _decoded_state(path, text) if len(text) <= 512 * 1024 else json.loads(text)
        if not isinstance(d, dict):
            return {}
        state = d.copy()
        if isinstance(d.get("warned"), dict):
            state["warned"] = d["warned"].copy()
        return state
    except Exception:
        return {}


def _save_state(key: str, state: dict) -> None:
    try:
        f = _state_file(key)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.name + f".{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(state), encoding="utf-8")
        tmp.replace(f)
    except Exception:
        logger.debug("disk footprint: state not saved", exc_info=True)


# --- the note ---------------------------------------------------------------------------------------------

LANE_REBUILD_S = 60.0
SYNC_ROWS = 2000


@dataclass(frozen=True)
class _Lanes:
    """Every lane of one chat for one ledger version and one set of measured sizes: the uncovered rows, the rows
    of each creator's lane and its total."""
    data: dict
    cache: Optional[dict]
    at: float
    entries: tuple
    members: dict
    sums: dict
    coverage: Optional[cp._Coverage]
    mounts: dict
    children: dict

    def lane(self, me: str) -> list[dict]:
        return [self.entries[i] for i in self.members.get(me, ())]

    def total(self, owner: str) -> int:
        return self.sums.get(owner, 0)


_SUMMARY: dict[str, _Lanes] = {}
_BUILDS: dict[str, threading.Thread] = {}


def _visible(data: dict, cache: Optional[dict], hit: Optional[_Lanes]):
    if cache and cache.get("unique"):
        rows = cache["rows"]
        roots = cache["roots"]
        before, after = cache["data"]["entries"], data["entries"]
        updates = {} if before is after else _aligned(rows, before, after)
        if updates is not None:
            if updates:
                rows = rows | updates
                roots = _roots(rows, cache, updates, set())
            return tuple(row for path, row in rows.items() if path in roots), None
    uncovered, coverage = cp._uncovered(data["entries"], hit.coverage if hit is not None else None)
    return tuple(uncovered), coverage


def _build(data: dict, cache: Optional[dict], at: float, hit: Optional[_Lanes]) -> _Lanes:
    chat = str(data.get("chat") or "")
    entries, coverage = _visible(data, cache, hit)
    members: dict[str, list] = {}
    chains: dict[str, list[str]] = {}
    for i, entry in enumerate(entries):
        creator = str(entry.get("by") or "")
        chain = chains.get(creator)
        if chain is None:
            chain = chains[creator] = cp._chain(data, entry, chat)
        for owner in chain:
            members.setdefault(owner, []).append(i)
    children = {}
    tree = data.get("tree") or {}
    for child in sorted(tree):
        parent = tree[child]
        if isinstance(parent, str) and child != parent:
            children.setdefault(parent, []).append(child)
    return _Lanes(data, cache, at, entries, members, _totals(entries, members, cache), coverage,
                  _mounts(entries, members, cache), children)


def _mounts(entries: tuple, members: dict, cache: Optional[dict]) -> dict:
    fs = (cache or {}).get("fs")
    if not fs:
        return {}
    samples = [fs.get(entry["path"]) for entry in entries]
    mounts = {}
    for owner, indices in members.items():
        first = {}
        for i in indices:
            if sample := samples[i]:
                first.setdefault(sample[0], sample)
        mounts[owner] = tuple(first.values())
    return mounts


def _totals(entries: tuple, members: dict, cache: Optional[dict]) -> dict:
    sizes = [_size(entry, cache) for entry in entries]
    return {owner: sum(sizes[i] for i in indices) for owner, indices in members.items()}


def _update_lanes(data: dict, cache: Optional[dict], at: float, hit: Optional[_Lanes]) -> _Lanes:
    if hit is None or not (hit.data["entries"] is data["entries"] and hit.data.get("tree") is data.get("tree")
                           and hit.data.get("chat") == data.get("chat")):
        return _build(data, cache, at, hit)
    sums = hit.sums
    old, new = hit.cache or {}, cache or {}
    if any(old.get(k) != new.get(k) for k in ("sizes", "gone")):
        sums = _totals(hit.entries, hit.members, cache)
    mounts = hit.mounts if old.get("fs") is new.get("fs") else _mounts(hit.entries, hit.members, cache)
    return _Lanes(data, cache, at, hit.entries, hit.members, sums, hit.coverage, mounts, hit.children)


def _due(hit: Optional[_Lanes], data: dict, cache: Optional[dict], now: float) -> bool:
    if hit is None or hit.cache is not cache:
        return True
    return hit.data is not data and now - hit.at >= LANE_REBUILD_S


def _rebuild(key: str, data: dict, cache: Optional[dict], now: float) -> None:
    with _LOCK:
        hit = _SUMMARY.get(key)
        if key in _BUILDS or not _due(hit, data, cache, now):
            return

        @phase_function("gateway.background.disk_footprint_lanes")
        def work() -> None:
            try:
                built = _update_lanes(data, cache, now, hit)
                with _LOCK:
                    _SUMMARY[key] = built
            except Exception:
                logger.debug("disk footprint: lane sizes not built", exc_info=True)
            finally:
                with _LOCK:
                    _BUILDS.pop(key, None)

        thread = _BUILDS[key] = threading.Thread(target=work, name="disk-footprint-lanes", daemon=True)
    thread.start()


def join_lanes(timeout: float) -> None:
    """Wait for the lane builds in flight."""
    deadline = time.monotonic() + timeout
    while True:
        with _LOCK:
            pending = list(_BUILDS.values())
        if not pending:
            return
        for thread in pending:
            thread.join(max(0.0, deadline - time.monotonic()))
        if time.monotonic() >= deadline:
            return


def _on_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _lanes_of(key: str, data: dict, cache: Optional[dict], now: float) -> Optional[_Lanes]:
    """The chat's latest lane summary, rebuilt on a worker thread when the measured sizes changed or the ledger
    changed and the last build is ``LANE_REBUILD_S`` old; None until the first build is in. A small ledger is
    summed in a synchronous step itself, for every new version."""
    if len(data["entries"]) <= SYNC_ROWS and not _on_loop():
        with _LOCK:
            hit = _SUMMARY.get(key)
        if hit is not None and hit.data is data and hit.cache is cache:
            return hit
        built = _update_lanes(data, cache, now, hit)
        with _LOCK:
            _SUMMARY[key] = built
        return built
    _rebuild(key, data, cache, now)
    with _LOCK:
        return _SUMMARY.get(key)


def _size(e: dict, cache: Optional[dict]) -> int:
    if cache and e["path"] in cache["gone"]:
        return 0
    if cache and e["path"] in cache["sizes"]:
        return cache["sizes"][e["path"]]
    return int(e.get("size") or 0)


def _tilde(path: str, home: str) -> str:
    return "~" + path[len(home):] if home and (path == home or path.startswith(home.rstrip("/") + "/")) else path


def _pattern(dirs: list[str], entry: str, name: str) -> str:
    if len(dirs) == 1:
        return dirs[0]
    parts = [d.split("/") for d in dirs]
    if len({len(p) for p in parts}) == 1:
        return "/".join(c[0] if len({x[i] for x in parts}) == 1 else "*" for i, c in enumerate(zip(*parts)))
    return f"{entry}/**/{name}"


def _regen_lines(entries: list[dict], cache: Optional[dict], home: str) -> list[str]:
    if not cache:
        return []
    groups: dict[tuple[str, str], list] = {}
    for e in entries:
        for d, sz in cache["regen"].get(e["path"], ()):
            groups.setdefault((e["path"], posixpath.basename(d)), []).append((d, sz))
    out = []
    for (entry, name), items in groups.items():
        out.append((sum(s for _d, s in items),
                    f"{fmt(sum(s for _d, s in items))} of '{name}' folders (regenerable) under "
                    f"{_tilde(_pattern([d for d, _ in items], entry, name), home)}"))
    return [t for _s, t in sorted(out, reverse=True)[:3]]


def _low(fs: tuple, s: Settings) -> bool:
    _mount, avail, total = fs
    return avail < s.min_free_bytes or (total > 0 and avail * 100.0 / total < s.min_free_pct)


def step_note(agent: Any, now: Optional[float] = None, kick: bool = True) -> Optional[str]:
    """The harness note for this agent's next step, or None. Marks what it announces as announced."""
    s = settings()
    key = cp.chat_key(agent)
    if not s.enabled or not key:
        return None
    now = now if now is not None else time.time()
    try:
        data = cp._snapshot(key)
        if not data["entries"]:
            return None  # nothing recorded: no backend is touched
        if kick:
            _kick(agent, now, data)
        me = cp.creator_id(agent)
        with _LOCK:
            cache = _CACHE.get(key)
        lanes = _lanes_of(key, data, cache, now)
        if lanes is None:
            return None
        data, cache = lanes.data, lanes.cache
        with _LOCK:
            state = _load_state(key)
            warned = state.setdefault("warned", {})
            changed = False
            missing = object()

            def replace_level(name: str, level: int) -> int:
                nonlocal changed
                old = warned.get(name, missing)
                if type(old) is not int or old != level:
                    warned[name] = level
                    changed = True
                return 0 if old is missing else old

            home = (cache or {}).get("home", "")
            total = lanes.total(me)
            parts: list[str] = []

            idx = int(total // s.step_bytes) if s.step_bytes > 0 else 0
            if idx > replace_level(f"self:{me}", idx):
                parts.append(f"Your files now total {fmt(total)}")
                lane = lanes.lane(me)
                big = _regen_lines(lane, cache, home)
                if not big:
                    top = sorted(lane, key=lambda e: -_size(e, cache))[:3]
                    big = [f"{fmt(_size(e, cache))} at {_tilde(e['path'], home)}" for e in top if _size(e, cache)]
                if big:
                    parts[-1] += " (largest: " + "; ".join(big) + ")"

            for child in lanes.children.get(me, ()):
                ctotal = lanes.total(child)
                cidx = int(ctotal // s.step_bytes) if s.step_bytes > 0 else 0
                if cidx > replace_level(f"child:{child}", cidx):
                    name = (data.get("names") or {}).get(child, "")
                    parts.append(f"Subagent {child}" + (f" ({name})" if name else "") + f" now holds {fmt(ctotal)} of files")

            fs_parts = []
            for hit in lanes.mounts.get(me, ()):
                fk = f"fs:{me}:{hit[0]}"
                if _low(hit, s):
                    if not replace_level(fk, 1):
                        fs_parts.append(f"{_tilde(hit[0], home)} has {fmt(hit[1])} free of {fmt(hit[2])}")
                elif fk in warned:
                    del warned[fk]
                    changed = True
            if fs_parts:
                parts.append("; ".join(fs_parts))

            if changed:
                _save_state(key, state)
        if not parts:
            return None
        return ("[Harness note, not from the user] " + "; ".join(parts) + ". Delete build output and scratch you no "
                "longer need with leftovers now, before the disk fills.")
    except Exception:
        logger.debug("disk footprint check failed", exc_info=True)
        return None


def inject(agent: Any, messages: list, now: Optional[float] = None, kick: bool = True) -> bool:
    """Append the note, if any, as a Hermes-written user row. True when one was added."""
    text = step_note(agent, now=now, kick=kick)
    if not text:
        return False
    from agent.authorship import NOTE, injected, user_row
    from agent.message_metadata import append_message
    append_message(messages, user_row(text, injected(NOTE)))
    logger.info("disk footprint note for %s: %s", cp.creator_id(agent), text[:300])
    return True
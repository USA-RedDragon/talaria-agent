import hashlib
import json
import os
import re
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path

from hermes_cli.active_sessions import _FileLock
from hermes_constants import get_routing_process_hermes_home
from utils import atomic_write_bytes

from .base import HostRoutingError

WEIGHT_FORMATS = frozenset({"fp4", "fp6", "fp8", "mxfp8", "bf16", "fp16", "fp32", "int4", "int8"})
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.@:/+\-]{0,255}")


def validate_identifier(value: object, field: str) -> None:
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"Invalid {field}")


def _validate_entries(entries: object, *, targets: bool) -> None:
    keys = {"connection_id", "model", "selector"} if targets else {"connection_id", "model"}
    if not isinstance(entries, list) or len(entries) > 128 or (targets and not entries):
        raise ValueError("A host rule requires a nonempty targets list and optional bindings")
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict) or entry.keys() != keys:
            raise ValueError("Invalid target or release binding")
        for key in keys:
            if key != "selector" or entry[key] is not None:
                validate_identifier(entry[key], key)
        identity = (entry["connection_id"], entry["model"], entry.get("selector"))
        if identity in seen:
            raise ValueError("Duplicate target or release binding")
        seen.add(identity)


def validate_rule(rule: object) -> None:
    required = {"targets", "try_next", "formats"}
    if (not isinstance(rule, dict) or rule.keys() - {"bindings"} != required
            or type(rule["try_next"]) is not bool):
        raise ValueError("Invalid host rule")
    _validate_entries(rule["targets"], targets=True)
    _validate_entries(rule.get("bindings", []), targets=False)
    formats = rule["formats"]
    if (not isinstance(formats, list)
            or any(not isinstance(item, str) or item not in WEIGHT_FORMATS for item in formats)
            or len(set(formats)) != len(formats)):
        raise ValueError("Invalid weight formats")


def _validate_releases(rules: dict) -> None:
    releases = {}
    for release_id, rule in rules.items():
        validate_identifier(release_id, "release_id")
        validate_rule(rule)
        for entry in rule["targets"] + rule.get("bindings", []):
            key = (entry["connection_id"], entry["model"])
            if releases.setdefault(key, release_id) != release_id:
                raise ValueError("Connection and model are already bound to another exact release")


class RevisionConflict(ValueError):
    def __init__(self, expected: int, actual: int):
        self.actual_revision = actual
        super().__init__(f"Expected revision {expected}; found {actual}")


class HostRuleStateUnavailable(HostRoutingError):
    def __init__(self):
        super().__init__("Model host rules are unavailable. No request was sent.")


def _empty() -> dict:
    return {"version": 1, "revision": 0, "rules": {}}


def _encode(data: dict) -> bytes:
    return json.dumps(data, sort_keys=True, indent=2).encode("utf-8") + b"\n"


def _replace(path: Path, data: bytes) -> None:
    atomic_write_bytes(path, data, mode=0o600, fsync_dir=True)


_WORKER_POLICY_HOME: Path | None = None


def get_host_rules_home() -> Path:
    return _WORKER_POLICY_HOME if _WORKER_POLICY_HOME is not None else get_routing_process_hermes_home()


@contextmanager
def isolated_worker_policy_home(home: str | Path):
    global _WORKER_POLICY_HOME
    home = Path(home)
    if not home.is_absolute():
        raise HostRuleStateUnavailable()
    previous, _WORKER_POLICY_HOME = _WORKER_POLICY_HOME, home
    try:
        yield
    finally:
        _WORKER_POLICY_HOME = previous


class HostRuleStore:
    def __init__(self, home: Path | None = None):
        self.home = home if home is not None else get_host_rules_home()
        self.path = self.home / "model-host-rules.json"
        self.lock_path = self.path.with_suffix(".lock")
        self.last_good_path = self.path.with_suffix(".last-good.json")
        self.revision_path = self.path.with_suffix(".revision.json")

    def _has_history(self) -> bool:
        for path in (self.path, self.last_good_path, self.lock_path):
            try:
                stat = path.lstat()
            except FileNotFoundError:
                continue
            except OSError:
                return True
            if path != self.lock_path or stat.st_size:
                return True
        return False

    def read(self) -> dict:
        try:
            return self._read_snapshot()
        except HostRuleStateUnavailable:
            return self._read_snapshot()

    def _read_snapshot(self) -> dict:
        try:
            with self.revision_path.open("rb") as stream:
                marker = json.loads(stream.read(1024))
        except FileNotFoundError:
            if not self._has_history():
                return _empty()
            raise HostRuleStateUnavailable() from None
        except (OSError, UnicodeError, ValueError, RecursionError):
            raise HostRuleStateUnavailable() from None
        if (not isinstance(marker, dict) or set(marker) != {"revision", "sha256"}
                or type(marker["revision"]) is not int or marker["revision"] < 1
                or not isinstance(marker["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", marker["sha256"])):
            raise HostRuleStateUnavailable()
        for path in (self.path, self.last_good_path):
            try:
                with path.open("rb") as stream:
                    payload = stream.read(2_097_153)
                if len(payload) > 2_097_152 or hashlib.sha256(payload).hexdigest() != marker["sha256"]:
                    continue
                state = json.loads(payload)
            except (OSError, UnicodeError, ValueError, RecursionError):
                continue
            if (isinstance(state, dict) and state.keys() == {"version", "revision", "rules"}
                    and type(state["version"]) is int and state["version"] == 1
                    and type(state["revision"]) is int and state["revision"] == marker["revision"]
                    and isinstance(state["rules"], dict)):
                try:
                    _validate_releases(state["rules"])
                except ValueError:
                    continue
                return state
        raise HostRuleStateUnavailable()

    def write(self, release_id: str, rule: dict | None, *, expected_revision: int) -> dict:
        validate_identifier(release_id, "release_id")
        if type(expected_revision) is not int or expected_revision < 0:
            raise ValueError("Invalid expected_revision")
        if rule is not None:
            validate_rule(rule)
        self.home.mkdir(parents=True, exist_ok=True)
        with ExitStack() as stack:
            try:
                guard = stack.enter_context(_FileLock(self.lock_path, timeout=3))
            except (OSError, RuntimeError) as exc:
                raise HostRuleStateUnavailable() from exc
            state = self.read()
            if expected_revision != state["revision"]:
                raise RevisionConflict(expected_revision, state["revision"])
            if state["revision"]:
                _replace(self.path, _encode(state))
            if rule is None:
                state["rules"].pop(release_id, None)
            else:
                previous = state["rules"].get(release_id)
                if previous is not None:
                    def pairs(entries):
                        return ((entry["connection_id"], entry["model"]) for entry in entries)

                    bindings = list(rule.get("bindings", []))
                    current_pairs = set(pairs(rule["targets"] + bindings))
                    previous_pairs = dict.fromkeys(pairs(previous["targets"] + previous.get("bindings", [])))
                    bindings.extend({"connection_id": connection, "model": model}
                                    for connection, model in previous_pairs if (connection, model) not in current_pairs)
                    if bindings:
                        rule = {**rule, "bindings": bindings}
                state["rules"][release_id] = rule
            _validate_releases(state["rules"])
            state["revision"] += 1
            data = _encode(state)
            if len(data) > 2_097_152:
                raise ValueError("Model host rule store is full")
            if state["revision"] == 1:
                guard._fh.write(b"1")
                guard._fh.flush()
                os.fsync(guard._fh.fileno())
            marker = _encode({"revision": state["revision"], "sha256": hashlib.sha256(data).hexdigest()})
            _replace(self.last_good_path, data)
            _replace(self.revision_path, marker)
            with suppress(OSError):
                _replace(self.path, data)
            return self.read()

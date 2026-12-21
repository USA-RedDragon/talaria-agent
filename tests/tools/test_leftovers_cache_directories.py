import json
import os
import subprocess

import pytest

from tools import created_paths as cp

from tests.tools.test_created_paths_trace import Agent, _probe, _traced, bash, home


def _record_trace(home, command, paths):
    cp.record_command(Agent(), command, _traced(*[{"path": str(path)} for path in paths]), _probe(home, command))


@pytest.mark.parametrize("inline", [None, 'GOCACHE="$HOME/spare/gocache"', "GOCACHE=~/spare/gocache"])
def test_custom_gocache_is_not_recorded(home, monkeypatch, inline):
    cache = home / "spare/gocache"
    command = f"{inline} go test ./..." if inline else "go test ./..."
    if not inline:
        monkeypatch.setenv("GOCACHE", str(cache))
    neighbor = home / "spare/gocache-notes/output"
    _record_trace(home, command, [cache / "ab/entry", neighbor])
    assert set(cp.own_paths(Agent())) == {str(neighbor)}


def test_default_golangci_lint_cache_is_not_recorded(home):
    _record_trace(home, "golangci-lint run", [home / ".cache/golangci-lint/a/b"])
    assert cp.own_paths(Agent()) == {}


@pytest.mark.parametrize("action", ["keep", "hand_over"])
def test_directory_decides_100_tracked_descendants(home, action):
    agent = Agent()
    folder = home / "Projects/repo"
    paths = [str(folder / f"nested/{i}") for i in range(100)]
    cp.record(agent, [{"path": path} for path in paths], "terminal")
    result = json.loads(cp.leftovers_tool(action, [str(folder)], "requested work product", agent=agent))
    assert result == {"ok": True, "decided": paths, "unknown": []}
    assert cp.pending(agent) == []
    assert all(bool(e["decision"].get("handed_over")) == (action == "hand_over") for e in cp.load("chat-1")["entries"])


def test_directory_delete_preserves_untracked_files(home, monkeypatch):
    agent = Agent()
    monkeypatch.setattr(cp, "agent_run", lambda agent: bash(home))
    folder = home / "Projects/repo"
    own, untracked = folder / "ours", folder / "theirs"
    own.write_text("generated")
    untracked.write_text("user data")
    cp.record(agent, [{"path": str(own)}], "terminal")
    result = json.loads(cp.leftovers_tool("delete", [str(folder)], agent=agent))
    assert result["deleted"] == [str(own)]
    assert not result["unknown"] and str(folder) in result["refused"]
    assert not own.exists() and untracked.read_text() == "user data"


def test_existing_cache_entries_disappear_from_pending(home, monkeypatch):
    agent = Agent()
    monkeypatch.setattr(cp, "agent_run", lambda agent: bash(home))
    monkeypatch.setenv("GOCACHE", str(home / "spare/gocache"))
    default = home / ".cache/golangci-lint/ab/blob"
    custom = home / "spare/gocache/ab/blob"
    normal = home / "Projects/repo/output"
    for path in (default, custom, normal):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("contents")
    cp.remember_home("chat-1", str(home))
    cp.record(agent, [{"path": str(path), "uid": 1000} for path in (default, custom, normal)], "terminal", "make", source="trace")
    assert [row["path"] for row in cp.pending(agent)] == [str(normal)]
    assert default.is_file() and custom.is_file()


@pytest.mark.parametrize("variable,value,suffix", [
    ("GOMODCACHE", "modules", "cache/download"),
    ("GOPATH", "build-go", "pkg/mod/cache"),
    ("GOLANGCI_LINT_CACHE", "lint-results", "ab/blob"),
    ("npm_config_cache", "node-cache", "_cacache/content-v2"),
    ("CARGO_HOME", "cargo", "registry/src"),
    ("CARGO_HOME", "cargo", "git/db"),
    ("RUSTUP_HOME", "rust", "toolchains/stable"),
    ("PIP_CACHE_DIR", "python-cache", "wheels/blob"),
    ("UV_CACHE_DIR", "uv-cache", "wheels/blob"),
    ("XDG_CACHE_HOME", "local-cache", "golangci-lint/ab/blob"),
    ("ZIG_GLOBAL_CACHE_DIR", "zig-cache", "blob"),
    ("CCACHE_DIR", "ccache-cache", "blob"),
    ("GRADLE_USER_HOME", "gradle-data", "caches/jars"),
    ("npm_config_store_dir", "node-store", "v10/blob"),
    ("XDG_DATA_HOME", "local-data", "pnpm/store/v10/blob"),
])
def test_trace_uses_backend_cache_locations(home, monkeypatch, variable, value, suffix):
    root = home / value
    monkeypatch.setenv(variable, str(root))
    build = root / suffix
    normal = home / "Projects/repo/artifact"
    _record_trace(home, "make", [build, normal])
    assert set(cp.own_paths(Agent())) == {str(normal)}


@pytest.mark.parametrize("marker,contents", [
    ("CACHEDIR.TAG", "Signature: 8a477f597d28d172789f06886806bc55\n# Cached stuff.\n"),
    ("README", "This directory holds cached build artifacts from the Go build system.\n"),
    ("README", "This directory holds cached build artifacts from golangci-lint.\n"),
])
def test_trace_and_pending_skip_marked_caches(home, marker, contents):
    agent = Agent()
    cached = home / "spare/cache"
    nested = cached / "d/entry"
    nested.parent.mkdir(parents=True)
    nested.write_text("cache data")
    (cached / marker).write_text(contents)
    cp.record(agent, [{"path": str(nested), "uid": 1000}], "terminal", "make", source="trace")
    assert cp.pending(agent, run=bash(home)) == []
    cp.record_command(agent, "make", _traced({"path": str(cached), "dir": True}), _probe(home, "make"))
    assert cp.own_paths(agent) == {} and nested.is_file()


def test_directory_delete_removes_an_empty_remainder(home, monkeypatch):
    agent = Agent()
    monkeypatch.setattr(cp, "agent_run", lambda agent: bash(home))
    folder = home / "Projects/repo"
    own = folder / "ours"
    own.write_text("generated")
    cp.record(agent, [{"path": str(own)}], "terminal")
    result = cp.delete(agent, [str(folder), str(own)])
    assert result["ok"] and result["deleted"] == [str(own), str(folder)]
    assert not folder.exists()


def test_directory_delete_does_not_follow_a_replaced_directory(home, monkeypatch):
    agent = Agent()
    monkeypatch.setattr(cp, "agent_run", lambda agent: bash(home))
    folder = home / "Projects/repo"
    child = folder / "shared/ours"
    outside = home / "other"
    outside.mkdir()
    (outside / "ours").write_text("not ours")
    (folder / "shared").symlink_to(outside, target_is_directory=True)
    safe = folder / "safe"
    safe.write_text("generated")
    cp.record(agent, [{"path": str(child)}, {"path": str(safe)}], "terminal")
    result = cp.delete(agent, [str(folder)])
    assert result["deleted"] == [str(safe)] and str(child) in result["refused"]
    assert (outside / "ours").read_text() == "not ours"


def test_directory_actions_do_not_reach_siblings(home, monkeypatch):
    child, sibling = Agent(subagent_id="sa-child"), Agent(subagent_id="sa-sibling")
    monkeypatch.setattr(cp, "agent_run", lambda agent: bash(home))
    folder = home / "Projects/repo"
    own, theirs = folder / "ours", folder / "sibling"
    own.write_text("generated")
    theirs.write_text("sibling's result")
    cp.record(child, [{"path": str(own)}], "terminal")
    cp.record(sibling, [{"path": str(theirs)}], "terminal")
    assert cp.decide(child, [str(folder)], "keep", "work product")["decided"] == [str(own)]
    out = cp.delete(child, [str(folder)])
    assert out["deleted"] == [str(own)] and str(theirs) not in json.dumps(out)
    assert theirs.is_file()


def test_trace_follows_a_symlinked_cache_root(home, monkeypatch):
    cache = home / "spare/gocache"
    cache.mkdir(parents=True)
    alias = home / "cache alias"
    alias.symlink_to(cache, target_is_directory=True)
    monkeypatch.setenv("GOCACHE", str(alias))
    neighbor = home / "spare/gocache-notes/output"
    _record_trace(home, "go test ./...", [cache / "ab/blob", neighbor])
    assert set(cp.own_paths(Agent())) == {str(neighbor)}


def test_directory_delete_of_a_tracked_parent_never_recurses(home, monkeypatch):
    agent = Agent()
    monkeypatch.setattr(cp, "agent_run", lambda agent: bash(home))
    folder = home / "Projects/repo"
    own, unknown = folder / "own", folder / "unknown"
    own.touch()
    unknown.touch()
    cp.record(agent, [{"path": str(folder), "dir": True}], "terminal")
    data = cp.load("chat-1")
    data["entries"].append({"path": str(own), "source": "trace", "by": "chat-1", "uid": 1000})
    cp._save("chat-1", data)
    result = cp.delete(agent, [str(folder)])
    assert result["deleted"] == [str(own)] and str(folder) in result["refused"]
    assert unknown.is_file()


def test_directory_delete_does_not_recurse_after_tracked_children_disappear(home, monkeypatch):
    agent = Agent()
    monkeypatch.setattr(cp, "agent_run", lambda agent: bash(home))
    folder = home / "Projects/repo"
    unknown = folder / "unknown"
    unknown.touch()
    cp.record(agent, [{"path": str(folder), "dir": True}], "terminal")
    data = cp.load("chat-1")
    data["entries"].append({"path": str(folder / "gone"), "source": "trace", "by": "chat-1", "uid": 1000})
    cp._save("chat-1", data)
    result = cp.delete(agent, [str(folder)])
    assert not result["deleted"] and str(folder) in result["refused"]
    assert unknown.is_file()


def test_backend_resolved_pnpm_store_includes_its_versionless_root(home):
    store = home / "spare/pnpm"
    normal = home / "spare/pnpm-notes/output"

    def run(script):
        if "go env GOCACHE" in script:
            return 0, f"CACHE\tHOME\t{home}\nCACHE\tpnpm_store\t{store}/v10\n"
        return bash(home)(script)

    probe = cp.CommandProbe("pnpm install", str(home), run, None)
    cp.record_command(Agent(), "pnpm install", _traced({"path": str(store), "dir": True}, {"path": str(normal)}), probe)
    assert cp.own_paths(Agent()) == {str(normal): False}


def test_trace_cache_environment_is_the_backend_not_the_gateway(home, monkeypatch):
    backend = home / "backend-cache"
    gateway = home / "gateway-cache"
    monkeypatch.setenv("GOCACHE", str(gateway))

    def run(script):
        result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False,
                                env={**os.environ, "HOME": str(home), "GOCACHE": str(backend)})
        return result.returncode, result.stdout

    probe = cp.CommandProbe("go test ./...", str(home), run, None)
    cp.record_command(Agent(), "go test ./...", _traced({"path": str(backend / "ab/blob")},
                                                       {"path": str(gateway / "ab/blob")}), probe)
    assert cp.own_paths(Agent()) == {str(gateway / "ab/blob"): False}


def test_bulk_delete_preserves_paths_claimed_by_another_chat(home, monkeypatch):
    first, second = Agent(), Agent(session_id="second")
    second._approval_review_root_session = second._inherited_conversation_id = "second"
    monkeypatch.setattr(cp, "agent_run", lambda agent: bash(home))
    folder = home / "Projects/repo"
    shared, local = folder / "shared", folder / "ours"
    shared.touch()
    local.touch()
    cp.record(first, [{"path": str(shared)}, {"path": str(local)}], "terminal")
    cp.record(second, [{"path": str(shared)}], "terminal")
    result = cp.delete(first, [str(folder)])
    assert result["deleted"] == [str(local)] and set(result["refused"]) == {str(folder), str(shared)}
    assert shared.is_file() and "second" not in json.dumps(result)

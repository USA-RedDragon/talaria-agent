import json
from types import SimpleNamespace

import pytest

from tools import created_paths as cp
from tools.created_paths import cache_paths


@pytest.fixture
def lane(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(cp, "_running_subagents", set)
    chat = "chat-edits"
    tree = {f"sa-{i}": chat for i in range(2000)}
    tree.update({"mine": chat, "below": "mine"})
    rows = [{"path": f"/home/u/{by}", "by": by, "size": 1, "source": "file_tool"} for by in tree]
    path = cp._file(chat)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"tree": tree, "log": "edits", "entries": rows, "home": "/home/u"}))
    agent = SimpleNamespace(session_id=chat, _subagent_id="mine", _delegate_goal="mine")
    cp.record(agent, [{"path": "/home/u/dir", "dir": True}], "write_file")
    yield agent
    cp._LOADED.pop(chat, None)
    cp._FOREIGN.pop(cp.store_dir(), None)


def _visits(monkeypatch):
    seen = {}

    def count(module, name):
        original = getattr(module, name)

        def counted(*args, **kwargs):
            seen[name] = seen.get(name, 0) + 1
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, counted)

    for attr in ("exists", "path_of"):
        count(cp.cold, attr)
    for attr in ("lineage", "_may_ask"):
        count(cp, attr)
    return seen


def test_edit_does_not_revisit_siblings_in_settlement_or_gate(lane, monkeypatch):
    chat = lane.session_id
    before = cp._ledger(chat)
    old = list(before.live_lane("mine"))
    assert len(old) == 3
    assert cp.pending(lane, probe=False)
    seen = _visits(monkeypatch)
    cp.record(lane, [{"path": "/home/u/dir/item"}], "write_file")
    ledger = cp._ledger(chat)
    assert cp._settle_candidates(ledger, "mine") == ("/home/u/mine", "/home/u/below", "/home/u/dir", "/home/u/dir/item")
    assert [r["path"] for r in cp.pending(lane, probe=False)] == ["/home/u/mine", "/home/u/dir"]
    assert [r["path"] for r in ledger.live_lane("mine", top=True)] == [r["path"] for r in old]
    assert sum(seen.values()) < 100, seen
    assert list(before.live_lane("mine")) == old


def test_foreign_check_after_edits_visits_only_changed_roots(lane, monkeypatch):
    watch = {"/home/u/dir", "/home/u/new", "/home/u/sa-55"}
    assert cp._other_chat_paths("observer", watch) == watch - {"/home/u/new"}
    seen = _visits(monkeypatch)
    scan = cp._all_entries

    def counted(data):
        for row in scan(data):
            seen["all_entries"] = seen.get("all_entries", 0) + 1
            yield row

    monkeypatch.setattr(cp, "_all_entries", counted)
    cp.record(lane, [{"path": "/home/u/new/file"}], "write_file")
    cp.user_mark(lane.session_id, ["/home/u/dir"], deleted=True)
    assert cp._other_chat_paths("observer", watch) == watch - {"/home/u/dir"}
    assert not cp._other_chat_paths(lane.session_id, watch)
    assert sum(seen.values()) < 100, seen


def test_bulk_delete_does_not_index_own_history_but_next_chat_checks_it(lane, monkeypatch):
    home = "/home/u"
    root = f"{home}/dir"
    cp.record(lane, [{"path": root + "/file"}], "write_file")
    monkeypatch.setattr(cp, "agent_run", lambda agent: lambda script: (0, home))
    monkeypatch.setattr(cp, "stat_paths", lambda run, paths: dict.fromkeys(paths))
    monkeypatch.setattr(cp, "_bulk_unlink", lambda run, items: {p for p, _ in items})
    monkeypatch.setattr(cp, "_owned_roots", lambda *args: {})
    parents = []
    count = cp._Foreign._count_parents

    def counted(self, chat, path, step):
        parents.append(chat)
        return count(self, chat, path, step)

    monkeypatch.setattr(cp._Foreign, "_count_parents", counted)
    result = cp.delete(lane, [root, home + "/missing"])
    assert result["deleted"] == [root + "/file", root]
    assert result["refused"] == {home + "/missing": cp.NOT_PROVEN}
    assert not parents, len(parents)
    held = home + "/sa-123"
    assert cp._other_chat_paths("observer", {root, held}) == {held}
    cp.user_mark(lane.session_id, [held], deleted=True)
    assert not cp._other_chat_paths("observer", {held})


def test_recorded_plans_survive_global_cache_eviction_and_resolve_current_home(lane, monkeypatch):
    calls = []
    split = cache_paths.split_words
    monkeypatch.setattr(cache_paths, "split_words", lambda command: calls.append(command) or split(command))
    monkeypatch.setattr(cp, "discover_caches", lambda *args, **kwargs: set())
    monkeypatch.setattr(cp, "_RETIRE_MEMO", {})
    monkeypatch.setattr(cp, "_KNOWN_CACHE_ROOTS", {})
    commands = ["cd ~/src && export GO'CA'CHE=$HOME/build-cache; make all & wait",
                r"env UV_CAC\HE_DIR=~/artifacts uv run task & wait"]
    plain = "cd ~/src && MODE=release make all --target=report & wait"
    cache_paths._command_plan.cache_clear()
    for i, command in enumerate([*commands, plain]):
        root = ("build-cache", "artifacts", "output")[i]
        cp.record(lane, [{"path": f"/new/{root}/file"}], "terminal", command=command, source="trace")
    assert calls == commands
    for home in ("/home/u", "/new"):
        cp._command_roots.cache_clear()
        cache_paths._command_plan.cache_clear()
        monkeypatch.setattr(cp, "backend_cache_env", lambda run: {"HOME": home})
        cp.pending(lane, probe=False)
        data = cp._retire_caches(lane, cp._snapshot(lane.session_id), run=lambda script: (0, ""))
        assert [row["path"] for row in data["entries"] if row["path"].startswith("/new/")] == (
            ["/new/build-cache/file", "/new/artifacts/file", "/new/output/file"] if home == "/home/u"
            else ["/new/output/file"])
        assert calls == commands

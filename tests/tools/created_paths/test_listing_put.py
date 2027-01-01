import json
from types import SimpleNamespace

import pytest

import tools.created_paths as cp


def encoded(listing):
    return json.dumps(listing, default=dict)


@pytest.mark.parametrize("count", [32, 4096])
def test_one_put_updates_only_changed_listing_rows(tmp_path, monkeypatch, count):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(cp, "_JOURNAL_MIN_BYTES", 1 << 30)
    owner = SimpleNamespace(session_id="chat")
    cp.record(owner, [{"path": f"/work/{i}", "dir": True} for i in range(count)], "write_file")
    cp.record(owner, [{"path": f"/work/{i}/leaf"} for i in range(count)], "write_file")
    original = cp.load_listing("chat")
    assert len(original["entries"]) == count
    old = encoded(original)
    rebuilt = []
    freeze = cp._freeze

    def counted(value):
        if isinstance(value, dict) and "path" in value:
            rebuilt.append(value["path"])
        return freeze(value)

    def unexpected_build(*args):
        pytest.fail("rebuilt coverage for a single put")

    with monkeypatch.context() as checked:
        checked.setattr(cp, "_freeze", counted)
        checked.setattr(cp._Coverage, "build", unexpected_build)
        cp.record(owner, [{"path": "/work/new", "size": 12}], "write_file")
        revised = cp.load_listing("chat")
    assert len(rebuilt) == 1
    assert revised["entries"][-1]["size"] == 12
    assert revised["entries"][0] is original["entries"][0]
    assert encoded(original) == old
    cp._LOADED.pop("chat")
    assert encoded(cp.load_listing("chat")) == encoded(revised)


def test_replay_listing_across_covered_put_drop_and_revive(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    owner = SimpleNamespace(session_id="chat")
    child = SimpleNamespace(session_id="chat", _subagent_id="other", _inherited_conversation_id="chat")
    cp.record(owner, [{"path": "/work/a", "dir": True}, {"path": "/work/b"}], "write_file")
    cp.record(child, [{"path": "/work/a/hidden", "size": 4}], "write_file")
    initial = cp.load_listing("chat")
    assert len(initial["entries"]) == 2
    prior = cp._LOADED.pop("chat")
    cp.record(owner, [{"path": "/work/a/covered", "size": 42}], "write_file")
    assert cp.load_listing("chat")["entries"][0]["size"] == 42
    with cp._editing("chat") as edit:
        row = edit.data["entries"][0]
        edit.drops.add((row["path"], row["time"]))
    revealed = cp.load_listing("chat")
    assert {row["path"] for row in revealed["entries"]} == {"/work/a/covered", "/work/b", "/work/a/hidden"}
    cp.record(owner, [{"path": "/work/a", "dir": True, "size": 51}], "write_file")
    expected = encoded(cp.load_listing("chat"))
    cp._LOADED["chat"] = prior
    replay = cp.load_listing("chat")
    assert replay["entries"][0] is initial["entries"][1]
    assert replay["entries"][1]["size"] == 51
    assert initial["entries"][0]["size"] == 0
    assert encoded(replay) == expected
    cp._LOADED.pop("chat")
    assert encoded(cp.load_listing("chat")) == expected

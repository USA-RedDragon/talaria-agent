"""A chat tree that grows large, or a drive it writes to that runs low, tells the agent so (tools/disk_footprint.py):
one harness note per crossing, in subagents too, and the parent hears of a subagent's crossing."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import created_paths as cp
from tools import disk_footprint as df

GB = 1024 ** 3


def Agent(chat, subagent_id=None, parent=None):
    return SimpleNamespace(
        session_id="S-" + chat, _inherited_conversation_id=chat, _subagent_id=subagent_id,
        _parent_subagent_id=parent, _current_task_id="t-" + (subagent_id or chat), _delegate_goal="")


def bash(home: Path, calls=None):
    def run(script: str):
        if calls is not None:
            calls.append(script)
        p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False,
                           env={**os.environ, "HOME": str(home)})
        return p.returncode, p.stdout
    return run


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setattr(cp, "_running_subagents", set)
    df.reset()
    h = tmp_path / "home"
    h.mkdir()
    return h


def settings(monkeypatch, **kw):
    base = dict(enabled=True, step_bytes=20000, min_free_pct=0.0, min_free_bytes=0, cache_s=0.0)
    base.update(kw)
    monkeypatch.setattr(df, "settings", lambda: df.Settings(**base))


def test_rollup_matches_pairwise_coverage():
    paths = ['/a', '/a/b', '/ab', '/a/', '/b/', '/b//c', '/b', '/c', '/c', 'rel/parent', 'rel/parent/f']
    entries = [{'path': path} for path in paths] + [{'path': '/', 'exists': False}]
    data = {'entries': entries}
    expected = [e for e in entries if e.get('exists', True) and not cp._covered(e, data)]
    assert cp.uncovered_entries(entries) == expected


def test_step_notes_skip_covered_delete_provenance(home, monkeypatch):
    settings(monkeypatch, step_bytes=1)
    agent = Agent('root', 'child')
    cp.record(agent, [{'path': str(home), 'dir': True, 'size': 100},
                      {'path': str(home / 'file'), 'size': 30}], 'write_file')
    assert cp.load('root')['entries'][0]['covered']
    copies = []
    original = cp.load
    monkeypatch.setattr(cp, 'load', lambda key: copies.append(1) or original(key))
    assert '100 B' in df.step_note(agent, kick=False)
    assert df.step_note(agent, kick=False) is None
    assert not copies


def test_many_siblings_take_one_path_walk_per_entry(home, monkeypatch):
    settings(monkeypatch, step_bytes=1)
    entries = [{'by': f'child-{i}', 'path': f'/work/{i}', 'size': 1} for i in range(100)]
    data = {'chat': 'root', 'tree': {e['by']: 'root' for e in entries}, 'entries': entries}
    monkeypatch.setattr(cp, '_snapshot', lambda _: data)
    calls = 0
    orig = cp.lineage
    def count(data, by):
        nonlocal calls
        calls += 1
        return orig(data, by)
    monkeypatch.setattr(cp, 'lineage', count)
    note = df.step_note(Agent('root'), kick=False)
    assert note and 'child-0' in note
    assert calls <= 2 * len(entries)


def make(home: Path, name: str, size: int) -> Path:
    p = home / name
    p.mkdir(parents=True, exist_ok=True)
    (p / "blob").write_bytes(b"x" * size)
    return p


def note(agent, home, now=1000.0):
    df.refresh(agent, bash(home), now=now)
    return df.step_note(agent, now=now, kick=False)


def test_small_tree_gives_no_note(home, monkeypatch):
    settings(monkeypatch)
    a = Agent("c1")
    cp.record(a, [{"path": str(make(home, "small", 10)), "dir": True, "size": 10}], "terminal")
    assert note(a, home) is None


def test_crossing_the_threshold_gives_one_note_with_the_total(home, monkeypatch):
    settings(monkeypatch)
    a = Agent("c1")
    big = make(home, "big", 30000)
    cp.record(a, [{"path": str(big), "dir": True, "size": 30000}], "terminal")
    text = note(a, home)
    assert text and "Your files now total" in text and "leftovers" in text
    assert note(a, home, now=2000.0) is None  # once per crossing


def test_next_step_of_growth_warns_again(home, monkeypatch):
    settings(monkeypatch, step_bytes=20000)
    a = Agent("c1")
    p = make(home, "grow", 25000)
    cp.record(a, [{"path": str(p), "dir": True, "size": 25000}], "terminal")
    assert note(a, home)
    assert note(a, home, now=2000.0) is None
    (p / "more").write_bytes(b"x" * 40000)
    assert note(a, home, now=3000.0)


def test_low_free_space_warns_once_and_rearms_after_recovery(home, monkeypatch):
    a = Agent("c1")
    cp.record(a, [{"path": str(make(home, "d", 10)), "dir": True, "size": 10}], "terminal")
    settings(monkeypatch, step_bytes=10 ** 15, min_free_bytes=10 ** 18)
    first = note(a, home)
    assert first and "free" in first
    assert note(a, home, now=2000.0) is None
    settings(monkeypatch, step_bytes=10 ** 15, min_free_bytes=0)
    assert note(a, home, now=3000.0) is None
    settings(monkeypatch, step_bytes=10 ** 15, min_free_bytes=10 ** 18)
    assert note(a, home, now=4000.0)


def test_largest_regenerable_folders_are_named(home, monkeypatch):
    settings(monkeypatch)
    a = Agent("c1")
    root = home / "relift"
    for lane in ("a", "b"):
        t = root / "lanes" / lane / "target"
        t.mkdir(parents=True)
        (t / "o").write_bytes(b"x" * 20000)
    cp.record(a, [{"path": str(root), "dir": True, "size": 40000}], "terminal")
    text = note(a, home)
    assert text and "target" in text and "relift" in text


def test_the_subagent_is_warned_and_so_is_its_parent(home, monkeypatch):
    settings(monkeypatch)
    parent, child = Agent("c1"), Agent("c1", "sa-1", parent=None)
    cp.record(child, [{"path": str(make(home, "kid", 30000)), "dir": True, "size": 30000}], "terminal")
    assert "Your files now total" in note(child, home)
    pnote = note(parent, home)
    assert pnote and "sa-1" in pnote
    assert note(parent, home, now=2000.0) is None


def test_sizes_are_cached_between_steps(home, monkeypatch):
    settings(monkeypatch, cache_s=600.0)
    a = Agent("c1")
    cp.record(a, [{"path": str(make(home, "d", 10)), "dir": True, "size": 10}], "terminal")
    calls: list = []
    df.refresh(a, bash(home, calls), now=1000.0)
    n = len(calls)
    assert n > 0
    assert df.stale(a, now=1100.0) is False
    assert df.stale(a, now=1700.0) is True


def test_disabled_setting_gives_nothing(home, monkeypatch):
    settings(monkeypatch, enabled=False)
    a = Agent("c1")
    cp.record(a, [{"path": str(make(home, "big", 30000)), "dir": True, "size": 30000}], "terminal")
    assert note(a, home) is None


def test_the_note_row_is_marked_as_a_harness_note(home, monkeypatch):
    settings(monkeypatch)
    a = Agent("c1")
    cp.record(a, [{"path": str(make(home, "big", 30000)), "dir": True, "size": 30000}], "terminal")
    df.refresh(a, bash(home), now=1000.0)
    messages: list = [{"role": "user", "content": "hi"}]
    assert df.inject(a, messages, now=1000.0, kick=False) is True
    row = messages[-1]
    assert row["role"] == "user"
    assert row["display_metadata"]["authorship"]["by"] == "hermes"
    assert df.inject(a, messages, now=1001.0, kick=False) is False


def test_defaults_are_50gb_steps_and_15_percent_or_50gb_free():
    s = df.Settings.defaults()
    assert s.step_bytes == 50 * GB and s.min_free_bytes == 50 * GB and s.min_free_pct == 15.0 and s.enabled


def test_config_defaults_carry_the_keys():
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    lo = DEFAULT_CONFIG["leftovers"]
    assert lo["footprint_warn_gb"] == 50 and lo["footprint_min_free_pct"] == 15
    assert lo["footprint_min_free_gb"] == 50 and lo["footprint_enabled"] is True


def test_a_chat_with_no_recorded_paths_never_touches_the_backend(home, monkeypatch):
    settings(monkeypatch)
    touched = []
    monkeypatch.setattr(cp, "agent_run", lambda _a: touched.append(1))
    assert df.step_note(Agent("empty")) is None
    assert touched == []

def test_unchanged_warnings_skip_json_encoding_and_observe_rearm(home, monkeypatch):
    import json

    settings(monkeypatch, step_bytes=10)
    parent = Agent("root")
    child = Agent("root", "child")
    cp.record(child, [{"path": str(home / "file"), "size": 15}], "write_file")
    assert "Subagent child" in df.step_note(parent, kick=False)
    writes = []

    def dumps(*args, **kwargs):
        writes.append(1)
        return json.dumps(*args, **kwargs)

    monkeypatch.setattr(df, "json", SimpleNamespace(loads=json.loads, dumps=dumps))
    assert df.step_note(parent, kick=False) is None
    assert not writes
    state = df._state_file("root")
    state.write_text(json.dumps({"warned": {"self:root": 1, "child:child": 0}}), encoding="utf-8")
    note = df.step_note(parent, kick=False)
    assert "Subagent child" in note and "Your files" not in note
    assert len(writes) == 1
    assert json.loads(state.read_text(encoding="utf-8"))["warned"]["child:child"] == 1


def test_steps_read_first_mount_sample_per_lane_without_rescanning_paths(home, monkeypatch):
    settings(monkeypatch, min_free_bytes=10)
    parent = Agent("root")
    child = Agent("root", "child")
    paths = [str(home / str(i)) for i in range(3)]
    cp.record(parent, [{"path": paths[0]}], "write_file")
    cp.record(child, [{"path": p} for p in paths[1:]], "write_file")
    reads = []

    class Samples(dict):
        def get(self, path, default=None):
            reads.append(path)
            return super().get(path, default)

    samples = Samples(zip(paths, [("/a", 20, 100), ("/a", 2, 100), ("/b", 3, 100)]))
    df._CACHE["root"] = {"sizes": {}, "gone": set(), "fs": samples}
    note = df.step_note(parent, kick=False)
    assert "/b has 3 B" in note and "/a" not in note
    reads.clear()
    note = df.step_note(child, kick=False)
    assert note.index("/a has 2 B") < note.index("/b has 3 B")
    assert df.step_note(parent, kick=False) is None
    assert not reads
    df._CACHE["root"] = {**df._CACHE["root"], "fs": {paths[0]: ("/a", 1, 100)}}
    assert "/a has 1 B" in df.step_note(parent, kick=False)


def test_quiet_lane_reuses_warning_decode_and_tree_but_observes_external_edits(home, monkeypatch):
    import json

    settings(monkeypatch, step_bytes=10)
    child = Agent("root", "child")
    visits = []

    class Tree(dict):
        def __iter__(self):
            visits.append("tree")
            return super().__iter__()

    data = {"chat": "root", "tree": Tree(child="root"),
            "entries": [{"by": "child", "path": "/work/file", "size": 15}]}
    monkeypatch.setattr(cp, "_snapshot", lambda key: data)

    def loads(raw):
        visits.append("decode")
        return json.loads(raw)

    monkeypatch.setattr(df, "json", SimpleNamespace(loads=loads, dumps=json.dumps))
    assert "Your files" in df.step_note(child, kick=False)
    assert df.step_note(child, kick=False) is None
    visits.clear()
    assert df.step_note(child, kick=False) is None
    assert not visits
    state = df._state_file("root")
    original = state.read_bytes()
    stamp = state.stat().st_mtime_ns
    changed = original.replace(b'"self:child": 1', b'"self:child": 0')
    assert changed != original
    state.write_bytes(changed)
    os.utime(state, ns=(stamp, stamp))
    monkeypatch.setattr(df, "_save_state", lambda *args: None)
    for _ in range(2):
        assert "Your files" in df.step_note(child, kick=False)
    assert visits == ["decode"]

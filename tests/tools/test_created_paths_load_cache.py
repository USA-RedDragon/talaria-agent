import json

import tools.created_paths as cp


def _record(home, n):
    entries = [{"path": f"{home}/lane-{i}", "dir": True, "exists": True, "exact": True, "size": i, "by": "chat",
                "source": "trace", "uid": 1000, "time": i} for i in range(n)]
    return {"chat": "chat", "entries": entries, "tree": {}, "names": {}, "home": str(home)}


def _write(key, data):
    path = cp._file(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_progress_counts_reuse_top_level_times_without_thawing_history(monkeypatch, tmp_path):
    from types import SimpleNamespace

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(cp.cold, "MIN_ROWS", 1)
    data = _record(tmp_path, 8)
    for row, value in zip(data["entries"], (7, 2, None, 7, "4.5", "NaN", 0, 8)):
        row.update(time=value, exists=False)
    root, child = data["entries"][-2:]
    root["exists"] = child["exists"] = True
    child["path"] = root["path"] + "/child"
    data["log"] = "progress"
    _write("chat", data)
    ledger = cp._ledger("chat")
    assert len(ledger.data["entries"]) == 7
    with monkeypatch.context() as checked:
        original = cp.cold.read

        def no_thaw(raw):
            assert not isinstance(raw, tuple)
            return original(raw)

        checked.setattr(cp.cold, "read", no_thaw)
        assert cp.count_since("chat", 7) == 2

        def no_rescan(rows):
            raise AssertionError("rescanned")

        checked.setattr(cp.cold, "stored", no_rescan)
        assert cp.count_since("chat", 4.5) == 3
        assert cp.count_since("chat", 0) == 6
        assert cp.count_since("chat", float("nan")) == 0
    assert cp.record(SimpleNamespace(session_id="chat"), [{"path": f"{tmp_path}/new"}], "write_file")
    assert cp.count_since("chat", 7) == 3
    _write("chat", _record(tmp_path, 3))
    assert cp.count_since("chat", 7) == 0


def test_large_snapshot_shares_repeated_metadata_but_loads_are_independent(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    data = _record(tmp_path, 2000)
    for row in data["entries"]:
        row.update(command="cmd" * 90, decision={"action": "keep", "reason": "item" * 65, "time": 1.0})
    for row, value in zip(data["entries"], (True, 1, 0.0, -0.0, [1], {"nested": []})):
        row["decision"]["time"] = value
    _write("chat", data)
    snapshot = cp._snapshot("chat")["entries"]
    assert len({id(row["command"]) for row in snapshot}) == 1
    assert len({id(row["decision"]) for row in snapshot}) == 7
    loaded = cp.load("chat")
    assert json.dumps(loaded) == json.dumps(data)
    loaded["entries"][-1]["decision"]["reason"] = "private"
    assert loaded["entries"][-2]["decision"] == data["entries"][-2]["decision"]
    assert cp.load("chat") == data


def test_large_cold_rows_do_not_stay_as_dicts_in_the_index(monkeypatch, tmp_path):
    import gc
    from types import SimpleNamespace

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(cp.cold, "MIN_ROWS", 1)
    data = _record(tmp_path, 600)
    data["log"] = "abc"
    root = data["entries"][0]
    for i, row in enumerate(data["entries"][1:]):
        row["decision"] = {"reason": "work product"}
        if i % 2:
            row["path"] = f'{root["path"]}/child-{i}'
        else:
            row["exists"] = False
    root["decision"] = {"reason": "work product"}
    _write("chat", data)
    agent = SimpleNamespace(session_id="chat")
    expected = cp._compact_entries(data["entries"], {})
    assert cp.load("chat")["entries"] == expected
    assert cp._snapshot("chat")["entries"] == expected
    cp.record(agent, [{"path": f"{tmp_path}/other"}], "write_file")
    ledger = cp._ledger("chat")
    assert ledger.ix is not None
    with monkeypatch.context() as checked:
        original = cp.cold.read

        def no_cold_reads(raw):
            assert not isinstance(raw, tuple)
            return original(raw)

        checked.setattr(cp.cold, "read", no_cold_reads)
        assert ledger.open_by["traces"]
        assert len(cp._lane_traces(ledger, "chat")) == 300
        assert len(cp._settle_candidates(ledger, "chat")) == 301
        assert len(cp.own_paths(agent)) == 601
        assert len(cp.own_traced(agent)) == 300
    todo = [ledger]
    seen = set()
    count = 0
    while todo:
        item = todo.pop()
        if id(item) in seen or isinstance(item, type):
            continue
        seen.add(id(item))
        if isinstance(item, dict) and "path" in item:
            count += 1
        todo.extend(gc.get_referents(item))
    assert count < 10
    cp.compact("chat")
    fresh = cp.load("chat")
    cp._LOADED.clear()
    assert cp.load("chat") == fresh
    assert fresh["entries"][:-1] == expected


def test_command_readers_and_unchanged_home_do_not_clone_the_ledger(monkeypatch, tmp_path):
    from types import SimpleNamespace
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    agent = SimpleNamespace(session_id='chat')
    _write('chat', _record(tmp_path, 5))
    data = cp.load('chat')
    copies = []
    original = cp.load
    monkeypatch.setattr(cp, 'load', lambda key: copies.append(1) or original(key))
    assert cp.device_home(agent) == str(tmp_path)
    cp.remember_home('chat', str(tmp_path))
    assert cp.own_traced(agent) == set(cp.own_paths(agent)) == {e['path'] for e in data['entries']}
    assert not copies
    cp.remember_home('chat', '/home/other')
    assert cp.device_home(agent) == '/home/other'
    assert data['home'] == str(tmp_path)


def test_cold_readers_share_one_parse_without_blocking_another_chat(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    _write('chat', _record(tmp_path, 100))
    _write('other', _record(tmp_path, 1))
    original = cp._load_uncached
    reads = []
    entered, release = threading.Event(), threading.Event()

    def held(key, empty):
        if key == 'chat':
            reads.append(1)
            entered.set()
            assert release.wait(5)
        return original(key, empty)

    monkeypatch.setattr(cp, '_load_uncached', held)
    with ThreadPoolExecutor(19) as pool:
        try:
            jobs = [pool.submit(cp.load, 'chat') for _ in range(18)]
            assert entered.wait(2)
            assert len(pool.submit(cp.load, 'other').result(2)['entries']) == 1
        finally:
            release.set()
        rows = [j.result(2)['entries'] for j in jobs]
    assert len(reads) == 1
    rows[0][0]['size'] = 99
    assert all(len(row) == 100 and row[0]['size'] == 0 for row in rows[1:])


def test_an_unchanged_record_is_parsed_once(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write("chat", _record(tmp_path, 50))
    calls = []
    real = cp._load_uncached
    monkeypatch.setattr(cp, "_load_uncached", lambda *a: calls.append(1) or real(*a))
    first = cp.load("chat")
    second = cp.load("chat")
    assert first == second
    assert len(calls) == 1


def test_a_caller_mutating_its_copy_does_not_change_the_next_load(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write("chat", _record(tmp_path, 5))
    data = cp.load("chat")
    data["entries"].clear()
    assert len(cp.load("chat")["entries"]) == 5


def test_a_trace_batch_compacts_once_and_reloads_with_provenance(monkeypatch, tmp_path):
    from types import SimpleNamespace
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    agent = SimpleNamespace(session_id='chat')
    calls = []
    compact = cp._compact_entries
    monkeypatch.setattr(cp, '_compact_entries', lambda *a: calls.append(1) or compact(*a))
    root = str(tmp_path / 'tree')
    cp.record(agent, [{'path': root, 'dir': True}, {'path': root + '/src/file', 'size': 33}], 'write_file')
    assert len(calls) == 1
    row, = cp.load('chat')['entries']
    assert row['size'] == 33
    assert row['covered'][0]['path'] == root + '/src/file'
    assert row['covered'][0]['by'] == 'chat'


def test_size_refresh_keeps_covered_children_in_place(monkeypatch, tmp_path):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    data = _record(tmp_path, 100)
    root = data['entries'][0]
    for i, child in enumerate(data['entries'][1:]):
        child['path'] = f"{root['path']}/{i}"
    cp._save('chat', data)
    before = cp._ledger('chat').data['entries'][0]
    rebuilt = []
    original = cp._compact_entries

    def counted(rows, *args):
        rebuilt.append(len(rows))
        return original(rows, *args)

    monkeypatch.setattr(cp, '_compact_entries', counted)
    with cp._editing('chat') as edit:
        edit.row(before).update(size=42, checked=99)
    after = cp._ledger('chat').data['entries'][0]
    assert after['size'] == 42
    assert before['size'] == 99
    assert not rebuilt
    assert after['covered'] is before['covered']
    cp._LOADED.pop('chat')
    assert cp.load('chat')['entries'] == [after]
    with cp._editing('chat') as edit:
        edit.row(edit.data['entries'][0])['exists'] = False
    assert len(cp.load_listing('chat')['entries']) == 99


def test_listing_reuses_unchanged_rows_across_journal_edits(monkeypatch, tmp_path):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    data = _record(tmp_path, 4)
    data['entries'][1]['decision'] = {'action': 'keep', 'reason': 'first'}
    cp._save('chat', data)
    initial = cp.load_listing('chat')
    with cp._editing('chat') as edit:
        edit.set['finished'] = ['child']
    assert cp.load_listing('chat') is initial
    with cp._editing('chat') as edit:
        edit.set['names'] = {'child': 'renamed'}
        edit.row(edit.data['entries'][1])['decision']['reason'] = 'second'
        edit.row(edit.data['entries'][0])['exists'] = False
    revised = cp.load_listing('chat')
    assert initial['entries'][1]['decision']['reason'] == 'first'
    assert revised['entries'][0]['decision']['reason'] == 'second'
    assert revised['names'] == {'child': 'renamed'}
    assert revised['entries'][1] is initial['entries'][2]
    cp._LOADED.pop('chat')
    assert revised == cp.load_listing('chat')


def test_listing_size_edits_reuse_visibility_with_hidden_and_gone_rows(monkeypatch, tmp_path):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    data = _record(tmp_path, 15)
    data['entries'][0]['exists'] = False
    data['entries'][2].update(path=f'{tmp_path}/lane-1/hidden', by='other')
    cp._save('chat', data)
    before = cp.load_listing('chat')
    scans = []
    prefixes = cp._Coverage.count_prefixes

    def counted(paths):
        scans.append(len(paths))
        return prefixes(paths)

    cp._uncovered_positions.cache_clear()
    monkeypatch.setattr(cp._Coverage, 'count_prefixes', staticmethod(counted))
    for i in (1, 2, 7):
        with cp._editing('chat') as edit:
            edit.row(edit.data['entries'][i]).update(size=99, checked=100)
    after = cp.load_listing('chat')
    assert after['entries'][0]['size'] == 99
    assert after['entries'][5]['size'] == 99
    assert before['entries'][0]['size'] == 1
    assert not scans
    with cp._editing('chat') as edit:
        edit.row(edit.data['entries'][1])['exists'] = False
    revealed = cp.load_listing('chat')
    assert revealed['entries'][0]['path'].endswith('/hidden')
    assert revealed['entries'][0]['size'] == 99
    cp._LOADED.pop('chat')
    assert cp.load_listing('chat') == revealed


def test_listing_reclassifies_only_changed_prefixes(monkeypatch, tmp_path):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    data = _record(tmp_path, 100)
    data['entries'][1].update(path=f'{tmp_path}/lane-0/hidden', by='other')
    cp._save('chat', data)
    assert len(cp.load_listing('chat')['entries']) == 99
    probes = []
    covered = cp._Coverage.covered

    def counted(path, prefixes):
        probes.append(path)
        return covered(path, prefixes)

    monkeypatch.setattr(cp._Coverage, 'covered', staticmethod(counted))
    with cp._editing('chat') as edit:
        edit.row(edit.data['entries'][0])['exists'] = False
    revised = cp.load_listing('chat')
    assert revised['entries'][0]['path'].endswith('/hidden')
    assert probes == [revised['entries'][0]['path']]


def test_listing_shares_only_immutable_visible_data(monkeypatch, tmp_path):
    import pytest

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    data = _record(tmp_path, 3)
    data["entries"][0]["decision"] = {"action": "keep", "reason": "original"}
    data["entries"][1].update(path=f"{tmp_path}/lane-0/file", decision=data["entries"][0]["decision"])
    data["entries"][2]["exists"] = False
    data["names"]["child"] = "task"
    _write("chat", data)
    assert cp.load("chat")["entries"][0]["covered"]
    listing = cp.load_listing("chat")
    assert cp.load_listing("chat") is listing
    row, = listing["entries"]
    assert "covered" not in row
    with pytest.raises(TypeError):
        row["decision"]["reason"] = "changed"
    with pytest.raises(TypeError):
        row["path"] = "changed"
    with pytest.raises(TypeError):
        listing["names"]["child"] = "changed"
    _write("chat", _record(tmp_path, 6))
    assert len(cp.load_listing("chat")["entries"]) == 6
    assert row["decision"]["reason"] == "original"


def test_mutable_load_copies_nested_json_without_generic_deepcopy(monkeypatch, tmp_path):
    import copy

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    data = _record(tmp_path, 2)
    data["entries"][0]["extra"] = {"rows": [{"value": 1}]}
    data["entries"][1]["path"] = f"{tmp_path}/lane-0/item"
    data["entries"][1]["extra"] = [["nested"]]
    _write("chat", data)
    original = cp.load("chat")
    copies = []
    deepcopy = copy.deepcopy
    with monkeypatch.context() as m:
        m.setattr(copy, "deepcopy", lambda obj, *args: copies.append(obj) or deepcopy(obj, *args))
        loaded = cp.load("chat")
    assert not copies
    row, = loaded["entries"]
    row["extra"]["rows"][0]["value"] = 42
    row["covered"][0]["extra"][0].clear()
    assert cp.load("chat") == original


def test_record_copies_only_changed_rows(monkeypatch, tmp_path):
    from types import SimpleNamespace

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write("chat", _record(tmp_path, 3))
    old = cp._snapshot("chat")
    agent = SimpleNamespace(session_id="chat", _subagent_id="child", _delegate_goal="build")
    writes = []
    save = cp._write_base

    def capture(key, data, entries, fd):
        writes.append(entries)
        save(key, data, entries, fd)

    monkeypatch.setattr(cp, "_write_base", capture)
    cp.record(agent, [{"path": f"{tmp_path}/lane-1", "size": 9}, {"path": f"{tmp_path}/new"}],
              "write_file", trace_paths_omitted=1)
    assert writes[0][0] is old["entries"][0]
    assert old == _record(tmp_path, 3)
    new = cp.load("chat")
    assert new["entries"][1]["size"] == 9
    assert new["tree"] == {"child": "chat"}
    assert new["names"] == {"child": "build"}
    assert new["trace_paths_omitted"] == {"child": 1}


def test_a_saved_record_is_read_again(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write("chat", _record(tmp_path, 5))
    data = cp.load("chat")
    data["entries"] = data["entries"][:2]
    cp._save("chat", data)
    assert len(cp.load("chat")["entries"]) == 2


def test_uncovered_projection_reuses_only_positions(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    data = _record(tmp_path, 5)
    data["entries"][1].update(path=f"{tmp_path}/lane-0/child", by="other")
    data["entries"][0]["decision"] = {"reason": "original"}
    _write("chat", data)
    first = cp.load("chat")["entries"]
    scans = []
    real = cp.re.finditer

    def scan(pattern, *args, **kwargs):
        if pattern == "/":
            scans.append(1)
        return real(pattern, *args, **kwargs)

    monkeypatch.setattr(cp.re, "finditer", scan)
    visible = cp.uncovered_entries(first)
    assert len(visible) == 4
    visible[0]["decision"]["reason"] = "private"
    scans.clear()
    second = cp.load("chat")["entries"]
    assert cp.uncovered_entries(second)[0]["decision"]["reason"] == "original"
    assert not scans
    second[0]["exists"] = False
    assert cp.uncovered_entries(second)[0] is second[1]
    second[0].update(exists=True, path=f"{tmp_path}/moved")
    assert len(cp.uncovered_entries(second)) == 5

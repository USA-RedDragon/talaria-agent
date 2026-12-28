import json
import random
import sys
import time
from types import SimpleNamespace

import pytest

from tools import created_paths as cp
from tools import disk_footprint

KEY = 'large-ledger'
pytestmark = pytest.mark.skipif(sys.version_info < (3, 14), reason='stdlib zstd')


@pytest.fixture(autouse=True)
def _enable_packed_writes(monkeypatch):
    monkeypatch.setattr(cp.packed, 'WRITE_PACKED', True)


def _fixture(groups, seed=0):
    rng = random.Random(seed)
    names = {f'worker-{i:012d}': f'Build dependency {i} ' + 'target ' * 16 for i in range(min(4095, groups))}
    lanes = list(names)
    rows = []
    for group in range(groups):
        lane = lanes[group % min(2619, len(lanes))]
        stamp = 1798100000.0 + rng.random() * 100000
        stem = f'/home/agent/workspace/repository-{group // 8:08d}/build/{group:08d}/artifacts/'
        command = f'build --package={rng.randbytes(12).hex()} --target={group} ' + ' --prefix=build/target' * 10
        common = dict(by=lane, source='trace', tool='terminal', command=command, time=stamp, checked=stamp,
                      exists=True, exact=True, uid=1000, sudo=False, dir=False)
        if group % 15 < 8:
            common['decision'] = dict(action='keep', by=lane, time=stamp, handed_over=group % 3 == 0,
                                      reason=f'Deliverable {group} ' + 'artifact ' * 18)
        for i in range(9):
            name = f'{rng.randbytes(6).hex()}-{i:02d}.output'
            row = dict(path=stem + name, **common, size=rng.randrange(100000))
            if i >= 5 and group % 3:
                row.update(exists=False, size=0, checked=stamp + 10)
                if group % 2:
                    row['deleted_by'] = lane
            rows.append(row)
        if group % 6 == 0:
            rows.append(dict(common, path=stem + 'root', dir=True, size=100000, exact=False, covered=[
                dict(common, path=f'bin/objects/{rng.randbytes(7).hex()}-{j:05d}.obj', size=rng.randrange(100000))
                for j in range(38)]))
    return dict(entries=rows, names=names, tree=dict.fromkeys(names, KEY), finished=lanes[:-1],
                handed_off=lanes[-1:], home='/home/agent', log='original',
                inner={f'/home/agent/component-{i}': {'checked': i, 'count': 5} for i in range(groups * 3)})


def _legacy(tmp_path, monkeypatch, data):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(cp, '_LOADED', {})
    monkeypatch.setattr(cp, '_FLAGS', {})
    path = cp._file(KEY)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as f:
        json.dump(data, f, separators=(',', ':'))
    return path


def test_migrate_large_legacy_base_without_journal(tmp_path, monkeypatch):
    monkeypatch.setattr(cp.packed, '_MIN_ROWS', 1)
    monkeypatch.setattr(cp.packed, 'LEGACY_BYTES', 1)
    groups = 1200
    path = _legacy(tmp_path, monkeypatch, _fixture(groups))
    original = path.stat().st_size
    cp.compact(KEY)
    packed = path.stat().st_size
    cp._LOADED.clear()
    start = time.perf_counter()
    data = cp._snapshot(KEY)
    assert len(data['entries']) == groups * 9 + (groups + 5) // 6
    assert len(data['entries'][9]['covered']) == 38
    assert data['entries'][-1]['by'] == f'worker-{(groups - 1) % 2619:012d}'
    elapsed = time.perf_counter() - start
    print(f'legacy={original} packed={packed} cold={elapsed:.4f}s')
    assert packed < original / 18
    assert packed < 20_000_000
    assert sum(1 for _ in cp._all_entries(data)) == groups * 9 + (groups + 5) // 6 * 39


def test_fold_migrates_once_and_downgrade_is_lossless(tmp_path, monkeypatch):
    monkeypatch.setattr(cp.packed, '_MIN_ROWS', 1)
    monkeypatch.setattr(cp.packed, 'LEGACY_BYTES', 1)
    path = _legacy(tmp_path, monkeypatch, _fixture(12))
    before = cp.load(KEY)
    assert cp.compact_all() == 1
    assert path.read_bytes().startswith(cp.packed.MAGIC)
    after = path.stat()
    cp.compact(KEY)
    assert path.stat().st_ino == after.st_ino
    assert cp.compact_all() == 0
    cp._LOADED.clear()
    assert cp.load(KEY) == {**before, 'log': cp.load(KEY)['log']}
    assert cp.compact_all(legacy=True) == 1
    raw = json.loads(path.read_bytes())
    assert not raw['entries'][9]['exact']
    cp._LOADED.clear()
    assert cp.load(KEY) == {**before, 'log': raw['log']}


def test_failed_migration_keeps_old_pair_and_corrupt_packed_is_never_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(cp.packed, '_MIN_ROWS', 1)
    path = _legacy(tmp_path, monkeypatch, _fixture(10))
    cp.record(SimpleNamespace(session_id=KEY), [{'path': '/home/agent/more'}], 'write_file')
    log = cp._journal(path)
    before = path.read_bytes(), log.read_bytes()
    expected = cp.load(KEY)
    with monkeypatch.context() as failure:
        def fail(*args):
            raise OSError('out of space')
        failure.setattr(cp.os, 'replace', fail)
        with pytest.raises(OSError, match='out of space'):
            cp.compact(KEY)
    assert (path.read_bytes(), log.read_bytes()) == before
    cp._LOADED.clear()
    assert cp.load(KEY) == expected
    cp.compact(KEY)
    raw = path.read_bytes()
    assert raw.startswith(cp.packed.MAGIC)
    for pos in (0, 4, len(raw) // 2, -1):
        damaged = bytearray(raw)
        damaged[pos] ^= 1
        path.write_bytes(damaged)
        cp._LOADED.clear()
        with pytest.raises(cp.packed.InvalidBase):
            cp.record(SimpleNamespace(session_id=KEY), [{'path': '/home/agent/new'}], 'write_file')
        assert path.read_bytes() == damaged and log.stat().st_size == 0


def test_resume_without_row_decode_and_mount_change_reproves(tmp_path, monkeypatch):
    monkeypatch.setattr(cp.packed, '_MIN_ROWS', 1)
    monkeypatch.setattr(cp.packed, 'LEGACY_BYTES', 1)
    monkeypatch.setattr(cp, '_mount_table', lambda: '')
    raw = _fixture(6)
    _legacy(tmp_path, monkeypatch, raw)
    cp.compact(KEY)
    cp._LOADED.clear()
    agent = SimpleNamespace(session_id=KEY, _subagent_id=raw['handed_off'][0])
    with monkeypatch.context() as cold:
        cold.setattr(cp.packed, '_decode', lambda *a: pytest.fail('decoded unrelated entries'))
        cp.mark_running(agent)
        cp._LOADED.clear()
        assert not cp._snapshot(KEY)['handed_off']
    cp._LOADED.clear()
    monkeypatch.setattr(cp, '_mount_table', lambda: 'proc /home/agent/workspace proc rw 0 0')
    assert cp.load(KEY)['entries'] == []


def _exercise(seed, raw):
    rng = random.Random(seed)
    top = SimpleNamespace(session_id=KEY)
    children = [SimpleNamespace(session_id=KEY, _subagent_id=lane) for lane in raw['tree']]
    data = cp.load(KEY)
    paths = [e['path'] for e in cp._all_entries(data)]
    first = paths[0]
    folder = data['entries'][9]['path']
    picked = [first, folder, *rng.sample(paths, 7)]
    results = []

    def readers():
        cp._LOADED.clear()
        snapshot = cp._snapshot(KEY)
        lanes = disk_footprint._build(snapshot, None, 0, None)
        loaded = cp.load(KEY)
        loaded.pop('log')
        results.append((loaded, cp.load_listing(KEY), cp.load_names(KEY), cp.own_paths(top), cp.own_traced(top),
                        cp._lane_flags(KEY), cp._other_chat_paths(KEY, set(picked)), lanes.sums,
                        [json.loads(cp.leftovers_tool('list', agent=a)) for a in (top, children[0], children[1])]))

    readers()
    results.append(cp.decide(children[1], picked, 'keep', 'work product'))
    results.append(cp.decide(children[0], picked, 'hand_over', 'results'))
    cp.user_mark(KEY, [first], kept=True)
    results.append(cp.delete(children[1], [first, folder]))
    results.append(cp.delete(children[0], [first, folder, paths[1]]))
    results.append(cp.record(top, [{'path': paths[1], 'size': 88}], 'write_file'))
    cp.mark_running(children[-1])
    cp.mark_finished(children[0])
    cp.mark_handed_off(children[1])
    readers()
    cp.compact(KEY)
    readers()
    return results


@pytest.mark.parametrize('seed', range(128))
def test_seeded_legacy_and_packed_decisions_and_footprints_match(tmp_path, monkeypatch, seed):
    monkeypatch.setattr(cp, 'time', SimpleNamespace(time=lambda: 1800000000, monotonic=time.monotonic))
    monkeypatch.setattr(cp, '_running_subagents', set)
    monkeypatch.setattr(cp, '_JOURNAL_MIN_BYTES', 1 << 30)
    monkeypatch.setattr(cp, 'agent_run', lambda _: lambda _: (0, '/home/agent'))
    monkeypatch.setattr(cp, 'stat_paths', lambda run, paths: {p: {'size': 1, 'dir': False} for p in paths})
    monkeypatch.setattr(cp, '_delete_path', lambda *a: (0, 'GONE', 'removed'))
    monkeypatch.setattr(cp, '_bulk_unlink', lambda run, pairs: {p for p, _ in pairs})
    monkeypatch.setattr(cp, '_bulk_device_check', lambda key: None)
    monkeypatch.setattr(cp, '_scan_inner', lambda *a: [])
    monkeypatch.setattr(cp.packed, '_PAGE_ROWS', 12)
    monkeypatch.setattr(cp.packed, 'LEGACY_BYTES', 1)
    raw = _fixture(3 + seed % 7, seed)
    raw['entries'][3]['sudo'] = True
    raw['entries'][2]['exact'] = False
    raw['entries'][4]['path'] += '-π'
    results = {}
    for arm in ('legacy', 'cold', 'packed'):
        monkeypatch.setattr(cp.cold, 'MIN_ROWS', 1 if arm == 'cold' else 1 << 30)
        monkeypatch.setattr(cp.packed, '_MIN_ROWS', 1 if arm == 'packed' else 1 << 30)
        path = _legacy(tmp_path / arm, monkeypatch, raw)
        cp.record(SimpleNamespace(session_id='foreign'), [{'path': raw['entries'][9]['path'] + '/x'}], 'write_file')
        if arm == 'packed':
            cp.compact(KEY)
            assert path.read_bytes().startswith(cp.packed.MAGIC)
            cp._LOADED.clear()
        results[arm] = _exercise(seed, raw)
    assert results['packed'] == results['legacy'] == results['cold']


def test_bounded_covered_blocks_and_metadata_fold_reuses_unchanged_pages(tmp_path, monkeypatch):
    monkeypatch.setattr(cp.packed, '_MIN_ROWS', 1)
    monkeypatch.setattr(cp.packed, 'LEGACY_BYTES', 1)
    monkeypatch.setattr(cp.packed, '_PAGE_ROWS', 12)
    raw = _fixture(8)
    _legacy(tmp_path, monkeypatch, raw)
    expected = cp.load(KEY)
    seen = []
    encode = cp.packed._encode

    def checked(page):
        seen.append(sum(1 + len(row.get('covered', ())) for row in page))
        return encode(page)

    monkeypatch.setattr(cp.packed, '_encode', checked)
    cp.compact(KEY)
    assert 0 < max(seen) <= 12
    seen.clear()
    cp._LOADED.clear()
    agent = SimpleNamespace(session_id=KEY, _subagent_id=raw['handed_off'][0])
    cp.mark_running(agent)
    cp.compact(KEY)
    assert not seen
    cp._LOADED.clear()
    after = cp.load(KEY)
    assert after == {**expected, 'handed_off': [], 'log': after['log']}


def test_cold_carry_with_row_journal_uses_exact_metadata_without_expanding_pages(tmp_path, monkeypatch):
    monkeypatch.setattr(cp.packed, '_MIN_ROWS', 1)
    monkeypatch.setattr(cp.packed, 'LEGACY_BYTES', 1)
    monkeypatch.setattr(cp, '_JOURNAL_MIN_BYTES', 1 << 30)
    raw = _fixture(20)
    path = _legacy(tmp_path, monkeypatch, raw)
    cp.compact(KEY)
    agent = SimpleNamespace(session_id=KEY, _subagent_id=raw['handed_off'][0])
    cp.record(agent, [{'path': '/home/agent/more'}, {'path': '/home/agent/more/sub'}], 'write_file')
    cp.record(agent, [{'path': '/home/agent/more', 'dir': True}], 'write_file')
    cp.decide(agent, ['/home/agent/more'], 'keep', 'work product')
    before = cp._journal(path).stat().st_size
    with cp._editing(KEY) as edit:
        edit.set['inner'] = {**edit.data['inner'], '/home/agent/new': {'items': []}}
    expected = cp.load(KEY)
    cp._LOADED.clear()
    with monkeypatch.context() as cold:
        cold.setattr(cp.packed, '_decode', lambda *a: pytest.fail('row replay blocked resumption'))
        cp.mark_running(agent)
        snapshot = cp._snapshot(KEY)
        assert snapshot['inner'] == expected['inner']
        assert len(snapshot['entries']) == len(expected['entries'])
        assert not snapshot['handed_off']
    assert cp._journal(path).stat().st_size - before < 1024
    assert cp.load(KEY) == {**expected, 'handed_off': []}
    cp._LOADED.clear()
    assert cp.load(KEY) == {**expected, 'handed_off': []}


def test_first_append_schedules_one_migration_even_below_journal_threshold(tmp_path, monkeypatch):
    monkeypatch.setattr(cp.packed, '_MIN_ROWS', 1)
    monkeypatch.setattr(cp.packed, 'LEGACY_BYTES', 1)
    monkeypatch.setattr(cp, '_FOLDS', {})
    monkeypatch.setattr(cp, '_JOURNAL_MIN_BYTES', 1 << 30)
    path = _legacy(tmp_path, monkeypatch, _fixture(10))
    work = []
    monkeypatch.setattr(cp, 'threading', SimpleNamespace(
        Thread=lambda *, target, args, **_: SimpleNamespace(start=lambda: work.append((target, args))),
        get_ident=cp.threading.get_ident, RLock=cp.threading.RLock))
    agent = SimpleNamespace(session_id=KEY)
    for i in range(3):
        cp.record(agent, [{'path': f'/home/agent/more-{i}'}], 'write_file')
    assert len(work) == 1
    target, args = work.pop()
    before = cp.load(KEY)
    target(*args)
    assert path.read_bytes().startswith(cp.packed.MAGIC)
    cp._LOADED.clear()
    after = cp.load(KEY)
    assert after == {**before, 'log': after['log']}
    monkeypatch.setattr(cp, '_FOLDS', {})
    cp.record(agent, [{'path': '/home/agent/last'}], 'write_file')
    assert not work


def test_foreign_index_retries_a_failed_packed_refresh(tmp_path, monkeypatch):
    monkeypatch.setattr(cp.packed, '_MIN_ROWS', 1)
    monkeypatch.setattr(cp.packed, 'LEGACY_BYTES', 1)
    path = _legacy(tmp_path, monkeypatch, _fixture(3))
    cp.compact(KEY)
    wanted = {'/home/agent/overlap'}
    assert not cp._other_chat_paths('other', wanted)
    cp.record(SimpleNamespace(session_id=KEY), [{'path': '/home/agent/overlap/item'}], 'write_file')
    raw = path.read_bytes()
    path.write_bytes(raw[:-1])
    cp._LOADED.clear()
    for _ in range(2):
        with pytest.raises(cp.packed.InvalidBase):
            cp._other_chat_paths('other', wanted)
    path.write_bytes(raw)
    assert cp._other_chat_paths('other', wanted) == wanted


def test_empty_file_cannot_be_rewritten_or_downgraded(tmp_path, monkeypatch):
    path = _legacy(tmp_path, monkeypatch, _fixture(3))
    path.write_bytes(b'')
    with pytest.raises(cp.packed.InvalidBase):
        cp.record(SimpleNamespace(session_id=KEY), [{'path': '/home/agent/extra'}], 'write_file')
    with pytest.raises(cp.packed.InvalidBase):
        cp.compact_all(legacy=True)
    assert not path.read_bytes()


def test_undoing_a_temporary_mount_does_not_reuse_the_filtered_count(tmp_path, monkeypatch):
    monkeypatch.setattr(cp.packed, '_MIN_ROWS', 1)
    monkeypatch.setattr(cp.packed, 'LEGACY_BYTES', 1)
    monkeypatch.setattr(cp, '_mount_table', lambda: '')
    raw = _fixture(6)
    _legacy(tmp_path, monkeypatch, raw)
    cp.compact(KEY)
    cp._LOADED.clear()
    with monkeypatch.context() as remount:
        remount.setattr(cp, '_mount_table', lambda: 'proc /home/agent/workspace proc rw 0 0')
        cp.record(SimpleNamespace(session_id=KEY), [{'path': '/home/agent/extra'}], 'write_file')
        assert len(cp._snapshot(KEY)['entries']) == 1
    cp._LOADED.clear()
    entries = cp._snapshot(KEY)['entries']
    assert len(entries) == len(raw['entries']) + 1 == len(list(entries))


def test_directory_sync_failure_blocks_new_generation_appends(tmp_path, monkeypatch):
    import stat

    monkeypatch.setattr(cp.packed, '_MIN_ROWS', 1)
    path = _legacy(tmp_path, monkeypatch, _fixture(3))
    agent = SimpleNamespace(session_id=KEY)
    cp.record(agent, [{'path': '/home/agent/one'}], 'write_file')
    log = cp._journal(path)
    before = log.read_bytes()
    sync = cp.os.fsync

    def refuse_directory(fd):
        if stat.S_ISDIR(cp.os.fstat(fd).st_mode):
            raise OSError('not durable')
        sync(fd)

    with monkeypatch.context() as failure:
        failure.setattr(cp.os, 'fsync', refuse_directory)
        with pytest.raises(OSError, match='not durable'):
            cp.compact(KEY)
        assert path.read_bytes().startswith(cp.packed.MAGIC)
        cp._LOADED.clear()
        with pytest.raises(OSError, match='not durable'):
            cp.record(agent, [{'path': '/home/agent/two'}], 'write_file')
        assert log.read_bytes() == before
    cp.record(agent, [{'path': '/home/agent/two'}], 'write_file')
    cp._LOADED.clear()
    assert [e['path'] for e in cp.load(KEY)['entries'][-2:]] == ['/home/agent/one', '/home/agent/two']


def test_downgrade_validates_and_syncs_previously_visible_legacy_bases(tmp_path, monkeypatch):
    import stat

    monkeypatch.setattr(cp.packed, '_MIN_ROWS', 1)
    monkeypatch.setattr(cp.packed, 'LEGACY_BYTES', 1)
    path = _legacy(tmp_path, monkeypatch, _fixture(3))
    cp.compact(KEY)
    packed = path.read_bytes()
    sync = cp.os.fsync

    def refuse_directory(fd):
        if stat.S_ISDIR(cp.os.fstat(fd).st_mode):
            raise OSError('not durable')
        sync(fd)

    with monkeypatch.context() as failure:
        failure.setattr(cp.os, 'fsync', refuse_directory)
        for _ in range(2):
            with pytest.raises(OSError, match='not durable'):
                cp.compact_all(legacy=True)
            assert json.loads(path.read_bytes())['entries']
    assert not cp.compact_all(legacy=True)
    path.write_bytes(b'{' + packed[1:])
    with pytest.raises(cp.packed.InvalidBase):
        cp.compact_all(legacy=True)

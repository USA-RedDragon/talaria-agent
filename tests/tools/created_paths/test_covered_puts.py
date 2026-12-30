import pytest

import tools.created_paths as cp


class CountedRows(list):
    reads = 0

    def __iter__(self):
        self.reads += len(self)
        return super().__iter__()

    def __getitem__(self, key):
        result = super().__getitem__(key)
        self.reads += len(result) if isinstance(key, slice) else 1
        return result

    def copy(self):
        self.reads += len(self)
        return super().copy()


@pytest.mark.parametrize('compressed', [False, True])
def test_trace_puts_do_not_copy_or_walk_covered_siblings(compressed):
    root = {'path': '/work/tree', 'by': 'lane', 'dir': True, 'size': 1, 'source': 'trace', 'uid': 1000}
    children = [{**root, 'path': f'/work/tree/{i:05}' + 'ab' * (i // 2048), 'dir': False} for i in range(4096)]
    entries = [{**root, 'covered': children}]
    if compressed:
        entries = cp.cold.compress(entries, cp._may_ask)
    original = CountedRows(cp.cold.children(entries[0]))
    entries[0]['covered'] = cp.cold.Rows(original) if compressed else original
    data = {'entries': entries}
    ix = cp._Index(data)
    original.reads = 0
    puts = [{**root, 'path': f'/work/tree/{i:03}' + 'π' * (i % 9), 'dir': False, 'size': i}
            for i in range(512)]
    snapshots = []
    for start in range(0, len(puts), 64):
        snapshots.append(data)
        data = {'entries': cp.cold.copy_entries(data['entries'])}
        assert cp._apply(data, ix, {'put': puts[start:start + 64]}) is ix
    assert original.reads < len(original)
    for wave, snapshot in enumerate([*snapshots, data]):
        expected = cp._compact_entries([root, *children, *puts[:wave * 64]], {})
        assert cp._clone_json(snapshot)['entries'] == expected
        assert snapshot['entries'][0]['covered'][123:257] == expected[0]['covered'][123:257]
    assert all(ix.covered_by[e['path']] == root['path'] and ix.live[e['path']] == e for e in puts)


def test_growing_covered_rows_remain_copyable_and_searchable(monkeypatch):
    root = {'path': '/work/tree', 'by': 'lane', 'dir': True, 'decision': {'action': 'keep'}}
    data = {'entries': [root]}
    ix = cp._Index(data)
    rows = [{**root, 'path': f'/work/tree/{i:04}' + 'x' * (i % 37), 'dir': False} for i in range(4096)]
    reads = 0
    path_of = cp.cold.path_of

    def counted(row):
        nonlocal reads
        reads += 1
        return path_of(row)

    monkeypatch.setattr(cp.cold, 'path_of', counted)
    assert cp._apply(data, ix, {'put': rows}) is ix
    assert reads < len(rows) * 32
    covered = data['entries'][0]['covered']
    copied = cp.cold.copy_entries(covered)
    del copied[1:]
    expected = sorted(rows, key=lambda row: len(row['path']))
    assert copied == expected[:1]
    assert covered == expected
    assert covered[-1] == expected[-1]
    assert covered[::-31] == expected[::-31]
    assert covered[1023:2049] == expected[1023:2049]

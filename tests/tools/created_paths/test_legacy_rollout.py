import json
from types import SimpleNamespace

from tools import created_paths as cp


def test_large_ledgers_stay_readable_by_legacy_writers(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(cp.packed, '_MIN_ROWS', 1)
    monkeypatch.setattr(cp.packed, 'LEGACY_BYTES', 1)
    monkeypatch.setattr(cp, '_JOURNAL_MIN_BYTES', 1 << 30)
    monkeypatch.setattr(cp, '_FOLDS', {})
    agent = SimpleNamespace(session_id='rollback')
    path = cp._file(agent.session_id)
    cp.record(agent, [{'path': '/home/agent/first'}], 'write_file')
    base = json.loads(path.read_bytes())
    assert not base['log'].startswith('lft1-')
    assert cp.compact_all() == 0
    inner = {'/home/agent/first': {'items': []}}
    with cp._editing(agent.session_id) as edit:
        edit.set['inner'] = inner
    op = json.loads(cp._journal(path).read_bytes())
    assert op['log'] == base['log'] and op['set']['inner'] == inner
    assert not cp._FOLDS
    cp.record(agent, [{'path': '/home/agent/second'}], 'write_file')
    assert cp.compact_all() == 1
    folded = json.loads(path.read_bytes())
    assert folded['inner'] == inner
    assert [row['path'] for row in folded['entries']] == ['/home/agent/first', '/home/agent/second']

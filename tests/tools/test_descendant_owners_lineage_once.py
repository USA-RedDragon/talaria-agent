import types

import pytest

from tools import delegate_tool_registry as reg
from tools.approval_own_jobs import _descendant_owners


class _Lineage:
    def __init__(self, tips):
        self.tips = tips
        self.calls = []

    def resolve_resume_target(self, sid):
        self.calls.append(sid)
        return self.tips.get(sid, sid)


def _parent(lineage):
    return types.SimpleNamespace(session_id="root-2", persistence=types.SimpleNamespace(lineage=lineage))


def _records(n):
    out = {}
    for i in range(n):
        owner = "root-1" if i % 2 == 0 else f"other-{i % 5}"
        child = types.SimpleNamespace(session_id=f"child-{i}", _current_task_id=f"task-{i}",
                                      _process_owner_task_ids=set(), _subagent_id=f"sa-{i}")
        out[f"sa-{i}"] = {"subagent_id": f"sa-{i}", "agent": child, "owner_agent_session_id": owner}
    return out


@pytest.fixture
def registry(monkeypatch):
    records = _records(100)
    monkeypatch.setattr(reg, "_active_subagents", records)
    return records


def _expected(records, parent, lineage):
    owners, kids = set(), set()
    for record in records.values():
        owner = record["owner_agent_session_id"]
        if owner in (parent.session_id, lineage.tips.get(parent.session_id, parent.session_id)) or \
                lineage.tips.get(owner, owner) in (parent.session_id, lineage.tips.get(parent.session_id)):
            kids.add(record["subagent_id"])
            owners |= {record["subagent_id"], record["agent"].session_id, record["agent"]._current_task_id}
    return owners, kids


def test_each_session_lineage_resolves_once_per_gate_call(registry):
    lineage = _Lineage({"root-1": "root-2"})
    parent = _parent(lineage)
    owners, kids = _descendant_owners(parent)
    assert len(kids) == 50
    assert (owners, kids) == _expected(registry, parent, lineage)
    assert sorted(lineage.calls) == sorted(set(lineage.calls))
    assert len(lineage.calls) <= 7


def test_rotated_parent_still_owns_its_children(registry):
    lineage = _Lineage({"root-2": "root-3", "root-1": "root-3"})
    parent = _parent(lineage)
    owners, kids = _descendant_owners(parent)
    assert (owners, kids) == _expected(registry, parent, lineage)
    assert len(kids) == 50


def test_single_record_check_keeps_its_answer():
    lineage = _Lineage({"root-1": "root-2"})
    parent = _parent(lineage)
    assert reg._owns_subagent_record({"owner_agent_session_id": "root-1"}, parent)
    assert not reg._owns_subagent_record({"owner_agent_session_id": "other-1"}, parent)

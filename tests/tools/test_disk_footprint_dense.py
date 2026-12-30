import pytest

from tools import created_paths as cp
from tools import disk_footprint as df


@pytest.mark.parametrize("change", ["finish", "remove", "reload"])
def test_dense_refresh_visits_shared_ancestor_chain_once(monkeypatch, change):
    parents = ["/work", "/work/build", "/work/build/obj"]
    siblings = [f"{parents[-1]}/{i}" for i in range(200)]
    entries = [{"path": p, "by": "parent"} for p in parents + ["/stable"]]
    entries.extend({"path": p, "by": "worker"} for p in siblings)
    prior = {"entries": entries}
    old = {"data": prior, "rows": {e["path"]: e for e in entries}, "unique": True}
    if change == "finish":
        data = {**prior, "finished": ["worker"]}
    elif change == "remove":
        data = {"entries": entries[:4]}
    else:
        data = {"entries": [dict(e, time=2) for e in entries]}
    visits = []
    ancestors = cp._ancestors

    def counted(path):
        visits.append(path)
        return ancestors(path)

    monkeypatch.setattr(cp, "_ancestors", counted)
    rows, dirty, removed, unique = df._changes(data, old, False)
    assert unique
    assert list(rows) == [e["path"] for e in data["entries"]]
    assert removed == (set(siblings) if change == "remove" else set())
    assert dirty == (set(rows) if change == "reload" else set(rows) - {"/stable"})
    assert len(visits) <= (0 if change == "reload" else 1)

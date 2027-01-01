from types import SimpleNamespace

import pytest

from tools import created_paths as cp
from tools import disk_footprint as df


@pytest.fixture
def measured(monkeypatch):
    df.reset()
    monkeypatch.setattr(cp, "_home", lambda run: "/home")
    monkeypatch.setattr(df, "settings", df.Settings)

    def measure(data):
        def run(script):
            paths = script.split("set -- ")[1].split(";")[0].split()
            return 0, "FOOTPRINT\n" + "".join(f"S\t1\t{p}\n" for p in paths) + "DONE\n"

        monkeypatch.setattr(cp, "_snapshot", lambda key: data)
        assert df.refresh(SimpleNamespace(session_id="chat"), run, 1)
        return df._CACHE["chat"]

    yield measure
    df.reset()


def test_reuse_measured_roots_even_while_next_probe_is_pending(measured):
    visits = []

    class Hidden(dict):
        def get(self, name, default=None):
            visits.append(name)
            return super().get(name, default)

    rows = [{"path": "/out", "by": "chat"}, {"path": "/a/b", "size": 7, "by": "child"}]
    rows.extend(Hidden(path=f"/out/{i}", by="child") for i in range(500))
    data = {"chat": "chat", "entries": rows, "tree": {"child": "chat"}}
    cache = measured(data)
    visits.clear()
    first = df._update_lanes(data, cache, 1, None)
    assert first.entries == tuple(rows[:2])
    assert first.total("child") == 1024
    latest = {**data, "entries": [*rows, {"path": "/a", "size": 13, "by": "chat"}]}
    second = df._update_lanes(latest, cache, 90, first)
    assert second.entries == (rows[0], latest["entries"][-1])
    assert second.total("child") == 0
    assert second.total("chat") == 1037
    assert not visits


def test_reordered_and_unmeasurable_rows_keep_ledger_semantics(measured):
    a, b = ({"path": p, "by": "chat"} for p in ("/a", "/b"))
    data = {"chat": "chat", "entries": [a, b]}
    hit = df._update_lanes(data, measured(data), 1, None)
    for rows in ([b, a], [b, a, {"path": "docker-volume:v", "by": "chat", "size": 4}], [a, b, a]):
        data = {**data, "entries": rows}
        hit = df._update_lanes(data, measured(data), 2, hit)
        assert hit.lane("chat") == rows
        assert hit.total("chat") == sum(df._size(row, hit.cache) for row in rows)

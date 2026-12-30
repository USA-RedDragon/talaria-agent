from types import SimpleNamespace

import pytest

from tools import created_paths as cp
from tools import disk_footprint as df


@pytest.fixture
def ledger(monkeypatch):
    data = {"entries": [{"path": f"/work/file-{i}"} for i in range(320)]}
    monkeypatch.setattr(cp, "_snapshot", lambda key: data.copy())
    monkeypatch.setattr(cp, "_home", lambda run: "/home")
    monkeypatch.setattr(df, "settings", df.Settings)
    df.reset()
    yield data
    df.reset()


def measure(now, fail=0):
    batches = []

    def run(script):
        paths = script.split("set -- ")[1].split(";")[0].split()
        batches.append(paths)
        rows = "".join(f"S\t{now}\t{p}\n" for p in paths)
        if len(batches) == fail:
            return 0, "FOOTPRINT\n" + rows[:-20] + "\nDONE\n"
        return 0, "FOOTPRINT\n" + rows + "DONE\n"

    assert df.refresh(SimpleNamespace(session_id="chat"), run, now) == (not fail)
    return [p for batch in batches for p in batch]


def test_reload_only_measures_changed_rows(ledger):
    assert len(measure(1)) == 320
    ledger["entries"] = [row.copy() for row in ledger["entries"]]
    ledger["entries"][1]["time"] = 2
    assert measure(20) == ["/work/file-1"]
    assert df._CACHE["chat"]["sizes"]["/work/file-0"] == 1024

def test_only_visible_roots_are_probed_and_revealed_children_are_fresh(ledger):
    parent = {"path": "/work", "dir": True, "by": "root"}
    ledger["entries"] = [parent, *ledger["entries"]]
    assert measure(1) == ["/work"]
    ledger["entries"] = [*ledger["entries"], {"path": "/work/new", "by": "other"}]
    assert measure(20) == ["/work"]
    ledger["entries"] = ledger["entries"][1:]
    assert len(measure(40)) == 321
    assert df._CACHE["chat"]["sizes"]["/work/new"] == 40 * 1024
    ledger["entries"] = [*ledger["entries"], parent]
    assert measure(60) == ["/work"]
    assert df._CACHE["chat"]["sizes"] == {"/work": 60 * 1024}

def test_failed_probe_retains_completed_batches_privately_across_edits(ledger):
    assert len(measure(1, fail=2)) == 256
    assert "chat" not in df._CACHE
    ledger["entries"] = [{"path": "/work/file-0", "time": 2}, *ledger["entries"][1:]]
    assert measure(70) == ["/work/file-0", *(f"/work/file-{i}" for i in range(128, 320))]
    sizes = df._CACHE["chat"]["sizes"]
    assert sizes["/work/file-0"] == sizes["/work/file-128"] == 70 * 1024
    assert sizes["/work/file-1"] == 1024

def test_sparse_copy_skips_reading_unchanged_rows(ledger):
    visits = []

    class Row(dict):
        def get(self, name, default=None):
            visits.append(name)
            return super().get(name, default)

    ledger["entries"] = [Row(row) for row in ledger["entries"]]
    measure(1)
    visits.clear()
    ledger["entries"] = [*ledger["entries"], {"path": "/work/new"}]
    assert measure(20) == ["/work/new"]
    assert not visits

def test_ancestor_replacement_invalidates_nested_files_even_with_trailing_slash(ledger):
    parent = {"path": "/work/", "dir": True}
    ledger["entries"] = [parent, *ledger["entries"]]
    assert measure(1) == ["/work/"]
    ledger["entries"] = [*ledger["entries"], {"path": "/work/nested/file"}]
    assert measure(20) == ["/work/"]

def test_reloaded_covered_rows_are_compared_without_hydration(ledger, monkeypatch):
    def revision(size):
        return cp.cold.compress([{
            "path": "/work", "dir": True, "covered": [{"path": "/work/file", "size": size}],
        }], cp._may_ask)

    ledger["entries"] = revision(1)
    assert measure(1) == ["/work"]
    reads = []
    read = cp.cold.read
    monkeypatch.setattr(cp.cold, "read", lambda row: reads.append(1) or read(row))
    ledger["entries"] = revision(1)
    assert not measure(20)
    ledger["entries"] = revision(2)
    assert measure(40) == ["/work"]
    assert not reads

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from tools import created_paths as cp


def seed(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = cp._file("chat")
    path.parent.mkdir(parents=True)
    root = dict(path="/work/root", source="command", exists=True, dir=True, size=8, exact=True,
                decision={"action": "keep", "reason": "work"})
    rows = [root, {**root, "path": "/work/root/file"}]
    rows.append({**root, "path": "/work/root/separate", "by": "child"})
    rows.extend({**root, "exists": False, "path": f"/work/gone{i}"} for i in range(8000))
    cp._save("chat", dict(chat="chat", entries=rows, tree={}, names={"child": "goal"}))
    return path


def encoded(listing):
    return json.dumps(listing, default=dict).encode()


@pytest.mark.parametrize("fold", [False, True])
def test_restart_listing_without_base_replay(tmp_path, monkeypatch, fold):
    seed(tmp_path, monkeypatch)
    with cp._editing("chat") as edit:
        edit.row(edit.data["entries"][0])["size"] = 42
    cp._LOADED.clear()
    expected = encoded(cp.load_listing("chat"))
    if fold:
        assert cp.compact_all() == 1
    cp._LOADED.clear()
    original = cp._read_base
    reads = []

    def counted(path):
        reads.append(path)
        return original(path)

    monkeypatch.setattr(cp, "_read_base", counted)
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(cp.load_listing, ["chat"] * 4))
    assert all(encoded(result) == expected for result in results)
    assert not reads
    assert all(result is results[0] for result in results)
    with pytest.raises(TypeError):
        results[0]["entries"][0]["decision"]["reason"] = "changed"
    assert cp.load("chat")["entries"][0]["covered"][0]["path"] == "/work/root/file"
    assert len(reads) == 1


@pytest.mark.parametrize("change", ["base", "log", "mounts", "corrupt", "missing", "version", "race"])
def test_restart_listing_rejects_stale_projection(tmp_path, monkeypatch, change):
    path = seed(tmp_path, monkeypatch)
    cp._LOADED.clear()
    initial = cp.load_listing("chat")
    cache = path.with_suffix(".listing")
    assert cache.is_file()
    cp._LOADED.clear()
    original = cp.listing_generation("chat")

    def append():
        log = json.loads(path.read_bytes())["log"]
        with cp._journal(path).open("a") as journal:
            journal.write(json.dumps({"log": log, "names": {"child": "other"}}) + "\n")

    if change == "base":
        path.write_bytes(path.read_bytes().replace(b'"goal"', b'"test"'))
    elif change == "log":
        append()
    elif change == "mounts":
        monkeypatch.setattr(cp, "_mount_table", lambda: "proc /work proc rw 0 0")
    elif change == "corrupt":
        cache.write_bytes(cache.read_bytes().replace(b'"goal"', b'"test"'))
    elif change == "missing":
        cache.unlink()
    elif change == "version":
        monkeypatch.setattr(cp.listing_cache, "_VERSION", 999)
    else:
        read = cp.listing_cache.read

        def replaced(*args):
            saved = read(*args)
            append()
            return saved

        monkeypatch.setattr(cp.listing_cache, "read", replaced)
    listing = cp.load_listing("chat")
    assert "chat" in cp._LOADED
    assert encoded(listing) == encoded(cp._ledger("chat").listing)
    if change in ("base", "log", "race"):
        assert cp.listing_generation("chat") != original
        assert listing["names"] != initial["names"]
    if change == "mounts":
        assert not listing["entries"]


def test_restart_listing_does_not_serialize_unbounded_projection(tmp_path, monkeypatch):
    seed(tmp_path, monkeypatch)
    cp._LOADED.clear()
    dumps = json.dumps

    def bounded(obj, *args, **kwargs):
        if hasattr(obj, "get") and "entries" in obj:
            raise AssertionError("encoded whole projection at once")
        return dumps(obj, *args, **kwargs)

    monkeypatch.setattr(json, "dumps", bounded)
    assert cp.load_listing("chat")["entries"]


def test_refresh_cannot_pair_new_stamp_with_previous_listing(tmp_path, monkeypatch):
    path = seed(tmp_path, monkeypatch)
    cp._ledger("chat")
    with ThreadPoolExecutor(1) as pool, cp._read_gate(path):
        with cp._journal(path).open("a") as journal:
            journal.write("\n")
        assert pool.submit(cp.listing_generation, "chat").result(timeout=5) is None

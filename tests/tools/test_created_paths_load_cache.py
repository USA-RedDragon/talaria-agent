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


def test_a_saved_record_is_read_again(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write("chat", _record(tmp_path, 5))
    data = cp.load("chat")
    data["entries"] = data["entries"][:2]
    cp._save("chat", data)
    assert len(cp.load("chat")["entries"]) == 2

import json
from types import SimpleNamespace

import tools.created_paths as cp


def _write(key, data):
    path = cp._file(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**data, "log": "abcd"}), encoding="utf-8")


def _record(home, n, **extra):
    entries = [{"path": f"{home}/lane-{i}", "dir": True, "exists": True, "exact": True, "size": i, "by": "child",
                "source": "file_tool", "time": i} for i in range(n)]
    return {"chat": "chat", "entries": entries, "tree": {"child": "chat"}, "names": {}, **extra}


def _child():
    return SimpleNamespace(session_id="child", _delegate_parent_session_id="chat", _subagent_id="child")


def _cold():
    with cp._LOADED_LOCK:
        cp._LOADED.clear()


def _count(monkeypatch):
    calls = []
    real = cp._compact_entries
    monkeypatch.setattr(cp, "_compact_entries", lambda *a: calls.append(1) or real(*a))
    return calls


def test_a_running_child_with_nothing_to_withdraw_does_not_fold_the_ledger(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(cp, "chat_key", lambda agent: "chat")
    monkeypatch.setattr(cp, "creator_id", lambda agent: "child")
    _write("chat", _record(tmp_path, 50, finished=["other"]))
    _cold()
    before = cp._file("chat").read_bytes()
    calls = _count(monkeypatch)
    for _ in range(5):
        cp.mark_running(_child())
    assert not calls
    assert cp._file("chat").read_bytes() == before
    assert cp.load("chat")["finished"] == ["other"]


def test_a_finished_child_is_still_withdrawn_from_a_cold_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(cp, "chat_key", lambda agent: "chat")
    monkeypatch.setattr(cp, "creator_id", lambda agent: "child")
    _write("chat", _record(tmp_path, 5, finished=["child", "other"], handed_off=["child"]))
    _cold()
    cp.mark_running(_child())
    data = cp.load("chat")
    assert data["finished"] == ["other"] and data["handed_off"] == []


def test_a_cold_resume_does_not_publish_old_rows_under_a_replaced_base(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(cp, "chat_key", lambda agent: "chat")
    _write("chat", _record(tmp_path, 1, handed_off=["child"]))
    _write("replacement", _record(tmp_path, 2, handed_off=["child", "other"]))
    _cold()
    decode = cp.decode_record

    def replace_after_read(raw):
        result = decode(raw)
        if cp._file("replacement").exists():
            cp._file("replacement").replace(cp._file("chat"))
        return result

    monkeypatch.setattr(cp, "decode_record", replace_after_read)
    cp.mark_running(_child())
    data = cp.load("chat")
    assert len(data["entries"]) == 2
    assert data["handed_off"] == ["other"]


def test_a_finish_in_the_journal_is_withdrawn_after_a_restart(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(cp, "chat_key", lambda agent: "chat")
    monkeypatch.setattr(cp, "creator_id", lambda agent: "child")
    _write("chat", _record(tmp_path, 5))
    cp.mark_finished(_child())
    assert cp._log_stat(cp._file("chat"))[1]
    _cold()
    cp.mark_running(_child())
    _cold()
    assert cp.load("chat")["finished"] == []
    cp.mark_handed_off(_child())
    _cold()
    calls = _count(monkeypatch)
    cp.mark_running(_child())
    assert calls
    _cold()
    assert cp.load("chat")["handed_off"] == []

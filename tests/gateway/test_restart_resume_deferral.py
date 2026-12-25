"""Leftovers and disk-footprint refreshes wait while a takeover admits the work the last gateway carried."""
import threading
import time
from types import SimpleNamespace

from gateway import resume_admission


def test_background_refreshes_wait_while_carried_work_is_admitted(monkeypatch):
    from tools import created_paths, disk_footprint
    started = []
    monkeypatch.setattr(threading, "Thread", lambda *a, **k: SimpleNamespace(start=lambda: started.append(k.get("name"))))
    monkeypatch.setattr(created_paths, "chat_key", lambda agent: "chat-1")
    monkeypatch.setattr(disk_footprint.cp, "chat_key", lambda agent: "chat-1")
    monkeypatch.setattr(disk_footprint.cp, "agent_run", lambda agent: object())
    resume_admission.mark_takeover()
    created_paths.refresh_soon(SimpleNamespace())
    disk_footprint._kick(SimpleNamespace(), time.time())
    assert started == []
    monkeypatch.setattr(resume_admission, "_takeover_at", float("-inf"))
    created_paths._REFRESHING.pop("chat-1", None)
    created_paths.refresh_soon(SimpleNamespace())
    disk_footprint._kick(SimpleNamespace(), time.time())
    assert started == ["leftovers-refresh", "disk-footprint"]

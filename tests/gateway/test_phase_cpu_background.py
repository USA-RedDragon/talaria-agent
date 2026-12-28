import asyncio
import time
from threading import Thread, get_ident
from types import SimpleNamespace

import pytest

from agent.phase_cpu import snapshot


def _count(totals, label):
    return totals.get(label, {}).get("count", 0)


def test_leftovers_refresh_and_disk_footprint_are_charged_on_their_workers(monkeypatch):
    from tools import created_paths, disk_footprint

    agent = object()
    key = "synthetic-phase-background"
    run = object()
    threads = []
    called = []
    start = Thread.start

    def track_start(thread):
        threads.append(thread)
        start(thread)

    monkeypatch.setattr(Thread, "start", track_start)
    monkeypatch.setattr(created_paths, "chat_key", lambda _: key)
    monkeypatch.setattr(created_paths, "agent_run", lambda _: run)
    monkeypatch.setattr(created_paths, "refresh_now", lambda owner: called.append((owner, get_ident())))
    monkeypatch.setattr(disk_footprint, "refresh", lambda owner, _, **kw: called.append((owner, get_ident())))
    monkeypatch.setattr(created_paths, "_REFRESHING", {})
    before = snapshot()
    created_paths.refresh_soon(agent)
    disk_footprint._kick(agent, time.monotonic())
    for thread in threads:
        thread.join(timeout=5)
        assert not thread.is_alive()
    assert len(threads) == len(called) == 2
    assert all(owner is agent and ident != get_ident() for owner, ident in called)
    after = snapshot()
    assert _count(after, "gateway.background.leftovers_refresh") - _count(before, "gateway.background.leftovers_refresh") == 1
    assert _count(after, "gateway.background.disk_footprint") - _count(before, "gateway.background.disk_footprint") == 1


def test_change_watcher_phase_covers_the_signature_scan(monkeypatch):
    from tui_gateway import server

    change = iter((0, 1))
    broadcasts = []
    monkeypatch.setattr(server, "_CHANGE_WATCHES", {"cron.changed": (1.0, lambda: next(change), dict)})
    for name in ("_change_sigs", "_change_checked_at", "_change_broadcast_at"):
        monkeypatch.setattr(server, name, {})
    monkeypatch.setattr(server, "_broadcast_global_event", lambda event, payload: broadcasts.append((event, payload)))
    before = snapshot()
    server._broadcast_watched_changes(now=1.0)
    server._broadcast_watched_changes(now=2.0)
    assert broadcasts == [("cron.changed", {})]
    label = "gateway.background.change_watcher"
    assert _count(snapshot(), label) - _count(before, label) == 2


@pytest.mark.asyncio
async def test_dashboard_cron_listing_measures_the_worker(monkeypatch):
    from hermes_cli.web_routers import cron

    loop_thread = get_ident()

    def list_jobs(profile, operation, include_disabled):
        assert (profile, operation, include_disabled) == ("default", "list_jobs", True)
        return [{"id": "synthetic", "worker": get_ident()}]

    monkeypatch.setattr(cron, "_call_cron_for_profile", list_jobs)
    before = snapshot()
    jobs = await asyncio.wait_for(cron.list_cron_jobs("default"), 10)
    assert len(jobs) == 1 and jobs[0]["id"] == "synthetic"
    assert jobs[0]["worker"] != loop_thread
    label = "gateway.cron.list"
    assert _count(snapshot(), label) - _count(before, label) == 1


def test_turn_publication_counts_lifecycle_frames_not_token_deltas():
    from gateway.session_events import SessionEvents

    stream = SessionEvents()
    observed = []
    stream.observers.add(lambda frame: observed.append(frame["params"]["type"]))
    before = snapshot()
    for event_type in ("message.delta", "reasoning.delta", "tool.complete", "message.complete"):
        assert stream.publish("synthetic", {"text": "content"}, event_type=event_type)
    assert observed == ["message.delta", "reasoning.delta", "tool.complete", "message.complete"]
    label = "turn.post.hub_publish"
    assert _count(snapshot(), label) - _count(before, label) == 2

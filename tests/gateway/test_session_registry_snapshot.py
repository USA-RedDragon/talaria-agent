import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from gateway import plugin_keyless_inject, run_runtime, session_policy, session_runtime_workers
from gateway.session_authorities import SessionAuthorities
from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_local import LocalSessionAdapter
from gateway.session_local_recovery import local_source
from persistence.core.errors import AuthorityRefusal


def authority(home):
    return SessionAuthority(SimpleNamespace(_draining=False), profile_id=str(home),
                            instance_id="test", epoch=1, persistence=None)


@pytest.mark.parametrize("reader, attribute", [
    ("authorize", "source"),
    ("other_profile", "route"),
    ("executing", "task"),
    ("shutdown_tasks", "task"),
    ("secret_refs", "source"),
    ("name_lane", "route"),
    ("detach", "subscribers"),
])
def test_open_while_scanning_live_sessions(tmp_path, reader, attribute):
    owner = authority(tmp_path)
    adapter = LocalSessionAdapter(owner)
    source = local_source(owner, "target", "user")
    adapter.register_source(source)
    scanning = threading.Event()
    published = threading.Barrier(4, timeout=5)
    reader_id = threading.get_ident()

    class First(LiveSession):
        def __getattribute__(self, key):
            if key == attribute and threading.get_ident() == reader_id and not scanning.is_set():
                scanning.set()
                published.wait()
            return super().__getattribute__(key)

    owner.sessions["first"] = First(None, "first")
    owner.sessions["target"] = LiveSession(source, "target")
    assert not scanning.is_set()

    def open_session(sid):
        assert scanning.wait(5)
        ref = owner._publish_route(local_source(owner, sid, "user"), sid, sid)
        published.wait()
        return ref.session_id

    with ThreadPoolExecutor(3) as pool:
        opened = [pool.submit(open_session, sid) for sid in ("a", "b", "c")]
        if reader == "authorize":
            assert adapter.authorize_source(source) is True
        elif reader == "other_profile":
            home = tmp_path / "other"
            registry = SessionAuthorities(home)
            registry.add(home, authority(home))
            registry.add(tmp_path, owner)
            runner = SimpleNamespace(session_authorities=registry)
            assert plugin_keyless_inject.resolve(runner, plugin_home=home, calling_session_key="missing",
                                                 plugin_id="test") is None
        elif reader == "executing":
            assert list(session_runtime_workers.executing_sessions(owner)) == []
        elif reader == "shutdown_tasks":
            assert run_runtime._authority_tasks(owner) == []
        elif reader == "secret_refs":
            assert session_policy._secret_refs(owner, {"target"}) == set()
        elif reader == "name_lane":
            owner.name_lane("target", "target", source)
        else:
            with pytest.raises(AuthorityRefusal, match="not_found"):
                asyncio.run(owner.detach(None, "missing"))
        assert [work.result() for work in opened] == ["a", "b", "c"]
    assert set(owner.sessions) == {"first", "target", "a", "b", "c"}
    assert adapter.authorize_source(local_source(owner, "target", "user")) is False
    del owner.sessions["target"]
    assert adapter.authorize_source(source) is False


def test_profile_count_during_hot_serve(tmp_path, monkeypatch):
    from gateway import session_authorities

    registry = SessionAuthorities(tmp_path)
    registry.add(tmp_path, authority(tmp_path))

    def count(entries):
        first = next(entries)
        with ThreadPoolExecutor(1) as pool:
            pool.submit(registry.add, tmp_path / "new", authority(tmp_path / "new")).result(5)
        return first + sum(entries)

    monkeypatch.setattr(session_authorities, "sum", count, raising=False)
    assert len(registry) == 1
    assert registry.for_home(tmp_path / "new") is not None


def test_clarify_during_viewer_detach(tmp_path):
    owner = authority(tmp_path)
    adapter = LocalSessionAdapter(owner)
    adapter.policies["chat"] = SimpleNamespace(source="cli")
    live = owner.sessions["chat"] = LiveSession(None, "chat")

    class Viewer:
        @property
        def capabilities(self):
            with ThreadPoolExecutor(1) as pool:
                pool.submit(live.subscribers.pop, "leaving").result(5)
            return ()

    live.subscribers.update(first=Viewer(), leaving=SimpleNamespace(capabilities=()), responder=SimpleNamespace(capabilities={"session:respond"}))
    assert adapter._unanswerable_clarify("chat") is None
    assert "leaving" not in live.subscribers


def test_work_count_during_managed_worker_start(tmp_path):
    owner = authority(tmp_path)
    owner.runner.session_authority = owner
    workers = owner._managed_workers

    def starting():
        with ThreadPoolExecutor(1) as pool:
            pool.submit(workers.setdefault, "new", SimpleNamespace(closed=threading.Event())).result(5)
        return False

    workers["first"] = SimpleNamespace(closed=SimpleNamespace(is_set=starting))
    assert session_runtime_workers.uncounted_runtime_work(owner.runner) == 1
    assert set(workers) == {"first", "new"}


def test_stop_during_cron_completion(tmp_path):
    from gateway.session_cron import _cancellations

    owner = authority(tmp_path)
    cancellations = _cancellations(owner)

    def complete():
        with ThreadPoolExecutor(1) as pool:
            pool.submit(cancellations.pop, "first").result(5)

    cancellations["first"] = SimpleNamespace(set=complete)
    cancellations["second"] = threading.Event()
    session_runtime_workers.stop_authority_work(owner)
    assert cancellations["second"].is_set()

from types import SimpleNamespace

import pytest

import persistence_assembly
from cron.jobs import use_cron_store
from cron.occurrences import completed_occurrence, get_catch_up_occurrence_count, record_catch_up_occurrence
from gateway.run_delivery_queue_watch import DeliveryQueueWatch
from hermes_cli.data_cleanup_holders import _refuse_cron_writers
from persistence.core.errors import CorruptStoreError


def test_occurrence_accepts_completion_proof_from_repository(monkeypatch, tmp_path):
    slot = "2026-11-01T06:30:00+00:00"
    reads = []

    class ExecutionHistory:
        def completed_occurrences(self, job_id, instant):
            reads.append((job_id, instant))
            return [{"id": "past", "finished_at": "2026-11-01T06:00:00+00:00", "claimed_at": None},
                    {"id": "exact", "finished_at": slot, "claimed_at": None}]

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(persistence_assembly, "open_cron_store",
                        lambda cron_dir, **options: SimpleNamespace(executions=ExecutionHistory()), raising=False)

    assert completed_occurrence({"id": "job"}, "2026-11-01T01:30:00-05:00")
    assert reads == [("job", slot)]
    assert not (tmp_path / "cron" / "executions.db").exists()


def test_delivery_watch_wakes_on_repository_stamp_without_queue_files(monkeypatch, tmp_path):
    first, second = tmp_path / "one", tmp_path / "two"
    stamps = {first / "cron": None, second / "cron": None}
    monkeypatch.setattr(
        persistence_assembly, "open_cron_store",
        lambda cron_dir, **options: SimpleNamespace(
            delivery=SimpleNamespace(change_stamp=lambda: stamps[cron_dir]),
        ), raising=False,
    )
    watch = DeliveryQueueWatch(lambda: [first, second], lambda: None)
    assert not watch.changed()
    stamps[second / "cron"] = "changed"
    assert watch.changed()
    assert not watch.changed()
    assert not first.exists()
    assert not second.exists()


def test_cleanup_refuses_handoff_reported_by_repository_without_local_file(monkeypatch, tmp_path):
    monkeypatch.setattr(
        persistence_assembly, "open_cron_store",
        lambda cron_dir, **options: SimpleNamespace(
            executions=SimpleNamespace(inspect_active_owners=lambda: [
                {"id": "remote-claim", "pid": 42, "handoff_pending": True},
            ]),
        ), raising=False,
    )
    with pytest.raises(RuntimeError, match="remote-claim is being handed"):
        _refuse_cron_writers(tmp_path)
    assert not (tmp_path / "cron").exists()


def test_cleanup_owner_probe_never_initializes_or_overwrites_ledger(tmp_path):
    home = tmp_path / "absent"
    _refuse_cron_writers(home)
    assert not home.exists()

    ledger = home / "cron" / "executions.db"
    ledger.parent.mkdir(parents=True)
    ledger.write_bytes(b"not a sqlite database")
    with pytest.raises(RuntimeError, match="cannot inspect cron owners") as refusal:
        _refuse_cron_writers(home)
    assert isinstance(refusal.value.__cause__, CorruptStoreError)
    assert ledger.read_bytes() == b"not a sqlite database"


def test_catch_up_counter_uses_existing_marker_in_the_scoped_cron_directory(tmp_path):
    first, second = tmp_path / "one", tmp_path / "two"
    marker = first / "cron" / "catch_up_occurrences"
    marker.parent.mkdir(parents=True)
    marker.write_text("4", encoding="utf-8-sig")
    with use_cron_store(first):
        assert get_catch_up_occurrence_count() == 4
        record_catch_up_occurrence()
        assert get_catch_up_occurrence_count() == 5
    with use_cron_store(second):
        assert get_catch_up_occurrence_count() == 0
    assert not second.exists()
    assert not (first / "cron" / "executions.db").exists()

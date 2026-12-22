"""Hosted attachment byte placement, using real SQLite and the S3 driver with an in-memory bucket."""

import sqlite3
from contextlib import closing

import pytest

import blob_storage
from persistence.gateway.hosted_rooms import AttachmentIntegrityError, AttachmentNotFoundError
from tests.persistence_sqlite.hosted._task_fixtures import ROOM, make_hosted
from tests.test_blob_storage_s3 import Bucket


@pytest.fixture
def bucket(monkeypatch):
    bucket = Bucket()
    monkeypatch.setattr(blob_storage, "_new_s3_client", lambda settings: bucket)
    return bucket


def _configure(home):
    (home / "config.yaml").write_text("blob_storage:\n  driver: s3\n  s3:\n    bucket: attachments\n")


def _put(repo, placement="profile", upload="up", now=100, data=b"hello"):
    return repo.put(placement=placement, room_id=ROOM, upload_id=upload, kind="file", name="a.txt",
                    mime="text/plain", data=data, now=now)


def _commit(repo, row, placement="profile"):
    manifest = [{key: row[key] for key in ("attachment_id", "kind", "name", "size", "mime")}]
    repo.commit_message_with_receipt(placement=placement, room_id=ROOM, event_id="event", manifest=manifest,
                                     recipient_member_ids=["m1"], now=110)
    return dict(placement=placement, room_id=ROOM, event_id="event", attachment_id=row["attachment_id"],
                recipient_member_id="m1", now=120)


def test_bytes_follow_bound_profile_and_verified_dedup(bucket, monkeypatch):
    hosted = make_hosted()
    with closing(hosted.backend):
        home = hosted.path("profile").parent
        _configure(home)
        repo = hosted.store.hosted_room_attachments
        row = _put(repo)
        assert not (home / "hosted-room-attachments").exists()
        (key,) = bucket.objects
        assert key.startswith("profiles/profile-a/hosted-room-attachments/blobs/")
        assert bucket.objects[key] == b"hello"
        assert _put(repo)["idempotent"]
        assert _put(repo, upload="again")["attachment_id"] != row["attachment_id"]
        assert len(bucket.calls) == 1
        read = _commit(repo, row)
        assert repo.read(**read).data == b"hello"
        with monkeypatch.context() as guard:
            guard.setattr(bucket, "get_object", lambda **kw: pytest.fail("unauthorized byte access"))
            with pytest.raises(AttachmentNotFoundError):
                repo.read(**{**read, "recipient_member_id": "other"})
        bucket.objects[key] = b"other"
        with pytest.raises(AttachmentIntegrityError):
            _put(repo)
        with pytest.raises(AttachmentIntegrityError):
            repo.read(**read)
        del bucket.objects[key]
        with pytest.raises(AttachmentIntegrityError):
            repo.read(**read)


def test_sweep_fences_release_and_orphans_by_placement(bucket, monkeypatch):
    hosted = make_hosted(None)
    with closing(hosted.backend):
        home = hosted.path("profile").parent
        _configure(home)
        repo = hosted.store.hosted_room_attachments
        read = _commit(repo, _put(repo))
        _put(repo, upload="expires")
        _put(repo, upload="alone", data=b"expires")
        shared = _commit(repo, _put(repo, "shared"), "shared")
        assert len(bucket.objects) == 3
        prefix = "default/hosted-room-attachments/blobs/profile/"
        other = prefix + "other/blob_" + "f" * 32
        bucket.objects[other] = b"foreign"
        for i in range(4):
            bucket.objects[prefix + f"blob_{i:032x}"] = b"orphan"
        listing = bucket.list_objects_v2
        monkeypatch.setattr(bucket, "list_objects_v2", lambda **kw: listing(**{**kw, "MaxKeys": 2}))
        assert repo._prune("profile", 5000) == 2
        assert sorted(bucket.objects.values()) == [b"foreign", b"hello", b"hello"]
        assert repo.read(**read).data == repo.read(**shared).data == b"hello"


def test_shared_ranges_use_install_owner_and_fence_total_size(bucket, monkeypatch):
    hosted = make_hosted()
    with closing(hosted.backend):
        _configure(hosted.path("shared").parent)
        repo = hosted.store.hosted_room_attachments
        read = _commit(repo, _put(repo, "shared"), "shared")
        (key,) = bucket.objects
        assert key.startswith("default/hosted-room-attachments/blobs/shared/")
        get = bucket.get_object
        calls = []

        def record(**kw):
            calls.append(kw.get("Range"))
            return get(**kw)

        monkeypatch.setattr(bucket, "get_object", record)
        assert repo.read_range(**read, offset=2, length=100).data == b"llo"
        assert calls == ["bytes=2-4"]
        bucket.objects[key] += b"!"
        with pytest.raises(AttachmentIntegrityError):
            repo.read_range(**read, offset=2, length=1)


def test_legacy_mapping_is_read_only_and_uses_owning_database(tmp_path):
    import persistence_assembly

    hosted = make_hosted(None)
    with closing(hosted.backend):
        home = hosted.path("profile").parent
        expected = []
        directory = home / "hosted-room-attachments/blobs"
        for placement in ("profile", "shared"):
            _put(hosted.store.hosted_room_attachments, placement, data=placement.encode())
            blob = next(path for path in directory.iterdir() if path.read_bytes() == placement.encode())
            expected.append((blob.relative_to(home).as_posix(), f"hosted-room-attachments/blobs/{placement}/{blob.name}"))
        (directory / ("blob_" + "0" * 32)).write_bytes(b"unowned")
        assert list(persistence_assembly.legacy_attachment_keys(home)) == expected
        empty = tmp_path / "empty"
        assert not list(persistence_assembly.legacy_attachment_keys(empty))
        assert not empty.exists()


def test_shared_local_directory_never_sweeps_the_other_database():
    hosted = make_hosted(None)
    with closing(hosted.backend):
        repo = hosted.store.hosted_room_attachments
        profile = _commit(repo, _put(repo))
        shared = _commit(repo, _put(repo, "shared"), "shared")
        directory = hosted.path("profile").parent / "hosted-room-attachments/blobs"
        pending = directory / ("blob_" + "a" * 32)
        with closing(sqlite3.connect(hosted.path("shared"))) as writer:
            writer.execute("BEGIN IMMEDIATE")
            pending.write_bytes(b"in flight")
            repo._sweep_orphans("profile")
            assert pending.exists()
        repo._sweep_orphans("profile")
        assert not pending.exists()
        assert repo.read(**profile).data == repo.read(**shared).data == b"hello"


def test_first_remote_prepare_after_migration_sweeps_remote_not_local(bucket):
    from persistence_assembly import legacy_attachment_keys, open_persistence_reader

    hosted = make_hosted()
    with closing(hosted.backend):
        home = hosted.path("profile").parent
        repo = hosted.store.hosted_room_attachments
        read = _commit(repo, _put(repo))
        ((source, target),) = legacy_attachment_keys(home)
        _configure(home)
        storage = blob_storage.storage_for_home(home)
        storage.put(target, (home / source).read_bytes())
        orphan = target.rsplit("/", 1)[0] + "/blob_" + "c" * 32
        storage.put(orphan, b"stale")
        with open_persistence_reader(home) as reader:
            assert reader.hosted_room_attachments.read(**read).data == b"hello"
            assert storage.exists(orphan)
        repo.prepare(placement="profile", now=120)
        assert not storage.exists(orphan)
        assert storage.exists(target) and (home / source).is_file()


def test_rollback_leaves_orphan_and_sweep_deletes_under_writer_fence(bucket, monkeypatch):
    from persistence.sqlite.gateway import hosted_room_attachments as backend

    hosted = make_hosted()
    with closing(hosted.backend):
        db = hosted.path("profile")
        _configure(db.parent)
        repo = hosted.store.hosted_room_attachments

        def refuse(_name):
            raise RuntimeError("row refused")

        with monkeypatch.context() as fault:
            fault.setattr(backend, "fold_catalog_text", refuse)
            with pytest.raises(RuntimeError, match="row refused"):
                _put(repo)
        (orphan,) = bucket.objects
        delete = bucket.delete_object

        def fenced(**kw):
            with closing(sqlite3.connect(db, timeout=0)) as competitor:
                with pytest.raises(sqlite3.OperationalError, match="locked"):
                    competitor.execute("BEGIN IMMEDIATE")
            delete(**kw)

        monkeypatch.setattr(bucket, "delete_object", fenced)
        assert not _put(repo)["idempotent"]
        assert orphan not in bucket.objects and len(bucket.objects) == 1


def test_custom_attachment_root_never_uses_s3(bucket, tmp_path, monkeypatch):
    hosted = make_hosted()
    with closing(hosted.backend):
        _configure(hosted.path("profile").parent)
        repo = hosted.store.hosted_room_attachments
        custom = tmp_path / "custom"
        monkeypatch.setattr(repo._files, "attachment_root", lambda placement: custom)
        read = _commit(repo, _put(repo))
        assert not bucket.calls
        (path,) = (custom / "blobs").iterdir()
        assert repo.read(**read).data == path.read_bytes() == b"hello"

import argparse
import os
import sqlite3
from pathlib import Path

import pytest


def test_gateway_command_recognizes_blob_migration():
    from hermes_cli.subcommands.gateway import build_gateway_parser

    parser = argparse.ArgumentParser()

    def noop(args):
        pass

    build_gateway_parser(parser.add_subparsers(), cmd_gateway=noop, cmd_proxy=noop, cmd_gateway_enroll=noop)
    args = parser.parse_args(["gateway", "migrate-blobs", "--dry-run"])
    assert args.gateway_command == "migrate-blobs"
    assert args.dry_run


def test_migration_dry_run_is_local_read_only(tmp_path, monkeypatch, capsys):
    from hermes_cli import gateway_blob_migration as migration

    home = tmp_path / "home"
    legacy = home / "uploads" / "web-0000000000000000-attachment.txt"
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(b"demo")
    monkeypatch.setattr(migration, "get_hermes_home", lambda: home)

    def no_client(home):
        raise AssertionError("dry run should not initialize the target")

    monkeypatch.setattr(migration, "storage_for_home", no_client)
    migration.cmd_migrate_blobs(argparse.Namespace(dry_run=True))
    assert "1 blob(s), 4 byte(s)" in capsys.readouterr().out
    assert legacy.read_bytes() == b"demo"


def test_migration_copies_only_known_blobs_and_is_idempotent(tmp_path):
    from blob_storage import Filesystem
    from hermes_cli.gateway_blob_migration import migrate_blobs

    source = tmp_path / "home"
    destination = Filesystem(tmp_path / "remote")
    image = "a1" * 32
    digest = "b2" * 32
    legacy_filename = "12:30.pdf" if os.name == "posix" else "1230.pdf"
    room_blob = "blob_" + "bb" * 16
    (source / "state.db").parent.mkdir(parents=True)
    with sqlite3.connect(source / "state.db") as connection:
        connection.execute("CREATE TABLE hosted_room_attachment_blobs(blob_id TEXT)")
        connection.execute("INSERT INTO hosted_room_attachment_blobs VALUES (?)", (room_blob,))
    keys = {
        f"hosted-room-attachments/blobs/{room_blob}": b"room attachment",
        "cache/images/dashboard_20261221_a1b2c3d4_paste.png": b"paste",
        "image_cache/dashboard_20261221_a1b2c3d4_paste.png": b"legacy paste",
        "images/pdf_p1_abcd.png": b"pdf page",
        "images/clip_abcd.png": b"clipboard image",
        "cache/images/upload_sample.png": b"file attach image",
        "assets/avatar.webp": b"profile avatar",
        "pets/teacup/pet.json": b"{\"spritesheetPath\": \"custom.WEBP\"}",
        "pets/teacup/custom.WEBP": b"pet sprite",
        "kanban/attachments/task-1/deliverable.pdf": b"default board",
        "kanban/boards/development/attachments/task-2/deliverable.pdf": b"named board",
        "kanban/boards/_archived/development-12345678-1/attachments/task-3/deliverable.pdf": b"archived board",
        f"seen_images/a1/{image}.img": b"\x89PNG\r\n\x1a\nimage",
        f"seen_images/a1/{image}.json": b"{}",
        "uploads/web-0000000000000000-a.txt": b"attached",
        "attachments/a.txt": b"attachment",
        f"cache/documents/native-inputs/{digest}/a.png": b"main",
        f"document_cache/native-inputs/{digest}/{legacy_filename}": b"legacy",
    }
    extra = {".env": b"excluded", "cache/documents/temporary.txt": b"excluded",
             "uploads/private.txt": b"excluded", "seen_images/ff/not-an-image.json": b"excluded",
             "kanban/boards/development/workspaces/repo/application.txt": b"excluded",
             "kanban/attachments/task-1/nested/arbitrary.txt": b"excluded", "assets/custom.png": b"excluded",
             "pets/.thumbs/teacup.png": b"excluded", "pets/teacup/spritesheet.png.part": b"excluded",
             "pets/teacup/unrelated/settings.json": b"excluded"}
    for key, data in (keys | extra).items():
        path = source / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    first = migrate_blobs(source, destination)
    assert (first.copied, first.existing) == (18, 0)
    second = migrate_blobs(source, destination)
    assert (second.copied, second.existing) == (0, 18)
    assert {entry.key for entry in destination.list().items} == {
        key.replace("document_cache/native-inputs/", "cache/documents/native-inputs/")
        .replace("hosted-room-attachments/blobs/", "hosted-room-attachments/blobs/profile/") for key in keys
    }
    for key, data in keys.items():
        assert Path(source, key).read_bytes() == data


def test_migration_refuses_a_conflict_even_if_it_has_the_same_size(tmp_path):
    from blob_storage import Filesystem
    from hermes_cli.gateway_blob_migration import migrate_blobs

    source = tmp_path / "home"
    destination = Filesystem(tmp_path / "remote")
    key = "attachments/example.txt"
    Filesystem(source).put(key, b"one")
    destination.put(key, b"two")
    with pytest.raises(ValueError, match="destination differs"):
        migrate_blobs(source, destination)
    with destination.get(key) as stored:
        assert stored.read() == b"two"

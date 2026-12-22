import os
from io import BytesIO

import pytest


def test_default_filesystem_uses_the_legacy_paths(tmp_path):
    from blob_storage import Filesystem, create_storage

    store = create_storage(tmp_path)
    assert isinstance(store, Filesystem)
    key = "seen_images/ab/abcdef.img"
    assert not store.exists(key)
    with pytest.raises(FileNotFoundError):
        store.get(key)
    store.put(key, BytesIO(b"media"), content_type="image/png")
    path = tmp_path / key
    assert path.read_bytes() == b"media"
    stat = store.stat(key)
    assert stat.size == 5
    assert stat.mtime == path.stat().st_mtime
    with store.get(key) as stream:
        assert stream.read() == b"media"
    store.delete(key)
    store.delete(key)
    assert not path.exists()


def test_unknown_driver(tmp_path):
    from blob_storage import create_storage

    with pytest.raises(ValueError, match="unknown storage driver: typo"):
        create_storage(tmp_path, {"driver": "typo"})


@pytest.mark.parametrize("key", ["", "../other", "a/../b", "a//b", "/root", "a/./b", "C:/root", "a\\..\\b", "a\0b"])
def test_keys_reject_traversal_and_aliases(tmp_path, key):
    from blob_storage import create_storage

    store = create_storage(tmp_path)
    for operation in (lambda: store.put(key, b"data"), lambda: store.get(key),
                      lambda: store.stat(key), lambda: store.delete(key)):
        with pytest.raises(ValueError, match="relative blob key"):
            operation()


@pytest.mark.skipif(os.name != "posix", reason="these are distinct Linux and macOS filenames")
@pytest.mark.parametrize("name", ["12:30.pdf", "version\\notes.txt", "notes.", "notes "])
def test_filesystem_keeps_legacy_posix_names(tmp_path, name):
    from blob_storage import create_storage

    store = create_storage(tmp_path)
    key = f"cache/documents/native-inputs/{name}"
    store.put(key, b"retained")
    assert (tmp_path / key).read_bytes() == b"retained"
    assert [entry.key for entry in store.list("cache/documents/native-inputs/").items] == [key]


def test_filesystem_does_not_follow_symlinks(tmp_path):
    from blob_storage import create_storage

    root = tmp_path / "home"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    existing = outside / "protected"
    existing.write_bytes(b"untouched")
    try:
        (root / "linked").symlink_to(outside, target_is_directory=True)
        (root / "file").symlink_to(existing)
    except OSError:
        pytest.skip("symlink creation unavailable")
    store = create_storage(root)
    for k in ("linked/protected", "file"):
        with pytest.raises(OSError):
            store.put(k, b"new")
        with pytest.raises(OSError):
            store.get(k)
    assert existing.read_bytes() == b"untouched"
    assert not store.list().items


def test_filesystem_prefix_pages_are_ordered(tmp_path):
    from blob_storage import create_storage

    store = create_storage(tmp_path)
    for key in ("uploads/web-c", "uploads/elsewhere", "uploads/web-b", "uploads/web-a"):
        store.put(key, b"media")
    first = store.list("uploads/web-", limit=2)
    second = store.list("uploads/web-", cursor=first.cursor, limit=2)
    assert [entry.key for entry in first.items] == ["uploads/web-a", "uploads/web-b"]
    assert [entry.key for entry in second.items] == ["uploads/web-c"]
    assert second.cursor is None


def test_filesystem_conditional_put_never_replaces_the_winner(tmp_path):
    from blob_storage import create_storage

    store = create_storage(tmp_path)
    key = "attachments/example.txt"
    store.put(key, b"original", if_absent=True)
    with pytest.raises(FileExistsError):
        store.put(key, b"replacement", if_absent=True)
    assert (tmp_path / key).read_bytes() == b"original"


def test_filesystem_range_validates_size_and_reads_only_available_bytes(tmp_path):
    from blob_storage import create_storage

    store = create_storage(tmp_path)
    store.put("sample", b"0123456789")
    assert store.get_range("sample", offset=7, length=20, size=10) == b"789"
    with pytest.raises(OSError, match="blob size changed"):
        store.get_range("sample", offset=7, length=1, size=11)
    with pytest.raises(ValueError, match="invalid blob range"):
        store.get_range("sample", offset=-1, length=5, size=10)

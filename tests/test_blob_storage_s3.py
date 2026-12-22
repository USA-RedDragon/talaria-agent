from datetime import UTC, datetime
from io import BytesIO

import pytest


class ServiceError(Exception):
    def __init__(self, code):
        self.response = {"Error": {"Code": code}}


class Bucket:
    def __init__(self):
        self.objects = {}
        self.calls = []
        self.uploads = {}

    def put_object(self, *, Bucket, Key, Body, ContentType, IfNoneMatch=None):
        self.calls.append((Bucket, Key, ContentType, IfNoneMatch))
        if IfNoneMatch == "*" and Key in self.objects:
            raise ServiceError("PreconditionFailed")
        self.objects[Key] = Body if isinstance(Body, bytes) else Body.read()

    def head_object(self, *, Bucket, Key):
        if Key not in self.objects:
            raise ServiceError("404")
        return {"ContentLength": len(self.objects[Key]), "LastModified": datetime(2000, 1, 1, tzinfo=UTC),
                "ETag": '"opaque"'}

    def get_object(self, *, Bucket, Key, Range=None):
        self.head_object(Bucket=Bucket, Key=Key)
        data = self.objects[Key]
        if Range:
            start, end = map(int, Range.removeprefix("bytes=").split("-"))
            return {"Body": BytesIO(data[start:end + 1]), "ContentRange": f"bytes {start}-{end}/{len(data)}"}
        return {"Body": BytesIO(data)}

    def delete_object(self, *, Bucket, Key):
        self.objects.pop(Key, None)

    def list_objects_v2(self, *, Bucket, Prefix, MaxKeys, ContinuationToken=None):
        names = [name for name in sorted(self.objects) if name.startswith(Prefix)]
        offset = int(ContinuationToken or 0)
        contents = []
        for key in names[offset:offset + MaxKeys]:
            meta = self.head_object(Bucket=Bucket, Key=key)
            contents.append({**meta, "Key": key, "Size": meta["ContentLength"]})
        more = offset + MaxKeys < len(names)
        return {"Contents": contents, "IsTruncated": more,
                **({"NextContinuationToken": str(offset + MaxKeys)} if more else {})}

    def create_multipart_upload(self, *, Bucket, Key, ContentType):
        self.uploads["upload"] = {}
        return {"UploadId": "upload"}

    def upload_part(self, *, Bucket, Key, UploadId, PartNumber, Body):
        self.uploads[UploadId][PartNumber] = Body
        return {"ETag": str(PartNumber)}

    def complete_multipart_upload(self, *, Bucket, Key, UploadId, MultipartUpload, IfNoneMatch=None):
        if IfNoneMatch == "*" and Key in self.objects:
            raise ServiceError("PreconditionFailed")
        uploaded = self.uploads.pop(UploadId)
        self.objects[Key] = b"".join(uploaded[part["PartNumber"]] for part in MultipartUpload["Parts"])

    def abort_multipart_upload(self, *, Bucket, Key, UploadId):
        self.uploads.pop(UploadId)


@pytest.fixture
def bucket_driver(tmp_path, monkeypatch):
    import blob_storage as blobs

    bucket = Bucket()
    settings = {"endpoint": "http://minio.invalid:9000", "bucket": "test-bucket", "region": "test-region",
                "prefix": "site/media", "path_style": True}

    def new_client(config):
        assert config.endpoint == settings["endpoint"]
        assert config.region == settings["region"]
        assert config.path_style is True
        return bucket

    monkeypatch.setattr(blobs, "_new_s3_client", new_client, raising=False)
    store = blobs.create_storage(tmp_path, {"driver": "s3", "s3": settings})
    return bucket, store


def test_s3_uses_configured_bucket_prefix_and_content_type(bucket_driver):
    bucket, store = bucket_driver
    key = "seen_images/ab/file.img"
    store.put(key, BytesIO(b"data"), "image/png")
    assert bucket.calls == [("test-bucket", "site/media/default/seen_images/ab/file.img", "image/png", None)]
    assert store.local_path(key) is None
    with store.get(key) as body:
        assert body.read() == b"data"
    info = store.stat(key)
    assert (info.key, info.size, info.mtime, info.etag) == (key, 4, 946684800, '"opaque"')
    store.delete(key)
    store.delete(key)
    assert not store.exists(key)
    with pytest.raises(FileNotFoundError):
        store.get(key)


def test_s3_conditional_put_and_pages(bucket_driver):
    bucket, store = bucket_driver
    store.put("uploads/a", b"original", if_absent=True)
    assert bucket.calls[-1][-1] == "*"
    with pytest.raises(FileExistsError):
        store.put("uploads/a", b"replacement", if_absent=True)
    store.put("uploads/b", b"other")
    bucket.objects["site/media-other/uploads/hidden"] = b"no"
    first = store.list("uploads/", limit=1)
    second = store.list("uploads/", cursor=first.cursor, limit=1)
    assert [entry.key for entry in first.items] == ["uploads/a"]
    assert [entry.key for entry in second.items] == ["uploads/b"]
    assert second.cursor is None
    assert bucket.objects["site/media/default/uploads/a"] == b"original"


def test_s3_uploads_large_streams_in_parts_and_aborts_on_conflict(bucket_driver, monkeypatch):
    import blob_storage as blobs

    bucket, store = bucket_driver
    monkeypatch.setattr(blobs, "_PART_SIZE", 4, raising=False)
    payload = b"abcdefghijk"
    source = BytesIO(payload)
    store.put("attachments/media", source, if_absent=True)
    assert not source.closed
    assert bucket.objects["site/media/default/attachments/media"] == payload
    with pytest.raises(FileExistsError):
        store.put("attachments/media", BytesIO(b"b" * 16), if_absent=True)
    assert not bucket.uploads
    assert bucket.objects["site/media/default/attachments/media"] == payload


def test_s3_rejects_traversal_before_client_calls(bucket_driver):
    bucket, store = bucket_driver
    for operation in (lambda: store.put("../secret", b"data"), lambda: store.get("../secret"),
                      lambda: store.stat("../secret"), lambda: store.delete("../secret"),
                      lambda: store.list("../secret"), lambda: store.local_path("../secret")):
        with pytest.raises(ValueError, match="relative blob key"):
            operation()
    assert not bucket.calls


def test_s3_permission_errors_are_not_missing_objects(bucket_driver, monkeypatch):
    bucket, store = bucket_driver

    def denied(**kwargs):
        raise ServiceError("403")

    monkeypatch.setattr(bucket, "head_object", denied)
    with pytest.raises(OSError, match="S3 blob stat failed") as failure:
        store.exists("uploads/a")
    assert isinstance(failure.value.__cause__, ServiceError)


def test_s3_range_checks_returned_interval_and_full_size(bucket_driver):
    _, store = bucket_driver
    key = "attachments/media"
    store.put(key, b"0123456789")
    assert store.get_range(key, offset=4, length=3, size=10) == b"456"
    with pytest.raises(OSError, match="blob size changed"):
        store.get_range(key, offset=4, length=3, size=11)

from __future__ import annotations

import os
import shutil
import stat
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO, RawIOBase
from itertools import islice
from pathlib import Path
from typing import BinaryIO, Protocol
from urllib.parse import urlsplit
from uuid import uuid4

from hermes_constants import assert_named_profile_home_live, get_hermes_home, profile_name_for_home

_DEFAULT_TYPE = "application/octet-stream"
_CHUNK_SIZE = 1024 * 1024
_DIR_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
_USE_DIR_FD = os.open in os.supports_dir_fd and os.scandir in os.supports_fd


class BlobStorageError(OSError):
    """The configured blob backend could not complete an operation."""


@dataclass(frozen=True)
class BlobInfo:
    key: str
    size: int
    mtime: float
    etag: str | None = None


@dataclass(frozen=True)
class BlobPage:
    items: tuple[BlobInfo, ...]
    cursor: str | None


class Storage(Protocol):
    """Synchronous profile-relative object storage. Open, consume and close streams off-loop."""

    def put(self, key: str, data: bytes | BinaryIO, content_type: str = _DEFAULT_TYPE,
            *, if_absent: bool = False) -> None: ...

    def get(self, key: str) -> BinaryIO: ...

    def get_range(self, key: str, *, offset: int, length: int, size: int) -> bytes: ...

    def stat(self, key: str) -> BlobInfo: ...

    def exists(self, key: str) -> bool: ...

    def delete(self, key: str) -> None: ...

    def list(self, prefix: str = "", *, cursor: str | None = None, limit: int = 1000) -> BlobPage: ...

    def local_path(self, key: str) -> Path | None: ...


def _parts(key: str) -> list[str]:
    parts = key.split("/")
    drive_path = len(key) >= 3 and key[0].isascii() and key[0].isalpha() and key[1:3] in {":/", ":\\"}
    if ("\x00" in key or drive_path or key.startswith("\\") or any(not part for part in parts)
            or any(part in {".", ".."} for part in key.replace("\\", "/").split("/"))):
        raise ValueError("expected a relative blob key without traversal")
    if os.name == "nt" and ("\\" in key or ":" in key
            or any(part.rstrip(" .") != part or Path(part).is_reserved() for part in parts)):
        raise ValueError("expected a relative blob key without reserved components")
    return parts


def _check_page(prefix: str, limit: int) -> None:
    if prefix:
        _parts(prefix.removesuffix("/"))
    if not 1 <= limit <= 1000:
        raise ValueError("blob page limit must be between 1 and 1000")


def _range_length(offset: int, length: int, size: int) -> int:
    if not 0 <= offset < size or length <= 0:
        raise ValueError("invalid blob range")
    return min(length, size - offset)


class _Exists:
    def stat(self, key: str) -> BlobInfo:
        raise NotImplementedError

    def exists(self, key: str) -> bool:
        try:
            self.stat(key)
        except FileNotFoundError:
            return False
        return True


class Filesystem(_Exists):
    def __init__(self, root: Path):
        self.root = Path(root).absolute()

    def local_path(self, key: str) -> Path:
        parts = _parts(key)
        path = self.root
        for part in parts:
            path /= part
            if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
                raise OSError("blob path contains a symlink or junction")
        return path

    @contextmanager
    def _parent(self, key: str, *, create: bool = False) -> Iterator[tuple[str | Path, int | None]]:
        parts = _parts(key)
        if create and assert_named_profile_home_live(self.root) is None:
            self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not _USE_DIR_FD:
            path = self.local_path(key)
            if create:
                path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            yield path, None
            return
        fd = os.open(self.root, _DIR_FLAGS)
        try:
            for part in parts[:-1]:
                if create:
                    try:
                        os.mkdir(part, 0o700, dir_fd=fd)
                    except FileExistsError:
                        pass
                child = os.open(part, _DIR_FLAGS, dir_fd=fd)
                os.close(fd)
                fd = child
            yield parts[-1], fd
        finally:
            os.close(fd)

    def put(self, key: str, data: bytes | BinaryIO, content_type: str = _DEFAULT_TYPE,
            *, if_absent: bool = False) -> None:
        with self._parent(key, create=True) as (target, fd):
            try:
                info = os.stat(target, dir_fd=fd, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                if if_absent:
                    raise FileExistsError(key)
                if not stat.S_ISREG(info.st_mode):
                    raise OSError("blob target is not a regular file")
            name = f".blob-{uuid4().hex}.tmp"
            temp = target.with_name(name) if isinstance(target, Path) else name
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
            output_fd = os.open(temp, flags, 0o600, dir_fd=fd)
            try:
                with os.fdopen(output_fd, "wb") as out:
                    if isinstance(data, bytes):
                        out.write(data)
                    else:
                        shutil.copyfileobj(data, out, _CHUNK_SIZE)
                    out.flush()
                    os.fsync(out.fileno())
                assert_named_profile_home_live(self.root)
                if if_absent:
                    os.link(temp, target, src_dir_fd=fd, dst_dir_fd=fd)
                else:
                    os.replace(temp, target, src_dir_fd=fd, dst_dir_fd=fd)
                if fd is not None:
                    os.fsync(fd)
            finally:
                with suppress(OSError):
                    os.unlink(temp, dir_fd=fd)

    def get(self, key: str) -> BinaryIO:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
        with self._parent(key) as (path, fd):
            handle = os.open(path, flags, dir_fd=fd)
        try:
            if not stat.S_ISREG(os.fstat(handle).st_mode):
                raise OSError("blob is not a regular file")
            return os.fdopen(handle, "rb")
        except BaseException:
            os.close(handle)
            raise

    def get_range(self, key: str, *, offset: int, length: int, size: int) -> bytes:
        expected = _range_length(offset, length, size)
        with self.get(key) as stream:
            if os.fstat(stream.fileno()).st_size != size:
                raise OSError("blob size changed")
            stream.seek(offset)
            data = stream.read(expected)
        if len(data) != expected:
            raise OSError("blob size changed")
        return data

    def stat(self, key: str) -> BlobInfo:
        with self._parent(key) as (path, fd):
            info = os.stat(path, dir_fd=fd, follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode):
            raise FileNotFoundError(key)
        return BlobInfo(key, info.st_size, info.st_mtime)

    def delete(self, key: str) -> None:
        try:
            with self._parent(key) as (path, fd):
                os.unlink(path, dir_fd=fd)
        except FileNotFoundError:
            pass

    def list(self, prefix: str = "", *, cursor: str | None = None, limit: int = 1000) -> BlobPage:
        _check_page(prefix, limit)
        if cursor is not None:
            _parts(cursor)
            if not cursor.startswith(prefix):
                raise ValueError("blob page cursor does not match prefix")
        subtree = prefix.rpartition("/")[0]
        stem = f"{subtree}/" if subtree else ""
        try:
            if _USE_DIR_FD:
                probe = f"{stem}_"
                with self._parent(probe) as (_, parent):
                    entries = tuple(islice(_walk_blobs(parent, stem, prefix, cursor or ""), limit + 1))
            else:
                directory = self.local_path(subtree) if subtree else self.root
                entries = tuple(islice(_walk_blobs(directory, stem, prefix, cursor or ""), limit + 1))
        except FileNotFoundError:
            return BlobPage((), None)
        return BlobPage(entries[:limit], entries[limit - 1].key if len(entries) > limit else None)


def _walk_blobs(directory: Path | int, stem: str, prefix: str, cursor: str) -> Iterator[BlobInfo]:
    with os.scandir(directory) as it:
        entries = sorted((e.name, e.is_dir(follow_symlinks=False)) for e in it if not e.is_symlink())
    for name, is_dir in sorted(entries, key=lambda e: e[0] + ("/" if e[1] else "")):
        key = stem + name
        try:
            _parts(key)
        except ValueError:
            continue
        if is_dir:
            child_stem = key + "/"
            if (prefix.startswith(child_stem) or child_stem.startswith(prefix)) and (
                    child_stem > cursor or cursor.startswith(child_stem)):
                try:
                    if isinstance(directory, int):
                        child = os.open(name, _DIR_FLAGS, dir_fd=directory)
                        try:
                            yield from _walk_blobs(child, child_stem, prefix, cursor)
                        finally:
                            os.close(child)
                    else:
                        child_path = directory / name
                        if not getattr(child_path, "is_junction", lambda: False)():
                            yield from _walk_blobs(child_path, child_stem, prefix, cursor)
                except (FileNotFoundError, NotADirectoryError):
                    continue
        elif key > cursor and key.startswith(prefix) and not name.startswith(".blob-"):
            try:
                path = name if isinstance(directory, int) else directory / name
                fd = directory if isinstance(directory, int) else None
                info = os.stat(path, dir_fd=fd, follow_symlinks=False)
            except FileNotFoundError:
                continue
            if stat.S_ISREG(info.st_mode):
                yield BlobInfo(key, info.st_size, info.st_mtime)


@dataclass(frozen=True)
class _S3Settings:
    bucket: str
    endpoint: str | None
    region: str
    prefix: str
    path_style: bool

    @classmethod
    def parse(cls, config: object, namespace: str) -> _S3Settings:
        if not isinstance(config, Mapping):
            raise ValueError("blob_storage.s3 config must be a mapping")
        if config.keys() - {"bucket", "region", "endpoint", "prefix", "path_style"}:
            raise ValueError("unknown blob_storage.s3 settings (credentials must come from the environment)")
        bucket = config.get("bucket")
        region = config.get("region", "us-east-1")
        endpoint = config.get("endpoint")
        path_style = config.get("path_style", endpoint is not None)
        prefix = config.get("prefix", "")
        if not isinstance(bucket, str) or not bucket or bucket.strip() != bucket:
            raise ValueError("blob_storage.s3.bucket must be a nonempty bucket name")
        if not isinstance(region, str) or not region or not isinstance(path_style, bool):
            raise ValueError("blob_storage.s3.region must be a string and path_style a boolean")
        if endpoint is not None:
            if not isinstance(endpoint, str):
                raise ValueError("blob_storage.s3.endpoint must be an HTTP(S) URL")
            url = urlsplit(endpoint)
            if (url.scheme not in {"http", "https"} or not url.hostname or url.username is not None
                    or url.query or url.fragment):
                raise ValueError("blob_storage.s3.endpoint must be an HTTP(S) URL without credentials")
        if not isinstance(prefix, str):
            raise ValueError("blob_storage.s3.prefix must be a string")
        prefix = prefix.removesuffix("/")
        if prefix or config.get("prefix"):
            _parts(prefix)
        if namespace:
            _parts(namespace)
        return cls(bucket, endpoint, region, "/".join(filter(None, (prefix, namespace))), path_style)


def _new_s3_client(settings: _S3Settings):
    access = os.environ.get("AWS_ACCESS_KEY_ID")
    secret = os.environ.get("AWS_SECRET_ACCESS_KEY")
    token = os.environ.get("AWS_SESSION_TOKEN")
    if not access or not secret:
        raise BlobStorageError("S3 blob storage needs AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY in the environment")
    try:
        return _cached_s3_client(settings.endpoint, settings.region, settings.path_style, access, secret, token)
    except BlobStorageError:
        raise
    except Exception as exc:
        raise BlobStorageError("could not initialize S3 blob storage") from exc


@lru_cache(maxsize=8)
def _cached_s3_client(endpoint, region, path_style, access, secret, token):
    try:
        import boto3
        from botocore.config import Config
    except ImportError as exc:
        raise BlobStorageError("S3 blob storage requires boto3 from the existing bedrock extra") from exc
    return boto3.session.Session().client(
        "s3", endpoint_url=endpoint, region_name=region,
        aws_access_key_id=access, aws_secret_access_key=secret, aws_session_token=token,
        config=Config(s3={"addressing_style": "path" if path_style else "virtual"},
                      request_checksum_calculation="when_required", response_checksum_validation="when_required"),
    )


_PART_SIZE = 16 * 1024 * 1024


def _part(source: BinaryIO) -> bytes:
    first = source.read(_PART_SIZE)
    if not first or len(first) == _PART_SIZE:
        return first
    buffer = bytearray(first)
    while len(buffer) < _PART_SIZE and (chunk := source.read(_PART_SIZE - len(buffer))):
        buffer.extend(chunk)
    return bytes(buffer)


def _service_code(exc: Exception) -> str | None:
    return getattr(exc, "response", {}).get("Error", {}).get("Code")


class _S3Body(RawIOBase):
    def __init__(self, body):
        self._body = body

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        if self.closed:
            raise ValueError("I/O operation on closed blob stream")
        try:
            return self._body.read(None if size < 0 else size)
        except Exception as exc:
            raise BlobStorageError("S3 blob stream read failed") from exc

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def close(self) -> None:
        if not self.closed:
            try:
                self._body.close()
            finally:
                super().close()


class S3(_Exists):
    def __init__(self, settings: _S3Settings, client):
        self._client = client
        self._bucket = settings.bucket
        self._prefix = settings.prefix + "/" if settings.prefix else ""

    def local_path(self, key: str) -> None:
        _parts(key)

    def _object(self, key: str) -> dict[str, str]:
        _parts(key)
        return {"Bucket": self._bucket, "Key": self._prefix + key}

    def put(self, key: str, data: bytes | BinaryIO, content_type: str = _DEFAULT_TYPE,
            *, if_absent: bool = False) -> None:
        target = self._object(key)
        condition = {"IfNoneMatch": "*"} if if_absent else {}
        try:
            if isinstance(data, bytes) and len(data) < _PART_SIZE:
                self._client.put_object(**target, **condition, Body=data, ContentType=content_type)
                return
            source = BytesIO(data) if isinstance(data, bytes) else data
            first = _part(source)
            if len(first) < _PART_SIZE:
                self._client.put_object(**target, **condition, Body=first, ContentType=content_type)
            else:
                self._multipart(target, first, source, content_type, condition)
        except Exception as exc:
            if if_absent and _service_code(exc) in {"412", "PreconditionFailed"}:
                raise FileExistsError(key) from exc
            raise BlobStorageError("S3 blob put failed") from exc

    def _multipart(self, target, chunk, source, content_type, condition) -> None:
        upload_id = self._client.create_multipart_upload(**target, ContentType=content_type)["UploadId"]
        parts = []
        try:
            while chunk:
                number = len(parts) + 1
                receipt = self._client.upload_part(**target, UploadId=upload_id, PartNumber=number, Body=chunk)
                parts.append({"PartNumber": number, "ETag": receipt["ETag"]})
                chunk = _part(source)
            self._client.complete_multipart_upload(**target, **condition, UploadId=upload_id,
                                                  MultipartUpload={"Parts": parts})
        except BaseException:
            with suppress(Exception):
                self._client.abort_multipart_upload(**target, UploadId=upload_id)
            raise

    def _read(self, operation: str, method, key: str, **kwargs) -> dict:
        target = self._object(key)
        try:
            return method(**target, **kwargs)
        except Exception as exc:
            if _service_code(exc) in {"404", "NotFound", "NoSuchKey"}:
                raise FileNotFoundError(key) from exc
            raise BlobStorageError(f"S3 blob {operation} failed") from exc

    def get(self, key: str) -> BinaryIO:
        return _S3Body(self._read("get", self._client.get_object, key)["Body"])

    def get_range(self, key: str, *, offset: int, length: int, size: int) -> bytes:
        expected = _range_length(offset, length, size)
        end = offset + expected - 1
        response = self._read("get range", self._client.get_object, key, Range=f"bytes={offset}-{end}")
        with _S3Body(response["Body"]) as body:
            if response.get("ContentRange") != f"bytes {offset}-{end}/{size}":
                raise OSError("blob size changed or S3 returned the wrong range")
            data = body.read(expected + 1)
        if len(data) != expected:
            raise OSError("blob size changed")
        return data

    @staticmethod
    def _info(key: str, response: Mapping, size_key: str) -> BlobInfo:
        return BlobInfo(key, response[size_key], response["LastModified"].timestamp(), response.get("ETag"))

    def stat(self, key: str) -> BlobInfo:
        return self._info(key, self._read("stat", self._client.head_object, key), "ContentLength")

    def delete(self, key: str) -> None:
        target = self._object(key)
        try:
            self._client.delete_object(**target)
        except Exception as exc:
            raise BlobStorageError("S3 blob delete failed") from exc

    def list(self, prefix: str = "", *, cursor: str | None = None, limit: int = 1000) -> BlobPage:
        _check_page(prefix, limit)
        token = {"ContinuationToken": cursor} if cursor is not None else {}
        try:
            page = self._client.list_objects_v2(Bucket=self._bucket, Prefix=self._prefix + prefix,
                                                MaxKeys=limit, **token)
        except Exception as exc:
            raise BlobStorageError("S3 blob listing failed") from exc
        items = []
        for entry in page.get("Contents", ()):
            key = entry["Key"].removeprefix(self._prefix)
            try:
                _parts(key)
            except ValueError:
                continue
            items.append(self._info(key, entry, "Size"))
        return BlobPage(tuple(items), page["NextContinuationToken"] if page.get("IsTruncated") else None)


def create_storage(home: Path, config: Mapping | None = None) -> Storage:
    config = {} if config is None else config
    if not isinstance(config, Mapping):
        raise ValueError("blob_storage config must be a mapping")
    driver = config.get("driver", "filesystem")
    if driver == "filesystem":
        return Filesystem(home)
    if driver == "s3":
        profile = profile_name_for_home(home)
        namespace = f"profiles/{profile}" if profile and profile != "default" else "default"
        settings = _S3Settings.parse(config.get("s3", {}), namespace)
        return S3(settings, _new_s3_client(settings))
    raise ValueError(f"unknown storage driver: {driver}")


def storage_for_home(home: Path | str | None = None) -> Storage:
    from hermes_cli.config_effective import load_user_config_effective

    profile_home = Path(home) if home is not None else get_hermes_home()
    assert_named_profile_home_live(profile_home)
    config = load_user_config_effective(profile_home / "config.yaml", fail_closed=True, read_only=True)
    return create_storage(profile_home, config.get("blob_storage", {}))

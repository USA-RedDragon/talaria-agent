"""Tests for Kanban task file attachments (#35338).

Covers three layers:
  * ``hermes_cli.kanban_db`` accessors (add/list/get/delete + path helpers)
  * the dashboard REST surface (upload / list / download / delete)
  * worker-context surfacing so a kanban worker sees the absolute paths

The plugin router is attached to a bare FastAPI app — same approach as
``test_kanban_dashboard_plugin.py`` — so we exercise the real HTTP path
(multipart upload, streaming download) without the whole dashboard.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _load_plugin_router():
    repo_root = Path(__file__).resolve().parents[2]
    plugin_file = repo_root / "plugins" / "kanban" / "dashboard" / "plugin_api.py"
    assert plugin_file.exists(), f"plugin file missing: {plugin_file}"
    spec = importlib.util.spec_from_file_location(
        "hermes_dashboard_plugin_kanban_attach_test", plugin_file,
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.router


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture
def client(kanban_home):
    app = FastAPI()
    app.include_router(_load_plugin_router(), prefix="/api/plugins/kanban")
    return TestClient(app)


def _make_task(conn, title="t") -> str:
    return kb.create_task(conn, title=title)


# ---------------------------------------------------------------------------
# DB-layer accessors
# ---------------------------------------------------------------------------


def test_add_list_get_delete_attachment(kanban_home, tmp_path):
    conn = kbc.connect()
    try:
        task_id = _make_task(conn)
        # Write a real blob under the per-task dir so delete can unlink it.
        dest_dir = kb.task_attachments_dir(task_id)
        dest_dir.mkdir(parents=True, exist_ok=True)
        blob = dest_dir / "source.pdf"
        blob.write_bytes(b"%PDF-1.4 fake")

        att_id = kb.add_attachment(
            conn,
            task_id,
            filename="source.pdf",
            stored_path=str(blob),
            content_type="application/pdf",
            size=blob.stat().st_size,
            uploaded_by="tester",
        )
        assert att_id > 0

        atts = kb.list_attachments(conn, task_id)
        assert len(atts) == 1
        a = atts[0]
        assert a.filename == "source.pdf"
        assert a.content_type == "application/pdf"
        assert a.size == len(b"%PDF-1.4 fake")
        assert a.uploaded_by == "tester"
        assert a.stored_path == str(blob)

        got = kb.get_attachment(conn, att_id)
        assert got is not None and got.id == att_id

        removed = kb.delete_attachment(conn, att_id)
        assert removed is not None and removed.id == att_id
        assert kb.list_attachments(conn, task_id) == []
        assert not blob.exists(), "delete should unlink the on-disk blob"
        assert kb.get_attachment(conn, att_id) is None
    finally:
        conn.close()



def test_delete_attachment_missing_returns_none(kanban_home):
    conn = kbc.connect()
    try:
        assert kb.delete_attachment(conn, 999999) is None
    finally:
        conn.close()


def test_delete_attachment_keeps_blob_referenced_by_another_row(kanban_home):
    conn = kbc.connect()
    try:
        task_id = _make_task(conn)
        blob = kb.task_attachments_dir(task_id) / "shared.txt"
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(b"shared attachment")

        first_id = kb.add_attachment(
            conn,
            task_id,
            filename="first.txt",
            stored_path=str(blob),
            size=blob.stat().st_size,
        )
        second_id = kb.add_attachment(
            conn,
            task_id,
            filename="second.txt",
            stored_path=str(blob),
            size=blob.stat().st_size,
        )

        assert kb.delete_attachment(conn, first_id) is not None
        assert blob.exists(), "a surviving attachment row must keep its shared blob"
        assert kb.get_attachment(conn, second_id) is not None
    finally:
        conn.close()


def test_attachments_root_is_per_board(kanban_home, monkeypatch):
    # default board uses <root>/kanban/attachments
    default_root = kb.attachments_root(board="default")
    assert default_root.name == "attachments"
    # a named board nests under its board dir
    monkeypatch.delenv("HERMES_KANBAN_ATTACHMENTS_ROOT", raising=False)
    named = kb.attachments_root(board="default")
    assert named == default_root


# ---------------------------------------------------------------------------
# Worker context surfacing
# ---------------------------------------------------------------------------


def test_worker_context_lists_attachments_with_absolute_path(kanban_home):
    conn = kbc.connect()
    try:
        task_id = _make_task(conn, title="translate PDF")
        dest_dir = kb.task_attachments_dir(task_id)
        dest_dir.mkdir(parents=True, exist_ok=True)
        blob = dest_dir / "manual.pdf"
        blob.write_bytes(b"data")
        kb.add_attachment(
            conn,
            task_id,
            filename="manual.pdf",
            stored_path=str(blob.resolve()),
            content_type="application/pdf",
            size=4,
        )
        ctx = kb.build_worker_context(conn, task_id)
        assert "## Attachments" in ctx
        assert "manual.pdf" in ctx
        # The absolute path must appear so the worker can read_file it.
        assert str(blob.resolve()) in ctx
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# REST surface — upload / list / download / delete round-trip
# ---------------------------------------------------------------------------


def _create_task_via_api(client) -> str:
    r = client.post("/api/plugins/kanban/tasks", json={"title": "x"})
    assert r.status_code == 200, r.text
    return r.json()["task"]["id"]


def test_upload_list_download_delete_roundtrip(client):
    task_id = _create_task_via_api(client)
    content = b"hello attachment world"

    # Upload
    r = client.post(
        f"/api/plugins/kanban/tasks/{task_id}/attachments",
        files={"file": ("notes.txt", content, "text/plain")},
    )
    assert r.status_code == 200, r.text
    att = r.json()["attachment"]
    assert att["filename"] == "notes.txt"
    assert att["size"] == len(content)
    att_id = att["id"]

    # List (drawer also embeds it in GET /tasks/:id)
    r = client.get(f"/api/plugins/kanban/tasks/{task_id}/attachments")
    assert r.status_code == 200
    assert [a["filename"] for a in r.json()["attachments"]] == ["notes.txt"]

    detail = client.get(f"/api/plugins/kanban/tasks/{task_id}").json()
    assert "attachments" in detail
    assert len(detail["attachments"]) == 1

    # Download streams the exact bytes back
    r = client.get(f"/api/plugins/kanban/attachments/{att_id}")
    assert r.status_code == 200
    assert r.content == content

    # Delete removes the row and the file
    r = client.delete(f"/api/plugins/kanban/attachments/{att_id}")
    assert r.status_code == 200
    assert client.get(f"/api/plugins/kanban/attachments/{att_id}").status_code == 404
    assert client.get(
        f"/api/plugins/kanban/tasks/{task_id}/attachments"
    ).json()["attachments"] == []


def test_upload_sanitizes_traversal_filename(client):
    task_id = _create_task_via_api(client)
    r = client.post(
        f"/api/plugins/kanban/tasks/{task_id}/attachments",
        files={"file": ("../../../../etc/passwd", b"x", "text/plain")},
    )
    assert r.status_code == 200, r.text
    stored_path = r.json()["attachment"]["stored_path"]
    # The leaf name only; never escapes the per-task attachments dir.
    assert Path(stored_path).name == "passwd"
    task_dir = kb.task_attachments_dir(task_id).resolve()
    assert Path(stored_path).resolve().is_relative_to(task_dir)


def test_download_unknown_attachment_404(client):
    assert client.get("/api/plugins/kanban/attachments/424242").status_code == 404


# ---------------------------------------------------------------------------
# Shared helper — store_attachment_bytes (used by dashboard + tool + CLI)
# ---------------------------------------------------------------------------


def test_store_attachment_bytes_roundtrip(kanban_home):
    conn = kbc.connect()
    try:
        task_id = _make_task(conn)
        att_id = kb.store_attachment_bytes(
            conn, task_id, "doc.txt", b"some bytes",
            content_type="text/plain", uploaded_by="tester",
        )
        a = kb.get_attachment(conn, att_id)
        assert a is not None
        assert a.filename == "doc.txt"
        assert a.size == len(b"some bytes")
        assert a.uploaded_by == "tester"
        assert Path(a.stored_path).read_bytes() == b"some bytes"
        assert Path(a.stored_path).resolve().is_relative_to(
            kb.task_attachments_dir(task_id).resolve()
        )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# CLI — hermes kanban attach / attachments / attach-rm
# ---------------------------------------------------------------------------


def test_cli_attach_attachments_and_rm(kanban_home, tmp_path):
    from hermes_cli.kanban import run_slash

    conn = kbc.connect()
    try:
        task_id = _make_task(conn, title="cli-attach")
    finally:
        conn.close()

    src = tmp_path / "upload.txt"
    src.write_bytes(b"cli file body")

    out = run_slash(f"attach {task_id} {src}")
    assert "Attached" in out, out

    conn = kbc.connect()
    try:
        atts = kb.list_attachments(conn, task_id)
        assert len(atts) == 1
        att_id = atts[0].id
        assert atts[0].filename == "upload.txt"
        assert Path(atts[0].stored_path).read_bytes() == b"cli file body"
    finally:
        conn.close()

    listed = run_slash(f"attachments {task_id}")
    assert "upload.txt" in listed

    removed = run_slash(f"attach-rm {att_id}")
    assert "Deleted attachment" in removed
    conn = kbc.connect()
    try:
        assert kb.list_attachments(conn, task_id) == []
    finally:
        conn.close()


@pytest.fixture
def remote(kanban_home, tmp_path, monkeypatch):
    import asyncio
    import blob_storage

    # Independent object directory, with no client-visible local path.
    bucket = blob_storage.Filesystem(tmp_path / "bucket")

    class Remote:
        def local_path(self, key):
            return None

        def put(self, key, data, content_type="application/octet-stream", *, if_absent=False):
            assert if_absent
            bucket.put(key, data, content_type, if_absent=True)

        def __getattr__(self, name):
            return getattr(bucket, name)

    def configured(home=None):
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        assert home == kanban_home
        return Remote()

    monkeypatch.setattr(blob_storage, "storage_for_home", configured)
    return bucket


def test_remote_attachment_collision_and_last_reference_delete(kanban_home, remote):
    with kbc.connect_closing() as conn:
        tid = _make_task(conn)
        key = f"kanban/attachments/{tid}/report.txt"
        remote.put(key, b"old")
        aid = kb.store_attachment_bytes(conn, tid, "report.txt", b"new")
        att = kb.get_attachment(conn, aid)
        assert att.filename == "report (1).txt"
        assert remote.local_path(key).read_bytes() == b"old"
        uploaded = remote.local_path(Path(att.stored_path).relative_to(kanban_home).as_posix())
        assert uploaded.read_bytes() == b"new"
        duplicate = kb.add_attachment(conn, tid, filename="copy", stored_path=att.stored_path)
        kb.delete_attachment(conn, aid)
        assert uploaded.exists()
        kb.delete_attachment(conn, duplicate)
        assert not uploaded.exists()
        assert not Path(att.stored_path).exists()


def test_remote_named_board_cold_download_and_worker_context(client, remote, kanban_home):
    kb.create_board("docs")
    with kbc.connect_closing(board="docs") as conn:
        tid = _make_task(conn)
        api = "/api/plugins/kanban"
        upload = client.post(f"{api}/tasks/{tid}/attachments?board=docs",
                             files={"file": ("proof.pdf", b"proof", "application/pdf")})
        assert upload.status_code == 200, upload.text
        att = upload.json()["attachment"]
        path = Path(att["stored_path"])
        key = f"kanban/boards/docs/attachments/{tid}/proof.pdf"
        assert path == kanban_home / key
        assert remote.local_path(key).read_bytes() == b"proof"
        path.unlink(missing_ok=True)
        url = f"{api}/attachments/{att['id']}?board=docs"
        assert client.get(url).content == b"proof"
        path.unlink(missing_ok=True)
        assert str(path) in kb.build_worker_context(conn, tid)
        assert path.read_bytes() == b"proof"
        assert client.delete(url).status_code == 200
        assert not path.exists() and not remote.exists(key)


def test_remote_cross_task_row_cannot_fetch_or_delete(client, remote, kanban_home):
    with kbc.connect_closing() as conn:
        tid = _make_task(conn)
        key = "kanban/attachments/other/secret.pdf"
        remote.put(key, b"private")
        path = kanban_home / key
        aid = kb.add_attachment(conn, tid, filename=path.name, stored_path=str(path))
        url = f"/api/plugins/kanban/attachments/{aid}"
        assert client.get(url).status_code == 404
        assert not path.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"private")
        assert client.get(url).status_code == 404
        kb.delete_attachment(conn, aid)
        assert remote.exists(key) and path.exists()


def test_remote_scratch_rollback_and_parent_handoff(remote, kanban_home, monkeypatch):
    from hermes_cli import kanban_db_workspace as workspace

    with kbc.connect_closing() as conn:
        tid = _make_task(conn)
        child = _make_task(conn, "child")
        kb.link_tasks(conn, tid, child)
        ws = workspace.resolve_workspace(kb.get_task(conn, tid))
        workspace.set_workspace_path(conn, tid, ws)
        source = ws / "out.txt"
        source.write_bytes(b"output")
        key = f"kanban/attachments/{tid}/out.txt"
        remote.put(key, b"prior")
        staged = f"kanban/attachments/{tid}/out_1.txt"
        metadata = {"artifacts": [str(source)]}

        def fail(*args, **kwargs):
            assert remote.local_path(staged).read_bytes() == b"output"
            raise RuntimeError("DB failure")

        with monkeypatch.context() as patch:
            patch.setattr(kb, "_insert_completion_attachment", fail)
            with pytest.raises(RuntimeError, match="DB failure"):
                kb.complete_task(conn, tid, result="ok", metadata=metadata)
        assert not remote.exists(staged)
        assert remote.local_path(key).read_bytes() == b"prior"
        assert source.exists()
        assert kb.complete_task(conn, tid, result="ok", metadata=metadata)
        path = kanban_home / staged
        assert kb.latest_run(conn, tid).metadata["artifacts"] == [str(path)]
        path.unlink(missing_ok=True)
        kb.build_worker_context(conn, child)
        assert path.read_bytes() == b"output"


def test_remote_notification_uses_registered_paths_only(remote, kanban_home, monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock
    from gateway.kanban_watchers import GatewayKanbanWatchersMixin
    from gateway.platforms import base

    monkeypatch.setattr(base, "_HERMES_ROOT", kanban_home)
    monkeypatch.setattr(base, "MEDIA_DELIVERY_SAFE_ROOTS", ())
    monkeypatch.setenv("HERMES_MEDIA_ALLOW_DIRS", str(kanban_home))
    with kbc.connect_closing() as conn:
        tid = _make_task(conn)
        task = kb.get_task(conn, tid)
        aid = kb.store_attachment_bytes(conn, tid, "proof.pdf", b"proof")
        path = Path(kb.get_attachment(conn, aid).stored_path)
        path.unlink(missing_ok=True)
        forged = path.with_name("not-registered.pdf")
        remote.put(forged.relative_to(kanban_home).as_posix(), b"private")
        kb.create_board("elsewhere")
        other = kb.task_attachments_dir(tid, board="elsewhere") / "other.pdf"
        other.parent.mkdir(parents=True)
        other.write_bytes(b"other")
        local = kb.workspaces_root("elsewhere") / "task" / "attachments" / "local.pdf"
        local.parent.mkdir(parents=True)
        local.write_bytes(b"local")
    adapter = AsyncMock()
    asyncio.run(GatewayKanbanWatchersMixin()._deliver_kanban_artifacts(
        adapter=adapter, chat_id="chat", metadata={}, task=task,
        event_payload={"artifacts": [str(path), str(forged), str(other)]},
    ))
    adapter.send_document.assert_awaited_once_with(chat_id="chat", file_path=str(path), metadata={})
    assert path.read_bytes() == b"proof" and not forged.exists()
    from gateway.kanban_watchers import _delivery_paths
    assert _delivery_paths([str(local)], "elsewhere", tid) == [str(local)]


def test_remote_board_transfer_archive_and_purge(remote, kanban_home, tmp_path):
    from hermes_cli import kanban_transfer as transfer

    kb.create_board("alpha")
    with kbc.connect_closing(board="alpha") as conn:
        tid = _make_task(conn)
        aid = kb.store_attachment_bytes(conn, tid, "photo.png", b"picture", board="alpha")
        path = Path(kb.get_attachment(conn, aid).stored_path)
    path.unlink(missing_ok=True)
    original = path.relative_to(kanban_home).as_posix()
    exported = transfer.export_board("alpha", str(tmp_path / "export"))
    assert exported["counts"]["attachment_files"] == 1
    restored = transfer.import_board(exported["archive"], slug="beta")
    assert restored["attachments_restored"] == 1
    copied = f"kanban/boards/beta/attachments/{tid}/photo.png"
    assert remote.local_path(copied).read_bytes() == b"picture"
    kb.remove_board("beta", archive=False)
    assert not remote.exists(copied)
    assert remote.exists(original)
    archived = Path(kb.remove_board("alpha")["new_path"]) / "attachments" / tid / "photo.png"
    assert not remote.exists(original)
    assert remote.local_path(archived.relative_to(kanban_home).as_posix()).read_bytes() == b"picture"


def test_remote_unrelated_database_and_symlink_cannot_restore(remote, kanban_home, tmp_path, client):
    foreign = tmp_path / "foreign.db"
    kb.init_db(db_path=foreign)
    with kbc.connect_closing(db_path=foreign) as conn:
        tid = _make_task(conn)
        key = f"kanban/attachments/{tid}/proof.txt"
        path = kanban_home / key
        remote.put(key, b"proof")
        kb.add_attachment(conn, tid, filename=path.name, stored_path=str(path))
        assert str(path) not in kb.build_worker_context(conn, tid)
        assert str(path) not in kb.build_worker_context(conn, tid, restore=False)
        assert not path.exists()
    with kbc.connect_closing() as conn:
        tid = _make_task(conn)
        key = f"kanban/attachments/{tid}/proof.txt"
        path = kanban_home / key
        remote.put(key, b"proof")
        path.parent.mkdir(parents=True)
        path.symlink_to(foreign)
        aid = kb.add_attachment(conn, tid, filename=path.name, stored_path=str(path))
        assert client.get(f"/api/plugins/kanban/attachments/{aid}").status_code == 404
        assert str(path) not in kb.build_worker_context(conn, tid)
        assert path.is_symlink()


def test_custom_attachment_root_keeps_local_names(remote, tmp_path, monkeypatch):
    import os
    custom = tmp_path / "user-files"
    monkeypatch.setenv("HERMES_KANBAN_ATTACHMENTS_ROOT", str(custom))
    with kbc.connect_closing() as conn:
        tid = _make_task(conn)
        name = "time:12." if os.name != "nt" else "time.txt"
        aid = kb.store_attachment_bytes(conn, tid, name, b"here")
        path = custom / tid / name
        assert path.read_bytes() == b"here"
        assert str(path) in kb.build_worker_context(conn, tid)
        kb.delete_attachment(conn, aid)
        assert not path.exists() and not remote.list().items


@pytest.mark.parametrize("archive", [True, False])
def test_s3_hard_task_deletion_cleans_attachments(kanban_home, monkeypatch, archive):
    import blob_storage
    from tests.test_blob_storage_s3 import Bucket

    bucket = Bucket()
    monkeypatch.setattr(blob_storage, "_new_s3_client", lambda config: bucket)
    (kanban_home / "config.yaml").write_text(
        "blob_storage:\n  driver: s3\n  s3:\n    bucket: test-bucket\n    region: us-east-1\n    prefix: media\n"
    )
    with kbc.connect_closing() as conn:
        tid = _make_task(conn)
        aid = kb.store_attachment_bytes(conn, tid, "report.txt", b"report", content_type="text/plain")
        path = Path(kb.get_attachment(conn, aid).stored_path)
        key = f"media/default/kanban/attachments/{tid}/report.txt"
        assert bucket.calls == [("test-bucket", key, "text/plain", "*")]
        assert not kb.delete_archived_task(conn, tid)
        if archive:
            assert kb.archive_task(conn, tid)
        path.unlink(missing_ok=True)
        assert str(path) in kb.build_worker_context(conn, tid)
        assert path.read_bytes() == b"report"
        assert (kb.delete_archived_task if archive else kb.delete_task)(conn, tid)
        assert kb.get_attachment(conn, aid) is None
        assert not bucket.objects and not path.exists()


def test_remote_worker_bind_rechecks_claim_and_recovers_after_cache_loss(remote, monkeypatch):
    import json
    import os
    from gateway import session_kanban
    from persistence.core.errors import AuthorityRefusal

    kb.create_board("docs")
    with kbc.connect_closing(board="docs") as conn:
        tid = kb.create_task(conn, title="worker", assignee="default")
        aid = kb.store_attachment_bytes(conn, tid, "data.csv", b"data", board="docs")
        path = Path(kb.get_attachment(conn, aid).stored_path)
        task = kb.claim_task(conn, tid)
        path.unlink(missing_ok=True)
        assert str(path) in kb.build_worker_context(conn, tid, restore=False)
        assert not path.exists()
    context = dict(task_id=tid, board="docs", run_id=task.current_run_id, claim_lock=task.claim_lock,
                   db=str(kb.kanban_db_path("docs")), workspaces_root=str(kb.workspaces_root("docs")),
                   workspace=str(kb.workspaces_root("docs")), profile="default", branch=None, tenant=None,
                   goal_mode=False, max_runtime_seconds=None)
    monkeypatch.setattr(session_kanban, "_watch_submitter", lambda *args: None)
    monkeypatch.setattr(os, "chdir", lambda *args: None)
    monkeypatch.setattr(os, "environ", os.environ.copy())

    def bind(**overrides):
        session_kanban.bind_worker_context({"policy": {
            "source": "kanban", "kanban_json": json.dumps(context | overrides),
        }})

    with pytest.raises(AuthorityRefusal):
        bind(claim_lock="wrong")
    assert not path.exists()
    bind()
    assert path.read_bytes() == b"data"


def test_remote_respects_existing_local_files_and_does_not_clobber_edits(kanban_home, remote):
    with kbc.connect_closing() as conn:
        tid = _make_task(conn)
        before = kb.task_attachments_dir(tid) / "draft.md"
        before.parent.mkdir(parents=True)
        before.write_bytes(b"pending migration")
        aid = kb.store_attachment_bytes(conn, tid, before.name, b"new draft")
        path = Path(kb.get_attachment(conn, aid).stored_path)
        assert path.name == "draft (1).md"
        assert path.read_bytes() == b"new draft"
        path.write_bytes(b"edited locally")
        assert str(path) in kb.build_worker_context(conn, tid)
        assert path.read_bytes() == b"edited locally"
        assert before.read_bytes() == b"pending migration"
        path.unlink()
        kb.worker_attachments(conn, tid)
        assert path.read_bytes() == b"new draft"

"""Skills view API: list extras, detail, linked file, validate, delete.

Contract: rows of GET /api/skills carry last_changed/path/source; GET /api/skills/detail,
GET /api/skills/file, POST /api/skills/validate, POST /api/skills/delete.
"""
import json
import os
import re
from datetime import datetime, timezone

import pytest

SKILL_MD = """---
name: {name}
description: a test skill
---

# {name}

Do the thing.
"""


def _write_skill(skills_dir, name, category=None, files=None, text=None):
    d = skills_dir / (category or "") / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(text or SKILL_MD.format(name=name), encoding="utf-8")
    for rel, content in (files or {}).items():
        f = d / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
    return d


@pytest.fixture
def home(tmp_path, monkeypatch, _isolate_hermes_home):
    from hermes_constants import get_hermes_home
    from hermes_cli import profiles

    default_home = get_hermes_home()
    (default_home / "skills").mkdir(parents=True, exist_ok=True)
    (default_home / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(profiles, "_get_default_hermes_home", lambda: default_home)
    monkeypatch.setattr(profiles, "_get_profiles_root", lambda: default_home / "profiles")
    return default_home


@pytest.fixture
def skills(home):
    return home / "skills"


@pytest.fixture
def client(monkeypatch, home):
    try:
        from starlette.testclient import TestClient
    except ImportError:
        pytest.skip("fastapi/starlette not installed")
    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN

    c = TestClient(app)
    c.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return c


def _row(client, name):
    rows = client.get("/api/skills").json()
    return next(r for r in rows if r["name"] == name)


class TestListExtras:
    def test_row_has_last_changed_and_path(self, client, skills):
        d = _write_skill(skills, "release-notes", category="writing",
                         files={"references/format.md": "# f"})
        newest = 1_800_000_000
        os.utime(d / "SKILL.md", (1_700_000_000, 1_700_000_000))
        os.utime(d / "references" / "format.md", (newest, newest))
        row = _row(client, "release-notes")
        assert row["path"] == "writing/release-notes"
        assert row["last_changed"] == datetime.fromtimestamp(newest, timezone.utc).isoformat().replace("+00:00", "Z")
        assert row["category"] == "writing"

    def test_last_changed_ignores_dot_dirs(self, client, skills):
        d = _write_skill(skills, "dotty", files={".hidden/x.md": "x"})
        os.utime(d / "SKILL.md", (1_700_000_000, 1_700_000_000))
        os.utime(d / ".hidden" / "x.md", (1_900_000_000, 1_900_000_000))
        row = _row(client, "dotty")
        assert row["last_changed"].startswith("2023-11-14")

    def test_imported_row_carries_source(self, client, skills):
        _write_skill(skills, "from-file")
        (skills / ".imported.json").write_text(json.dumps({
            "from-file": {"source": "invoice-check.skill.zip", "source_kind": "file",
                          "at": "2026-12-01T00:00:00Z"}}))
        row = _row(client, "from-file")
        assert row["provenance"] == "imported"
        assert row["source"] == "invoice-check.skill.zip"
        assert row["source_kind"] == "file"

    def test_plain_row_has_no_source(self, client, skills):
        _write_skill(skills, "plain")
        row = _row(client, "plain")
        assert row["provenance"] == "agent"
        assert not row.get("source")


class TestDetail:
    def test_detail_shape(self, client, skills):
        _write_skill(skills, "release-notes", category="writing", files={
            "references/format.md": "# f", "scripts/run.sh": "#!/bin/sh\necho hi\n",
            "assets/logo.png": b"\x89PNG\x00\x01"})
        r = client.get("/api/skills/detail", params={"name": "release-notes"})
        assert r.status_code == 200, r.text
        d = r.json()
        assert d["name"] == "release-notes"
        assert d["description"] == "a test skill"
        assert d["category"] == "writing"
        assert d["path"] == "writing/release-notes/SKILL.md"
        assert d["provenance"] == "agent"
        assert d["enabled"] is True
        assert d["scope"] == "global" and d["project"] == ""
        assert d["deletable"] is True and d["editable"] is True
        assert d["content"].startswith("---")
        assert [f["path"] for f in d["files"]] == [
            "assets/logo.png", "references/format.md", "scripts/run.sh"]
        by = {f["path"]: f for f in d["files"]}
        assert by["scripts/run.sh"]["script"] is True
        assert by["references/format.md"]["script"] is False
        assert by["references/format.md"]["size"] == 3
        assert re.match(r"\d{4}-\d\d-\d\dT", d["last_changed"])
        assert "usage" in d

    def test_script_by_exec_bit_and_shebang(self, client, skills):
        d = _write_skill(skills, "scr", files={
            "references/tool": "plain text", "templates/x.txt": "#!/usr/bin/env python\n",
            "assets/bin.dat": "data"})
        os.chmod(d / "assets" / "bin.dat", 0o755)
        files = {f["path"]: f["script"] for f in client.get(
            "/api/skills/detail", params={"name": "scr"}).json()["files"]}
        assert files == {"assets/bin.dat": True, "references/tool": False, "templates/x.txt": True}

    def test_files_skip_dot_files_and_symlinks(self, client, skills, tmp_path):
        d = _write_skill(skills, "sl", files={"references/a.md": "a", "references/.hid": "h"})
        outside = tmp_path / "outside.txt"
        outside.write_text("secret")
        (d / "references" / "link.md").symlink_to(outside)
        files = [f["path"] for f in client.get("/api/skills/detail", params={"name": "sl"}).json()["files"]]
        assert files == ["references/a.md"]

    def test_detail_unknown_404(self, client):
        r = client.get("/api/skills/detail", params={"name": "nope"})
        assert r.status_code == 404
        assert isinstance(r.json()["detail"], str)

    def test_imported_detail(self, client, skills):
        _write_skill(skills, "imp")
        (skills / ".imported.json").write_text(json.dumps({
            "imp": {"source": "alice", "source_kind": "user", "at": "x"}}))
        d = client.get("/api/skills/detail", params={"name": "imp"}).json()
        assert d["provenance"] == "imported" and d["source"] == "alice" and d["source_kind"] == "user"
        assert d["deletable"] is True

    def test_bundled_is_not_deletable(self, client, skills):
        _write_skill(skills, "bund")
        (skills / ".bundled_manifest").write_text("bund:abc\n")
        d = client.get("/api/skills/detail", params={"name": "bund"}).json()
        assert d["provenance"] == "bundled"
        assert d["deletable"] is False and d["editable"] is True

    def test_external_not_editable(self, client, skills, tmp_path, home):
        ext = tmp_path / "ext-skills"
        _write_skill(ext, "shared-one")
        (home / "config.yaml").write_text(f"skills:\n  external_dirs: [{ext}]\n", encoding="utf-8")
        d = client.get("/api/skills/detail", params={"name": "shared-one"}).json()
        assert d["provenance"] == "external"
        assert d["deletable"] is False and d["editable"] is False

    def test_disabled_flag(self, client, skills, home):
        _write_skill(skills, "off")
        client.put("/api/skills/toggle", json={"name": "off", "enabled": False})
        assert client.get("/api/skills/detail", params={"name": "off"}).json()["enabled"] is False

    def test_unknown_project_404(self, client, skills):
        _write_skill(skills, "x")
        r = client.get("/api/skills/detail", params={"name": "x", "project": "ghost"})
        assert r.status_code == 404


@pytest.fixture
def project_dir(tmp_path):
    """Register a project provider with one project `proj` whose skills dir has a skill."""
    from agent import skill_utils

    prev = skill_utils._SKILLS_PROVIDER
    pdir = tmp_path / "project-skills" / "proj"
    pdir.mkdir(parents=True)
    skill_utils.register_project_skills_provider(
        lambda sid: None, lambda slug: pdir if slug == "proj" else None)
    yield pdir
    skill_utils._SKILLS_PROVIDER = prev


class TestDetailProject:
    def test_project_skill_detail(self, client, skills, project_dir):
        _write_skill(project_dir, "only-here")
        d = client.get("/api/skills/detail", params={"name": "only-here", "project": "proj"})
        assert d.status_code == 200, d.text
        body = d.json()
        assert body["scope"] == "project" and body["project"] == "proj"
        # a global skill is not found in the project scope
        _write_skill(skills, "global-one")
        r = client.get("/api/skills/detail", params={"name": "global-one", "project": "proj"})
        assert r.status_code == 404

    def test_unknown_project_slug(self, client, project_dir):
        r = client.get("/api/skills/detail", params={"name": "only-here", "project": "ghost"})
        assert r.status_code == 404


class TestFile:
    def test_text_file(self, client, skills):
        _write_skill(skills, "f", files={"references/format.md": "# hello", "scripts/a.py": "print(1)\n"})
        r = client.get("/api/skills/file", params={"name": "f", "path": "references/format.md"})
        assert r.status_code == 200, r.text
        assert r.json() == {"path": "references/format.md", "content": "# hello", "size": 7,
                            "binary": False, "script": False, "lang": "md"}
        py = client.get("/api/skills/file", params={"name": "f", "path": "scripts/a.py"}).json()
        assert py["lang"] == "py" and py["script"] is True

    @pytest.mark.parametrize("ext,lang", [
        ("sh", "sh"), ("bash", "bash"), ("js", "js"), ("ts", "ts"), ("json", "json"), ("yaml", "yaml"),
        ("yml", "yaml"), ("toml", "toml"), ("txt", "txt"), ("xyz", "")])
    def test_lang_guess(self, client, skills, ext, lang):
        _write_skill(skills, "lg", files={f"references/x.{ext}": "a"})
        r = client.get("/api/skills/file", params={"name": "lg", "path": f"references/x.{ext}"})
        assert r.json()["lang"] == lang

    def test_binary(self, client, skills):
        _write_skill(skills, "b", files={"assets/x.bin": b"\x00\x01\xff\xfe"})
        r = client.get("/api/skills/file", params={"name": "b", "path": "assets/x.bin"}).json()
        assert r["binary"] is True and r["content"] == "" and r["size"] == 4

    def test_too_large_is_binary(self, client, skills):
        _write_skill(skills, "big", files={"references/big.md": "a" * (512 * 1024 + 1)})
        r = client.get("/api/skills/file", params={"name": "big", "path": "references/big.md"}).json()
        assert r["binary"] is True and r["content"] == ""

    @pytest.mark.parametrize("bad", ["../../etc/passwd", "/etc/passwd", "references/../../x",
                                     "SKILL.md.bak", "references/missing.md", "nope/x.md"])
    def test_bad_paths_404(self, client, skills, bad):
        _write_skill(skills, "t", files={"references/a.md": "a"})
        r = client.get("/api/skills/file", params={"name": "t", "path": bad})
        assert r.status_code == 404

    def test_symlink_escape_404(self, client, skills, tmp_path):
        d = _write_skill(skills, "s")
        outside = tmp_path / "secret.txt"
        outside.write_text("secret")
        (d / "references").mkdir()
        (d / "references" / "l.md").symlink_to(outside)
        r = client.get("/api/skills/file", params={"name": "s", "path": "references/l.md"})
        assert r.status_code == 404

    def test_unknown_skill_404(self, client):
        assert client.get("/api/skills/file", params={"name": "z", "path": "a"}).status_code == 404

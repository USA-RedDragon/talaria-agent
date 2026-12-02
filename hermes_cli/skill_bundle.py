"""Skill export, import and draft for the dashboard Skills view.

Import never executes anything from an archive: files are read as bytes, validated, written
(mode 0644) into a quarantine dir under the profile's hub dir, scanned with the same
``scan_skill`` / ``should_allow_install`` pair the catalog install uses, and only moved into the
skills dir by an explicit install call.
"""

from __future__ import annotations

import base64
import binascii
import io
import json
import re
import shutil
import stat
import time
import uuid
import zipfile
from contextlib import suppress
from datetime import datetime, timezone, UTC
from pathlib import Path
from typing import Any, Optional

from fastapi import HTTPException

from hermes_cli import skill_view as sv
from hermes_cli import skill_view_io as svio

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_FILES = 200
MAX_UNPACKED_BYTES = 50 * 1024 * 1024
MAX_SCRIPT_PREVIEW = 64 * 1024
TOKEN_TTL_SECONDS = 3600
ALLOWED_SUBDIRS = sv.LINKED_SUBDIRS
_TOKEN_RE = re.compile(r"^[0-9a-f]{32}$")
_OPEN_RE = re.compile(r'^<!-- talaria:file path="([^"]*)" encoding="(utf-8|base64)" -->$')
_CLOSE = "<!-- /talaria:file -->"


def _bad(message: str, status: int = 400) -> HTTPException:
    return HTTPException(status_code=status, detail=message)


# --- export -------------------------------------------------------------------------------------

def _decode_text(raw: bytes) -> Optional[str]:
    if b"\x00" in raw:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _fence_for(content: str) -> str:
    longest = max((len(m) for m in re.findall(r"`+", content)), default=0)
    return "`" * max(3, longest + 1)


def _skill_md_bundle(skill_text: str, files: list[tuple[str, bytes]]) -> str:
    out = skill_text
    for rel, raw in files:
        text = _decode_text(raw)
        if text is None:
            encoding, lang, body = "base64", "text", base64.b64encode(raw).decode("ascii")
        else:
            encoding, lang, body = "utf-8", sv.lang_of(rel), text
        fence = _fence_for(body)
        out += (f'\n<!-- talaria:file path="{rel}" encoding="{encoding}" -->\n{fence}{lang}\n{body}\n'
                f"{fence}\n{_CLOSE}\n")
    return out


def export_skill(name: str, fmt: str, project: Optional[str] = None) -> dict[str, Any]:
    if fmt not in ("zip", "skill.md"):
        raise _bad("Format must be zip or skill.md.")
    loc = sv.locate(name, project)
    skill_dir: Path = loc["dir"]
    shown = skill_dir.name
    with suppress(Exception):
        from tools.skills_tool import _read_skill_text, _safe_frontmatter
        shown = str(_safe_frontmatter(content=_read_skill_text(skill_dir / "SKILL.md")).get("name") or shown)
    manifest = sv.linked_files(skill_dir)
    files: list[tuple[str, bytes]] = []
    for entry in manifest:
        target = sv.resolve_linked_file(skill_dir, entry["path"])
        if target is not None:
            files.append((entry["path"], target.read_bytes()))
    skill_raw = (skill_dir / "SKILL.md").read_bytes()
    scripts = sum(1 for e in manifest if e["script"])
    if fmt == "zip":
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for rel, raw in [("SKILL.md", skill_raw), *files]:
                info = zipfile.ZipInfo(f"{shown}/{rel}", date_time=(2020, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                z.writestr(info, raw)
        data, mime, filename = buf.getvalue(), "application/zip", f"{shown}.zip"
    else:
        text = _decode_text(skill_raw)
        if text is None:
            raise _bad("SKILL.md is not valid UTF-8 text.")
        data = _skill_md_bundle(text, files).encode("utf-8")
        mime, filename = "text/markdown; charset=utf-8", f"{shown}.skill.md"
    return {"filename": filename, "format": fmt, "mime": mime, "size": len(data),
            "data": base64.b64encode(data).decode("ascii"), "files": len(files), "scripts": scripts}


# --- import: unpack -----------------------------------------------------------------------------

def _clean_member(rel: str) -> str:
    """A validated relative path inside a skill, or a 400 with the reason."""
    if not rel or rel.startswith("/") or "\\" in rel or "\x00" in rel or re.match(r"^[A-Za-z]:", rel):
        raise _bad(f"The file has an unsafe path: {rel!r}.")
    parts = rel.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise _bad(f"The file has an unsafe path: {rel!r}.")
    if any(p.startswith(".") for p in parts):
        raise _bad(f"The file {rel} is hidden; skills cannot carry hidden files.")
    if rel != "SKILL.md" and (len(parts) < 2 or parts[0] not in ALLOWED_SUBDIRS):
        raise _bad(f"The file {rel} is outside SKILL.md and the references, templates, scripts "
                   "and assets folders.")
    return rel


def _unpack_zip(raw: bytes) -> dict[str, bytes]:
    try:
        z = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as exc:
        raise _bad("This is not a zip file, or it is damaged.") from exc
    infos = [i for i in z.infolist() if not i.is_dir() and "__MACOSX/" not in i.filename
             and i.filename.rsplit("/", 1)[-1] != ".DS_Store"]
    if len(infos) > MAX_FILES:
        raise _bad(f"The archive has more than {MAX_FILES} files.")
    for i in infos:
        if stat.S_ISLNK(i.external_attr >> 16):
            raise _bad(f"The archive contains a link ({i.filename}); links are not allowed.")
    if sum(i.file_size for i in infos) > MAX_UNPACKED_BYTES:
        raise _bad("The archive is larger than 50 MB unpacked.")
    names = [i.filename for i in infos]
    for n in names:  # judge raw names before any stripping
        if n.startswith("/") or "\\" in n or ".." in n.split("/"):
            raise _bad(f"The file has an unsafe path: {n!r}.")
    tops = {n.split("/", 1)[0] for n in names if "/" in n}
    strip = ""
    if len(tops) == 1 and all(n.startswith(next(iter(tops)) + "/") for n in names):
        strip = next(iter(tops)) + "/"
    out: dict[str, bytes] = {}
    total = 0
    for i in infos:
        rel = _clean_member(i.filename[len(strip):])
        if rel in out:
            raise _bad(f"The file {rel} appears twice.")
        with z.open(i) as fh:
            data = fh.read(MAX_UNPACKED_BYTES - total + 1)  # a lying header cannot exceed the cap
        total += len(data)
        if total > MAX_UNPACKED_BYTES:
            raise _bad("The archive is larger than 50 MB unpacked.")
        out[rel] = data
    return out


def _unpack_md(raw: bytes) -> dict[str, bytes]:
    text = _decode_text(raw)
    if text is None:
        raise _bad("This file is not UTF-8 text.")
    lines = text.split("\n")
    out: dict[str, bytes] = {}
    skill_end = len(lines)
    i = 0
    first = True
    while i < len(lines):
        m = _OPEN_RE.match(lines[i])
        if not m:
            i += 1
            continue
        if first:
            skill_end, first = i, False
        rel, encoding = _clean_member(m.group(1)), m.group(2)
        if rel == "SKILL.md" or rel in out:
            raise _bad(f"The file {rel} appears twice.")
        fence_m = re.match(r"^(`{3,})\S*$", lines[i + 1]) if i + 1 < len(lines) else None
        if not fence_m:
            raise _bad(f"The block for {rel} has no code fence.")
        fence, j = fence_m.group(1), i + 2
        while j < len(lines) and lines[j] != fence:
            j += 1
        if j >= len(lines) or j + 1 >= len(lines) or lines[j + 1] != _CLOSE:
            raise _bad(f"The block for {rel} is not closed.")
        body = "\n".join(lines[i + 2:j])
        if encoding == "base64":
            try:
                out[rel] = base64.b64decode(body, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise _bad(f"The block for {rel} is not valid base64.") from exc
        else:
            out[rel] = body.encode("utf-8")
        i = j + 2
    # The exporter wrote skill_text + "\n" + the first marker, so the lines before it rejoin to skill_text.
    out["SKILL.md"] = "\n".join(lines[:skill_end]).encode("utf-8") if skill_end < len(lines) else raw
    if len(out) - 1 > MAX_FILES:
        raise _bad(f"The file has more than {MAX_FILES} embedded files.")
    if sum(len(v) for v in out.values()) > MAX_UNPACKED_BYTES:
        raise _bad("The file is larger than 50 MB unpacked.")
    return out


def _quarantine_root() -> Path:
    from tools.skills_hub import _quarantine_dir, ensure_hub_dirs
    ensure_hub_dirs()
    root = _quarantine_dir() / "imports"
    root.mkdir(exist_ok=True)
    return root


def _sweep(root: Path) -> None:
    cutoff = time.time() - TOKEN_TTL_SECONDS
    for child in root.iterdir():
        with suppress(OSError):
            if child.is_dir() and not child.is_symlink() and child.stat().st_mtime < cutoff:
                shutil.rmtree(child, ignore_errors=True)


def _token_dir(token: str, *, must_exist: bool = True) -> Optional[Path]:
    if not isinstance(token, str) or not _TOKEN_RE.match(token):
        return None
    d = _quarantine_root() / token
    if d.is_symlink() or not d.is_dir():
        return None
    if time.time() - d.stat().st_mtime > TOKEN_TTL_SECONDS:
        shutil.rmtree(d, ignore_errors=True)
        return None
    return d


def _scan(qdir: Path, filename: str) -> dict[str, Any]:
    from tools.skills_guard import scan_skill, should_allow_install
    result = scan_skill(qdir, source=f"imported:{filename}", trust_level="community")
    allowed, reason = should_allow_install(result, force=False)
    counts = {sev: 0 for sev in ("critical", "high", "medium", "low")}
    for f in result.findings:
        if f.severity in counts:
            counts[f.severity] += 1
    return {
        "verdict": result.verdict, "summary": result.summary,
        "policy": "allow" if allowed is True else "ask" if allowed is None else "block",
        "policy_reason": reason,
        "findings": [{"severity": f.severity, "category": f.category, "file": f.file, "line": f.line,
                      "description": f.description} for f in result.findings],
        "severity_counts": counts}


def _skill_is_installed(name: str, scope: str, project: Optional[str]) -> bool:
    from tools.skill_manager_tool import _find_skill
    if scope == "project":
        with sv.project_lookup(project):
            return _find_skill(name, scope="project") is not None
    return _find_skill(name, scope="global") is not None


def preview_import(filename: str, data_b64: str) -> dict[str, Any]:
    from tools.skill_manager_tool import (
        VALID_NAME_RE, MAX_NAME_LENGTH, _validate_content_size, _validate_frontmatter)
    from tools.skills_tool import _safe_frontmatter
    try:
        raw = base64.b64decode(data_b64 or "", validate=True)
    except (binascii.Error, ValueError) as exc:
        raise _bad("The file data is not valid base64.") from exc
    if len(raw) > MAX_UPLOAD_BYTES:
        raise _bad("The file is larger than 10 MB.")
    lower = (filename or "").lower()
    if lower.endswith(".zip"):
        members = _unpack_zip(raw)
    elif lower.endswith(".md"):
        members = _unpack_md(raw)
    else:
        raise _bad("Choose a .zip, .skill.md or .md file.")
    if "SKILL.md" not in members:
        raise _bad("There is no SKILL.md in this file, so it is not a skill.")
    skill_text = _decode_text(members["SKILL.md"])
    if skill_text is None:
        raise _bad("SKILL.md is not valid UTF-8 text.")
    if err := _validate_frontmatter(skill_text) or _validate_content_size(skill_text):
        raise _bad(f"SKILL.md cannot be used: {err}")
    fm = _safe_frontmatter(content=skill_text)
    name = str(fm.get("name") or "").strip()
    if not name or len(name) > MAX_NAME_LENGTH or not VALID_NAME_RE.match(name):
        raise _bad(f"The skill name '{name}' is not valid. Use lowercase letters, numbers and hyphens.")

    root = _quarantine_root()
    _sweep(root)
    token = uuid.uuid4().hex
    token_dir = root / token
    qdir = token_dir / name
    try:
        qdir.mkdir(parents=True)
        for rel, content in members.items():
            dest = qdir.joinpath(*rel.split("/"))
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as fh:
                fh.write(content)
            dest.chmod(0o644)
        scan = _scan(qdir, filename)
        (token_dir / "meta.json").write_text(json.dumps({"name": name, "filename": filename}), encoding="utf-8")
    except BaseException:
        shutil.rmtree(token_dir, ignore_errors=True)
        raise
    manifest = sv.linked_files(qdir)
    scripts = []
    for e in manifest:
        if e["script"]:
            text = _decode_text((qdir / e["path"]).read_bytes())
            if text is not None:
                scripts.append({"path": e["path"], "lines": len(text.splitlines()),
                                "content": text[:MAX_SCRIPT_PREVIEW]})
    return {"token": token, "filename": filename, "name": name,
            "description": str(fm.get("description") or ""), "skill_md": skill_text,
            "exists": _skill_is_installed(name, "global", None), "files": manifest,
            "scripts": scripts, "scan": scan}


def discard_import(token: str) -> None:
    if d := _token_dir(token):
        shutil.rmtree(d, ignore_errors=True)


def install_import(token: str, scope: Optional[str], project: Optional[str], source: str,
                   source_kind: str, enabled: bool) -> dict[str, Any]:
    from hermes_cli.config import load_config
    from hermes_cli.skills_config import get_disabled_skills, save_disabled_skills
    token_dir = _token_dir(token)
    if token_dir is None:
        raise _bad("This import expired or was already used. Choose the file again.", 404)
    meta = json.loads((token_dir / "meta.json").read_text(encoding="utf-8"))
    name = meta["name"]
    qdir = token_dir / name
    scan = _scan(qdir, meta.get("filename", ""))  # re-checked now, not trusted from the preview
    if scan["policy"] == "block":
        raise _bad(scan["policy_reason"], 409)
    scope = scope or "global"
    if scope == "project":
        if not project:
            raise _bad("Pick a project for a project skill.")
        pdir = sv.project_skills_dir(project)
        if pdir is None:
            raise _bad(f"Project '{project}' not found.", 404)
        dest, manifest_root = pdir / name, pdir
    else:
        from tools.skill_manager_tool import _resolve_skill_dir
        dest = _resolve_skill_dir(name, None, "global")
        manifest_root = dest.parent
    already = f"A skill named {name} is already installed."
    if _skill_is_installed(name, scope, project) or dest.exists() or dest.is_symlink():
        raise _bad(already, 409)
    from hermes_constants import mkdir_under_hermes_home
    mkdir_under_hermes_home(dest.parent)
    shutil.move(str(qdir), str(dest))
    shutil.rmtree(token_dir, ignore_errors=True)
    sv.record_imported(manifest_root, name, {
        "source": source, "source_kind": source_kind,
        "at": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")})
    if not enabled:
        config = load_config()
        disabled = get_disabled_skills(config)
        disabled.add(name)
        save_disabled_skills(config, disabled)
    from hermes_cli.web_routers.skills import _clear_skills_prompt_cache
    _clear_skills_prompt_cache()
    return {"ok": True, "name": name, "enabled": bool(enabled)}


# --- draft --------------------------------------------------------------------------------------

DRAFT_PROMPT = (
    "You write ONE agent skill as a single SKILL.md file. Reply with the file only, no commentary.\n"
    "Start with YAML front matter between two --- lines holding exactly: name (lowercase letters, "
    "numbers and hyphens, at most 40 characters) and description (one sentence that says when to "
    "use the skill, 120 characters or fewer). Then a markdown body: a short title, when to use it, "
    "numbered steps, and pitfalls. Be concrete and brief.")


def _strip_fence(text: str) -> str:
    text = text.strip()
    m = re.match(r"^```[A-Za-z]*\n(.*)\n```$", text, re.DOTALL)
    return (m.group(1) if m else text).strip() + "\n"


def draft_skill(request: str) -> dict[str, str]:
    request = (request or "").strip()
    if not 1 <= len(request) <= 2000:
        raise _bad("Describe the skill in 1 to 2000 characters.")
    from agent import auxiliary_client
    try:
        response = auxiliary_client.call_llm(
            task="skill_draft", temperature=None, max_tokens=4000, timeout=90,
            messages=[{"role": "system", "content": DRAFT_PROMPT}, {"role": "user", "content": request}])
        text = auxiliary_client.extract_content_or_reasoning(response)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"No model could write the draft: {exc}") from exc
    content = _strip_fence(text or "")
    fm, _err, body = svio._split_frontmatter(content)
    if fm is None or not str(fm.get("name") or "").strip() or not str(fm.get("description") or "").strip() \
            or not body.strip():
        raise HTTPException(status_code=502, detail="The model did not answer with a skill file. Try again.")
    return {"content": content, "name": str(fm["name"]).strip(), "description": str(fm["description"]).strip()}

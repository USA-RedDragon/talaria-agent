"""Validate imported skills before staging any files."""

import io
import re
import stat
import zipfile

import hermes_yaml as yaml

MAX_FILES = 200
MAX_BYTES = 50 * 1024 * 1024
_JUNK = {".git", ".hg", ".svn", ".DS_Store", "__MACOSX", "__pycache__"}


def ignored_path(rel: str) -> bool:
    return rel.endswith(".pyc") or not _JUNK.isdisjoint(rel.split("/"))


def validate_path(rel: str) -> str:
    if (
        not isinstance(rel, str)
        or "\\" in rel
        or "\x00" in rel
        or ":" in rel
        or len(rel.encode()) > 4096
        or rel.count("/") >= 512
        or any(
            part in ("", ".", "..") or len(part.encode()) > 255
            for part in rel.split("/")
        )
    ):
        raise ValueError(f"The file has an unsafe path: {rel!r}.")
    return rel


def validate_document(content: str) -> dict:
    from tools.skill_manager_tool import _validate_content_size

    if error := _validate_content_size(content):
        raise ValueError(f"SKILL.md cannot be used: {error}")
    match = re.match(
        r"\ufeff?---[ \t]*\r?\n(.*?)\n---[ \t]*\r?(?:\n|$)", content, re.DOTALL
    )
    if not match or "\x00" in content:
        raise ValueError("SKILL.md must contain YAML frontmatter.")
    try:
        fields = yaml.safe_load(match[1])
    except (yaml.YAMLError, RecursionError) as exc:
        raise ValueError("SKILL.md has invalid YAML frontmatter.") from exc
    for key in ("name", "description"):
        value = fields.get(key) if isinstance(fields, dict) else None
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"SKILL.md frontmatter must include a non-empty {key}.")
    return fields


def _target(link: str, target: str) -> str:
    parts = link.split("/")[:-1]
    if (
        not target
        or len(target) > 4096
        or target.startswith("/")
        or "\\" in target
        or ":" in target
        or "\x00" in target
    ):
        raise ValueError(f"Unsafe link target for {link}.")
    for part in target.split("/"):
        if part == "..":
            if not parts:
                raise ValueError(f"The link {link} points outside the skill folder.")
            parts.pop()
        elif part not in ("", "."):
            parts.append(part)
    return "/".join(parts)


def resolve_links(files: dict[str, bytes], links: dict[str, str]) -> dict[str, bytes]:
    if len(files) + len(links) > MAX_FILES:
        raise ValueError(f"The archive has more than {MAX_FILES} files.")
    out = files.copy()
    for name in links:
        seen = set()
        current = name
        while current in links:
            if current in seen:
                raise ValueError(f"Circular link in the skill folder: {name}.")
            seen.add(current)
            current = _target(current, links[current])
        if current not in files:
            raise ValueError(
                f"The link {name} does not point to a file inside the skill folder."
            )
        out[name] = files[current]
    if sum(map(len, out.values())) > MAX_BYTES:
        raise ValueError("The archive is larger than 50 MB unpacked.")
    for name in out:
        parent = name.rpartition("/")[0]
        while parent:
            if parent in out:
                raise ValueError(f"The file {parent} is also a directory.")
            parent = parent.rpartition("/")[0]
    return out


def unpack_zip(raw: bytes) -> dict[str, bytes]:
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            return _read_zip(archive)
    except (zipfile.BadZipFile, RuntimeError, EOFError) as exc:
        raise ValueError("This is not a zip file, or it is damaged.") from exc


def _read_zip(archive: zipfile.ZipFile) -> dict[str, bytes]:
    infos = {}
    for info in archive.infolist():
        if info.orig_filename == "./":
            continue
        path = validate_path(info.orig_filename.removeprefix("./").removesuffix("/"))
        if info.is_dir() or ignored_path(path):
            continue
        if path in infos:
            raise ValueError(f"The file {path} appears twice.")
        infos[path] = info
    if len(infos) > MAX_FILES:
        raise ValueError(f"The archive has more than {MAX_FILES} files.")
    if sum(i.file_size for i in infos.values()) > MAX_BYTES:
        raise ValueError("The archive is larger than 50 MB unpacked.")
    roots = {path.partition("/")[0] for path in infos}
    strip = len(roots) == 1 and all("/" in path for path in infos)
    files, links = {}, {}
    total = 0
    for path, info in infos.items():
        name = path.partition("/")[2] if strip else path
        with archive.open(info) as stream:
            data = stream.read(MAX_BYTES - total + 1)
        total += len(data)
        if total > MAX_BYTES:
            raise ValueError("The archive is larger than 50 MB unpacked.")
        if stat.S_ISLNK(info.external_attr >> 16):
            links[name] = data.decode("utf-8")
        else:
            files[name] = data
    return resolve_links(files, links)

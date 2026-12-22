"""Parse Claude model IDs without changing the ID sent to the provider."""

import re

_CLAUDE_ID_RE = re.compile(r"(?:^|[./])claude[-_.](.+)$", re.IGNORECASE)
_FAMILY_RE = re.compile(r"([a-z]+)(?:[-_.:\[]|$)", re.IGNORECASE)
_VERSION_RE = re.compile(
    r"([a-z]+)[-_.]([0-9]{1,3})(?:[-_.]([0-9]{1,2}))?"
    r"(?:-[0-9]{8})?(?:-(?:fast|latest|thinking|v[0-9]+))?(?:\[1m\])?(?::[a-z0-9-]+)?",
    re.IGNORECASE,
)


def _claude_slug(model: object) -> str:
    match = _CLAUDE_ID_RE.search(model.strip()) if isinstance(model, str) else None
    return match[1] if match else ""


def is_claude_model(model: object) -> bool:
    return bool(_claude_slug(model))


def is_claude_3(model: str) -> bool:
    return bool(re.match(r"3(?:[-_.:\[]|$)", _claude_slug(model)))


def claude_family(model: object) -> str | None:
    match = _FAMILY_RE.match(_claude_slug(model))
    return match[1].lower() if match else None


def claude_family_version(model: object) -> tuple[str, tuple[int, int]] | None:
    match = _VERSION_RE.fullmatch(_claude_slug(model))
    if match is None:
        return None
    return match[1].lower(), (int(match[2]), int(match[3] or 0))

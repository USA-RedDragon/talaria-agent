#!/usr/bin/env python3
"""Pick the next release tag v<upstream>-t<n>, free in git tags AND the registry.

A run that fails after pushing the image leaves an image tag with no git tag.
Numbering from git tags alone would pick that number again and the "refuse an
existing image tag" check would fail every later release. So numbers whose image
tag exists are skipped, with a warning naming the orphan.

Usage: next_release_tag.py UPSTREAM IMAGE   (git tags from `git tag -l`)
Prints tag=<tag> and writes ::warning:: lines for skipped orphans.
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections.abc import Callable


def next_tag(
    upstream: str,
    git_tags: list[str],
    image_exists: Callable[[str], bool],
    max_probe: int = 200,
) -> tuple[str, list[str]]:
    """Return (tag, orphans): the lowest number above every git tag with a free image tag."""
    pattern = re.compile(rf"^{re.escape(upstream)}-t(\d+)$")
    last = max((int(m.group(1)) for t in git_tags if (m := pattern.match(t))), default=0)
    orphans: list[str] = []
    for n in range(last + 1, last + 1 + max_probe):
        tag = f"{upstream}-t{n}"
        if not image_exists(tag):
            return tag, orphans
        orphans.append(tag)
    raise RuntimeError(f"no free image tag within {max_probe} numbers after t{last}")


def _registry_has(image: str) -> Callable[[str], bool]:
    def exists(tag: str) -> bool:
        proc = subprocess.run(
            ["docker", "buildx", "imagetools", "inspect", f"{image}:{tag}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            return True
        # Only a definite "not found" means free; any other failure must not
        # be read as free, or an outage could reuse a published number.
        err = (proc.stderr + proc.stdout).lower()
        if "not found" in err or "manifest unknown" in err or "name unknown" in err:
            return False
        raise RuntimeError(f"cannot tell if {image}:{tag} exists: {err.strip()[:300]}")

    return exists


def main(argv: list[str]) -> int:
    upstream, image = argv[1], argv[2]
    git_tags = subprocess.run(
        ["git", "tag", "-l", f"{upstream}-t*"], capture_output=True, text=True, check=True
    ).stdout.split()
    tag, orphans = next_tag(upstream, git_tags, _registry_has(image))
    for orphan in orphans:
        print(
            f"::warning::{image}:{orphan} exists without a git tag (an orphan "
            f"from a failed run); skipping it"
        )
    print(f"tag={tag}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

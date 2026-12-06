"""Tests for scripts/ci/next_release_tag.py: the number is free in git and the registry."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "next_release_tag", Path(__file__).resolve().parents[2] / "scripts/ci/next_release_tag.py"
)
assert _SPEC and _SPEC.loader
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)

UP = "v0.23.5"


def test_first_release_is_t1():
    assert mod.next_tag(UP, [], lambda t: False) == (f"{UP}-t1", [])


def test_next_after_highest_git_tag_numerically():
    tags = [f"{UP}-t2", f"{UP}-t10", f"{UP}-t9", "v0.23.4-t99", f"{UP}-tx"]
    assert mod.next_tag(UP, tags, lambda t: False) == (f"{UP}-t11", [])


def test_orphan_image_tag_is_skipped_and_named():
    tags = [f"{UP}-t55"]
    published = {f"{UP}-t56"}
    tag, orphans = mod.next_tag(UP, tags, published.__contains__)
    assert tag == f"{UP}-t57"
    assert orphans == [f"{UP}-t56"]


def test_several_orphans():
    published = {f"{UP}-t3", f"{UP}-t4"}
    tag, orphans = mod.next_tag(UP, [f"{UP}-t2"], published.__contains__)
    assert (tag, orphans) == (f"{UP}-t5", [f"{UP}-t3", f"{UP}-t4"])


def test_gives_up_when_everything_is_taken():
    with pytest.raises(RuntimeError):
        mod.next_tag(UP, [], lambda t: True, max_probe=5)

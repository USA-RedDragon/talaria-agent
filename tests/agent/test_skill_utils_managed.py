"""Skill config reads take the managed overlay, so a managed ``skills.disabled`` holds even when
config.yaml lacks it (Hermes writes config.yaml without the managed values)."""

from pathlib import Path

import pytest

from agent import skill_utils
from hermes_cli import managed_scope


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    md = tmp_path / "managed"
    md.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(h))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(md))
    monkeypatch.delenv("HERMES_PLATFORM", raising=False)
    managed_scope.invalidate_managed_cache()
    skill_utils._RAW_CONFIG_CACHE.clear()
    yield h, md
    managed_scope.invalidate_managed_cache()
    skill_utils._RAW_CONFIG_CACHE.clear()


def _write(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    managed_scope.invalidate_managed_cache()


def test_managed_disabled_skill_applies_without_config_yaml_copy(home):
    h, md = home
    _write(h / "config.yaml", "skills:\n  disabled: [mine]\n")
    _write(md / "config.yaml", "skills:\n  disabled: [pinned]\n")
    assert skill_utils.get_disabled_skill_names() == {"pinned"}


def test_managed_disabled_skill_applies_without_config_yaml(home):
    _, md = home
    _write(md / "config.yaml", "skills:\n  disabled: [pinned]\n")
    assert skill_utils.get_disabled_skill_names() == {"pinned"}


def test_managed_product_help_off_lets_hermes_agent_be_disabled(home):
    h, md = home
    _write(h / "config.yaml", "model: {}\n")
    _write(md / "config.yaml", "agent:\n  product_help_guidance: false\nskills:\n  disabled: [hermes-agent]\n")
    assert skill_utils.essential_skills() == frozenset()
    assert "hermes-agent" in skill_utils.get_disabled_skill_names()


def test_user_config_alone_still_reads(home):
    h, _ = home
    _write(h / "config.yaml", "skills:\n  disabled: [mine]\n")
    assert skill_utils.get_disabled_skill_names() == {"mine"}

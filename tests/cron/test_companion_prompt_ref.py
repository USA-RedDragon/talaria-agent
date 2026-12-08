"""A companion job names its shipped prompt; the text is read at run time, not copied into jobs.json."""
from __future__ import annotations

from pathlib import Path

import pytest

from cron import scheduler_prompt as sp

SHIPPED = Path(sp.__file__).parent / "companion_prompts"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


def _job(**kw):
    return {"id": "j1", "name": "companion-check", "prompt": "", **kw}


def test_resolves_shipped_prompt(home):
    got = sp._job_prompt_text(_job(companion_prompt="check"))
    assert got == (SHIPPED / "check.md").read_text(encoding="utf-8")
    assert "FORWARDING" in got


def test_instance_override_wins_only_when_present(home):
    assert "mine" not in sp._job_prompt_text(_job(companion_prompt="digest"))
    d = home / "companion" / "prompts"
    d.mkdir(parents=True)
    (d / "digest.md").write_text("mine", encoding="utf-8")
    assert sp._job_prompt_text(_job(companion_prompt="digest")) == "mine"


def test_plain_prompt_unchanged(home):
    assert sp._job_prompt_text(_job(prompt="hello")) == "hello"


@pytest.mark.parametrize("bad", ["../x", "check.md", "nope", "a/b", ""])
def test_unknown_or_unsafe_key_falls_back_to_prompt_field(home, bad):
    assert sp._job_prompt_text(_job(prompt="kept", companion_prompt=bad)) == "kept"


def test_build_job_prompt_uses_reference(home):
    out = sp._build_job_prompt(_job(companion_prompt="check"))
    assert "FORWARDING" in out

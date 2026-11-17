"""gateway.runtime_lock_wait_seconds: a standby is warm before it takes over (gateway.standby_warm)."""
import json
import sys
import threading
import time

import pytest

from gateway import run_bootstrap, standby_warm


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("gateway.run.get_hermes_home", lambda: home)
    monkeypatch.setattr("hermes_cli.plugins.discover_plugins", lambda: None)
    return home


@pytest.fixture
def warm_pkg(tmp_path, monkeypatch):
    """An importable package the owner 'imported': a standby imports it only from the record."""
    root = tmp_path / "pkgs"
    (root / "zz_warm_pkg").mkdir(parents=True)
    (root / "zz_warm_pkg" / "__init__.py").write_text("")
    (root / "zz_warm_pkg" / "turn_path.py").write_text("LOADED = True\n")
    monkeypatch.syspath_prepend(str(root))
    for name in ("zz_warm_pkg", "zz_warm_pkg.turn_path"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    return "zz_warm_pkg.turn_path"


def _record(home, names):
    path = standby_warm.warm_modules_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"recorded_at": time.time(), "modules": names}))


def test_standby_imports_what_the_owner_recorded_before_the_lock(home, warm_pkg):
    _record(home, ["zz_warm_pkg", warm_pkg])
    run_bootstrap._prewarm_before_runtime_lock()
    assert sys.modules[warm_pkg].LOADED


def test_standby_builds_the_first_turns_client_state_before_the_lock(home, monkeypatch):
    import agent.process_bootstrap as bootstrap
    monkeypatch.setattr(bootstrap, "_OPENAI_CLS_CACHE", None)
    run_bootstrap._prewarm_before_runtime_lock()
    assert bootstrap._OPENAI_CLS_CACHE is not None
    for name in ("openai.resources.chat", "agent.conversation_loop", "gateway.run_turn_runner", "gateway.session_api"):
        assert name in sys.modules


def test_standby_parses_the_config_into_its_signature_cache(home, monkeypatch):
    from hermes_cli import config as config_mod
    (home / "config.yaml").write_text("model:\n  default: warm-model\n", encoding="utf-8")
    monkeypatch.setattr(config_mod, "_RAW_CONFIG_CACHE", {})
    monkeypatch.setattr(config_mod, "_LOAD_CONFIG_CACHE", {})
    run_bootstrap._prewarm_before_runtime_lock()
    assert config_mod._LOAD_CONFIG_CACHE
    # Keyed on the file signature: an edit after the warm-up is read, not the warmed copy.
    time.sleep(0.01)
    (home / "config.yaml").write_text("model:\n  default: edited-model\n", encoding="utf-8")
    assert config_mod.load_config()["model"]["default"] == "edited-model"


def test_standby_warm_opens_no_store_and_takes_no_lock(home, warm_pkg):
    _record(home, [warm_pkg])
    before = set(home.rglob("*"))
    standby_warm.warm_standby(home)
    # auth.lock is the credential store's short read lock, which every client takes as well.
    created = {p for p in set(home.rglob("*")) - before if p.name != "auth.lock"}
    assert not {p for p in created if p.suffix in {".db", ".lock", ".pid"} or p.name.startswith("gateway")}
    assert not (home / "state.db").exists()


def test_a_bad_record_is_survived(home):
    standby_warm.warm_modules_path(home).parent.mkdir(parents=True)
    standby_warm.warm_modules_path(home).write_text("{not json")
    assert standby_warm.recorded_warm_modules(home) == []
    _record(home, ["os; rm -rf", "__main__", "tests.gateway.test_x", "zz_missing_module_xyz", 7])
    assert standby_warm.recorded_warm_modules(home) == ["zz_missing_module_xyz"]
    result = standby_warm.warm_standby(home)
    assert result["failed"] >= 1


def test_owner_records_its_modules_in_import_order(home, warm_pkg):
    import importlib
    importlib.import_module(warm_pkg)
    assert standby_warm.record_warm_modules(home) > 0
    names = standby_warm.recorded_warm_modules(home)
    assert names.index("zz_warm_pkg") < names.index(warm_pkg)
    assert "__main__" not in names and not any(n.startswith("tests.") for n in names)
    # Nothing new imported: the record is left as it is.
    count = len(names)
    assert standby_warm.record_warm_modules(home, previous=count + 10) == count + 10


def test_recorder_writes_only_while_it_owns_the_profile(home, monkeypatch):
    owns = {"value": True}
    monkeypatch.setattr(standby_warm, "_owns", lambda _home: owns["value"])
    writes = []
    monkeypatch.setattr(standby_warm, "record_warm_modules",
                        lambda _home, previous=0: writes.append(previous) or previous + 1)
    stop = threading.Event()
    thread = standby_warm.start_warm_module_recorder(home, first_after_s=0.01, every_s=0.01, stop=stop)
    deadline = time.monotonic() + 5
    while len(writes) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    owns["value"] = False
    thread.join(5)
    assert not thread.is_alive()
    assert len(writes) >= 2
    stop.set()


def test_frontmatter_is_parsed_once_per_text(monkeypatch):
    from agent import skill_utils
    monkeypatch.setattr(skill_utils, "_FRONTMATTER_MEMO", {})
    parses = []
    real = skill_utils.yaml_load
    monkeypatch.setattr(skill_utils, "yaml_load", lambda text: parses.append(text) or real(text))
    doc = "---\nname: warm\ntags: [a]\n---\nbody\n"
    first, _ = skill_utils.parse_frontmatter(doc)
    first["tags"].append("mutated")
    second, body = skill_utils.parse_frontmatter(doc)
    assert second == {"name": "warm", "tags": ["a"]} and body == "body\n"
    assert len(parses) == 1
    edited, _ = skill_utils.parse_frontmatter(doc.replace("warm", "edited"))
    assert edited["name"] == "edited" and len(parses) == 2
    bad = "---\nname: [unclosed\n---\nbody\n"
    skill_utils.parse_frontmatter(bad)
    skill_utils.parse_frontmatter(bad)
    assert parses.count("\nname: [unclosed") == 2


def test_standby_parses_the_skill_index_before_the_lock(home, monkeypatch):
    from agent import skill_utils
    from tools import skills_tool
    skill = home / "skills" / "demo" / "warm-skill"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: warm-skill\ndescription: A warm skill.\n---\nbody\n")
    monkeypatch.setattr(skill_utils, "_FRONTMATTER_MEMO", {})
    monkeypatch.setattr(skills_tool, "_SKILLS_CACHE", {})
    run_bootstrap._prewarm_before_runtime_lock()
    parses = []
    monkeypatch.setattr(skill_utils, "yaml_load", lambda text: parses.append(text))
    monkeypatch.setattr(skills_tool, "_SKILLS_CACHE", {})  # a session open after the takeover scans again
    assert "warm-skill" in {s["name"] for s in skills_tool.find_all_skills()}
    assert parses == []

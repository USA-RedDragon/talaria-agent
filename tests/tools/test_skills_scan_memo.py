"""The skills tree signature / prompt manifest / project-root walk run on hot paths (every catalog read,
slash lookup, prompt build, resume). With nothing changed they must not walk the tree again; a change
must still show (writers invalidate at once, other processes within the TTL)."""

import os
import time
from collections import Counter
from types import SimpleNamespace

import pytest

import agent.skill_utils as su
import tools.skills_tool as st


def _reset():
    getattr(su, "invalidate_fs_memo", lambda: None)()


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, tmp_path):
    st._SKILLS_CACHE.clear()
    _reset()
    monkeypatch.setattr(st, "_skills_dir", lambda: tmp_path / "skills")
    monkeypatch.setattr("agent.skill_utils.get_external_skills_dirs", list)
    monkeypatch.setattr(st, "_get_disabled_skill_names", lambda: set())
    yield
    st._SKILLS_CACHE.clear()
    _reset()


def _write_skill(root, category, name):
    d = root / "skills" / category / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(f"---\nname: {name}\ndescription: d\n---\n# {name}\n", encoding="utf-8")


def _count_scandir(monkeypatch):
    calls = []
    real = os.scandir

    def counting(path=".", *a, **kw):
        calls.append(str(path))
        return real(path, *a, **kw)
    monkeypatch.setattr(os, "scandir", counting)
    return calls


@pytest.fixture
def settled(monkeypatch):
    """Let the clock run 10 s past every write: a stamp younger than 2 s is racy and never trusted."""
    real = time.time_ns
    monkeypatch.setattr(time, "time_ns", lambda: real() + 10_000_000_000)


def test_unchanged_tree_is_walked_once_for_many_calls(tmp_path, monkeypatch, settled):
    for i in range(5):
        _write_skill(tmp_path, f"cat{i}", f"skill{i}")
    st.find_all_skills()
    calls = _count_scandir(monkeypatch)
    for _ in range(50):
        st.find_all_skills()
        st._skills_scan_signature([tmp_path / "skills"], set())
    assert calls == [], f"{len(calls)} directory walks with nothing changed"


def test_racy_tree_is_still_walked_every_call(tmp_path, monkeypatch):
    """A directory changed under 2 s ago may change again in the same timestamp tick: never trusted."""
    _write_skill(tmp_path, "cat", "one")
    st.find_all_skills()
    calls = _count_scandir(monkeypatch)
    st._skills_scan_signature([tmp_path / "skills"], set())
    assert calls


def test_expired_signature_reuses_unchanged_directory_listings(tmp_path, monkeypatch, settled):
    _write_skill(tmp_path, "cat", "one")
    root = tmp_path / "skills"
    before = st._skills_scan_signature([root], set())
    monkeypatch.setattr(su, "FS_MEMO_MAX_AGE_S", 0.0)

    scans = _count_scandir(monkeypatch)
    assert st._skills_scan_signature([root], set()) == before
    assert scans == []


def test_expired_signature_reclassifies_a_symlink_when_its_target_appears(tmp_path, monkeypatch, settled):
    root = tmp_path / "skills"
    root.mkdir()
    target = tmp_path / "target"
    link = root / "link"
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError as e:
        pytest.skip(f"symlinks unavailable: {e}")
    before = st._skills_scan_signature([root], set())

    target.mkdir()
    monkeypatch.setattr(su, "FS_MEMO_MAX_AGE_S", 0.0)
    after = st._skills_scan_signature([root], set())
    assert [row[0] for row in before[0]] == [str(root)]
    assert [row[0] for row in after[0]] == [str(root), str(link)]


def test_change_by_another_process_shows_on_the_next_call(tmp_path, settled):
    """No writer invalidates here (another terminal installed it): the directory stamps show it."""
    _write_skill(tmp_path, "cat", "one")
    assert [s["name"] for s in st.find_all_skills()] == ["one"]
    _write_skill(tmp_path, "cat", "two")
    assert sorted(s["name"] for s in st.find_all_skills()) == ["one", "two"]
    _write_skill(tmp_path, "other", "three")  # a new category: only the root moves
    assert sorted(s["name"] for s in st.find_all_skills()) == ["one", "three", "two"]


def test_new_root_appearing_is_seen(tmp_path, settled):
    root = tmp_path / "skills"
    first = st._skills_scan_signature([root], set())
    _write_skill(tmp_path, "cat", "one")
    assert st._skills_scan_signature([root], set()) != first


def test_writer_invalidation_shows_new_skill_at_once(tmp_path):
    _write_skill(tmp_path, "cat", "one")
    assert [s["name"] for s in st.find_all_skills()] == ["one"]
    _write_skill(tmp_path, "cat", "two")
    st.clear_skills_cache()  # what skill_manage / reload do
    assert sorted(s["name"] for s in st.find_all_skills()) == ["one", "two"]


def test_in_place_skill_edit_changes_the_prompt_manifest(tmp_path, settled):
    from agent.prompt_builder import _build_skills_manifest
    _write_skill(tmp_path, "cat", "one")
    root = tmp_path / "skills"
    before = _build_skills_manifest(root)
    (root / "cat" / "one" / "SKILL.md").write_text("---\nname: one\ndescription: edited!\n---\n", encoding="utf-8")
    assert _build_skills_manifest(root) != before


def test_manifest_reuses_unchanged_directory_listings_after_an_in_place_edit(tmp_path, monkeypatch, settled):
    from agent.prompt_builder import _build_skills_manifest

    _write_skill(tmp_path, "cat", "one")
    _write_skill(tmp_path, "cat", "two")
    root = tmp_path / "skills"
    before = _build_skills_manifest(root)
    (root / "cat" / "one" / "SKILL.md").write_text("# edited\n", encoding="utf-8")

    scans = _count_scandir(monkeypatch)
    assert _build_skills_manifest(root) != before
    assert scans == []


@pytest.mark.parametrize("filename", ["SKILL.md", "DESCRIPTION.md"])
def test_racy_manifest_detects_same_stamp_in_place_edit(tmp_path, monkeypatch, filename):
    from agent.prompt_builder import _build_skills_manifest

    _write_skill(tmp_path, "cat", "one")
    root = tmp_path / "skills"
    relative = f"cat/one/{filename}"
    path = root / relative
    path.write_text("# old\n", encoding="utf-8")
    stat = path.stat()
    frozen = SimpleNamespace(st_mtime_ns=stat.st_mtime_ns, st_ctime_ns=stat.st_ctime_ns,
                             st_ino=stat.st_ino, st_size=stat.st_size)
    real_stat = os.stat
    monkeypatch.setattr(time, "time_ns", lambda: max(frozen.st_mtime_ns, frozen.st_ctime_ns))
    monkeypatch.setattr(os, "stat", lambda p, *a, **kw: frozen if str(p) == str(path) else real_stat(p, *a, **kw))

    before = _build_skills_manifest(root)[relative]
    path.write_text("# new\n", encoding="utf-8")
    after = _build_skills_manifest(root)[relative]
    assert before[:-1] == after[:-1]
    assert before[-1] != after[-1]


def test_manifest_does_not_reread_unchanged_skill_files(tmp_path, monkeypatch, settled):
    from agent.prompt_builder import _build_skills_manifest
    for i in range(5):
        _write_skill(tmp_path, "cat", f"s{i}")
    root = tmp_path / "skills"
    _build_skills_manifest(root)
    opened = []
    real_open = open
    monkeypatch.setattr("builtins.open", lambda f, *a, **k: (opened.append(str(f)), real_open(f, *a, **k))[1])
    calls = _count_scandir(monkeypatch)
    for _ in range(30):
        _build_skills_manifest(root)
    assert opened == [] and calls == []


def test_prompt_cache_clear_invalidates_walks(tmp_path):
    from agent.prompt_builder import _build_skills_manifest, clear_skills_system_prompt_cache
    _write_skill(tmp_path, "cat", "one")
    root = tmp_path / "skills"
    assert len(_build_skills_manifest(root)) == 1
    _write_skill(tmp_path, "cat", "two")
    clear_skills_system_prompt_cache()
    assert len(_build_skills_manifest(root)) == 2


def test_project_root_walkup_is_memoized(tmp_path, monkeypatch, settled):
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    sub = tmp_path / "repo" / "a" / "b"
    sub.mkdir(parents=True)
    assert su.find_project_root(sub) == (tmp_path / "repo").resolve()
    calls = []
    real = os.stat
    monkeypatch.setattr(os, "stat", lambda p, *a, **k: (calls.append(str(p)), real(p, *a, **k))[1])
    for _ in range(50):
        su.find_project_root(sub)
    assert len(calls) <= 50 * 4, calls[:5]  # stamp checks of the few ancestors, no resolve() walk
    (tmp_path / "repo" / "a" / ".git").mkdir()
    assert su.find_project_root(sub) == (tmp_path / "repo" / "a").resolve()


def test_signature_stats_each_directory_once_per_call(tmp_path, monkeypatch, settled):
    _write_skill(tmp_path, "cat", "one")
    root = tmp_path / "skills"
    dirs = {str(root), str(root / "cat"), str(root / "cat" / "one")}
    stats = Counter()
    real_stat = os.stat

    def count_stat(path, *args, **kwargs):
        if str(path) in dirs:
            stats[str(path)] += 1
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", count_stat)
    for _ in range(2):
        st._skills_scan_signature([root], set())
        assert stats == Counter(dirs)
        stats.clear()

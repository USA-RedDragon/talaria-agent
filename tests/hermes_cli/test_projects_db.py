"""Tests for the per-profile Projects store (hermes_cli/projects_db)."""

from __future__ import annotations

import os

import pytest

from hermes_cli import projects_db as pdb


@pytest.fixture
def conn(tmp_path):
    with pdb.open_projects(tmp_path) as project_repo:
        yield project_repo


def test_discovery_policy_change_clears_only_discovered_rows(conn):
    project_id = conn.create_project(name="Explicit", folders=["/www/explicit"])
    conn.record_discovered_repos([("/www/scanned", "scanned")], policy_key="policy-a"
    )

    assert conn.reconcile_discovered_repos_policy("policy-b") is True
    assert conn.list_discovered_repos() == []
    assert conn.get_project(project_id) is not None
    assert conn.get_discovery_policy_key() == "policy-b"


def test_create_get_list(conn):
    pid = conn.create_project(name="Hermes Agent", folders=["/tmp/hermes"])
    proj = conn.get_project(pid)

    assert proj is not None
    assert proj.slug == "hermes-agent"
    assert proj.name == "Hermes Agent"
    # First folder becomes primary.
    assert proj.primary_path == os.path.abspath("/tmp/hermes")
    assert [f.path for f in proj.folders] == [os.path.abspath("/tmp/hermes")]
    assert proj.folders[0].is_primary is True

    # Lookup by slug too.
    assert conn.get_project("hermes-agent").id == pid
    assert len(conn.list_projects()) == 1


def test_project_for_path_skips_archived(conn):
    pid = conn.create_project(name="P", folders=["/www/app"])
    conn.archive_project(pid)

    assert conn.project_for_path("/www/app/src") is None
    # Archived hidden from the default list but visible with include_archived.
    assert conn.list_projects() == []
    assert len(conn.list_projects(include_archived=True)) == 1

    conn.restore_project(pid)
    assert conn.project_for_path("/www/app/src").id == pid


def test_create_dedups_by_primary_path(conn):
    pid = conn.create_project(name="GeoTrace", folders=["/www/geotrace"])

    # Same folder again (any name): refused, existing project named in error.
    with pytest.raises(ValueError, match="already belongs to project 'geotrace'"):
        conn.create_project(name="GeoTrace", folders=["/www/geotrace"])
    with pytest.raises(ValueError, match="already belongs"):
        conn.create_project(name="Other Name", primary_path="/www/geotrace")

    # Trailing-separator spelling of the same folder is still a duplicate.
    with pytest.raises(ValueError, match="already belongs"):
        conn.create_project(name="GeoTrace", primary_path="/www/geotrace/")

    # Deliberate duplicates stay possible.
    dup = conn.create_project(name="GeoTrace", folders=["/www/geotrace"], allow_duplicate_path=True
    )
    assert dup != pid
    assert len(conn.list_projects()) == 2


def test_create_dedup_ignores_archived_and_other_paths(conn):
    pid = conn.create_project(name="App", folders=["/www/app"])
    conn.archive_project(pid)

    # Archived project no longer blocks the path.
    fresh = conn.create_project(name="App", folders=["/www/app"])
    assert fresh != pid

    # Different folder is never a collision; folder-less projects don't match.
    conn.create_project(name="Elsewhere", folders=["/www/other"])
    conn.create_project(name="No Folder")


def test_find_by_primary_path(conn):
    pid = conn.create_project(name="App", folders=["/www/app"])

    assert conn.find_by_primary_path("/www/app").id == pid
    assert conn.find_by_primary_path("/www/app/").id == pid
    assert conn.find_by_primary_path("/www/nope") is None
    assert conn.find_by_primary_path("") is None


def test_per_profile_isolation(tmp_path):
    with pdb.open_projects(tmp_path / "a") as a, pdb.open_projects(tmp_path / "b") as b:
        a.create_project(name="Only In A", folders=["/a"])
        a.record_discovered_repos([("/a/scanned", "scanned")])

        assert [p.slug for p in a.list_projects()] == ["only-in-a"]
        assert b.list_projects() == []
        assert [row["root"] for row in a.list_discovered_repos()] == [
            os.path.abspath("/a/scanned")
        ]
        assert b.list_discovered_repos() == []

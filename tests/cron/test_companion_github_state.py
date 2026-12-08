"""The companion's GitHub source only reports what still needs Sam.

Live bug 2026-12-07: the 7:30 AM digest listed contrib's PRs #18 and #15 on widget-component-mesh
as news, both already merged. The fixtures in ``fixtures/github/recorded.json`` are real API answers
(trimmed): those two PRs (merged 2026-12-05), their timelines, and infra-secrets' Actions runs
from its red night to the fix 6f3a7edf.
"""
from __future__ import annotations

import copy
import json
import urllib.parse
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from cron import companion, companion_feed, companion_interests, companion_world
from cron.companion_sources.github import GitHubAdapter

TZ = ZoneInfo("America/Chicago")
NOW = datetime(2026, 12, 7, 7, 30, tzinfo=TZ)
USER = "octocat"
MESH = "widget-component-mesh"
REC = json.loads((Path(__file__).parent / "fixtures" / "github" / "recorded.json").read_text())


def _store_dir(tmp_path: Path) -> Path:
    d = tmp_path / "companion"
    d.mkdir(parents=True)
    companion.save_store(d, companion._empty_store())
    companion_interests.save_interests(d, companion_interests.load_interests(d))
    return d


def _search_row(n: int) -> dict:
    row = copy.deepcopy(REC[f"issue_{n}"])
    row["pull_request"] = {"url": "https://api.github.com/pulls"}  # search rows carry urls, not merged_at
    return row


class FakeGitHub:
    """Just enough of api.github.com, answering with recorded rows; ``world`` is what is true right now."""

    def __init__(self):
        self.issues = {n: copy.deepcopy(REC[f"issue_{n}"]) for n in (18, 15)}  # both merged
        self.timelines = {n: copy.deepcopy(REC[f"timeline_{n}"]) for n in (18, 15)}
        self.search_rows = [_search_row(18), _search_row(15)]  # a stale search index still lists them
        self.runs = copy.deepcopy(REC["secrets_runs"]["workflow_runs"])  # newest first, success on top
        self.queries: list[str] = []
        self.pushed_at = "2026-12-07T00:00:00Z"

    def __call__(self, url, headers=None):
        path = urllib.parse.urlsplit(url)
        qs = urllib.parse.parse_qs(path.query)
        if path.path == "/search/issues":
            q = qs["q"][0]
            self.queries.append(q)
            if "review-requested" in q or "review:changes_requested" in q:
                return b'{"items": []}'
            return json.dumps({"items": self.search_rows}).encode()
        if path.path == "/user/repos" or path.path.endswith("/repos"):
            return json.dumps([{"name": "infra-secrets", "stargazers_count": 1, "forks_count": 0,
                                "pushed_at": self.pushed_at, "default_branch": "main", "html_url": "h"}]).encode()
        if path.path.endswith("/actions/runs"):
            runs = [r for r in self.runs if not qs.get("status") or r["status"] == qs["status"][0]]
            return json.dumps({"workflow_runs": runs[:int(qs["per_page"][0])]}).encode()
        for n in (18, 15):
            if path.path.endswith(f"/issues/{n}"):
                return json.dumps(self.issues[n]).encode()
            if path.path.endswith(f"/issues/{n}/timeline"):
                return json.dumps(self.timelines[n]).encode()
        raise OSError(f"HTTP Error 404: {url}")

    def reopen(self, n, last_actor):
        """PR n is open and its newest event is ``last_actor``'s comment."""
        self.issues[n].update(state="open", closed_at=None, pull_request={"merged_at": None})
        self.timelines[n] = [e for e in self.timelines[n] if e["event"] not in ("merged", "closed", "head_ref_deleted")]
        self.timelines[n].append({"event": "commented", "created_at": "2026-12-07T06:00:00Z",
                                  "actor": {"login": last_actor}})
        self.search_rows[[r["number"] for r in self.search_rows].index(n)]["updated_at"] = "2026-12-07T06:00:00Z"

    def merge(self, n):
        self.issues[n].update(state="closed", pull_request={"merged_at": "2026-12-07T07:00:00Z"})
        self.timelines[n].append({"event": "merged", "created_at": "2026-12-07T07:00:00Z", "actor": {"login": USER}})


def _collect(d, now, gh, **settings):
    return companion_feed.collect(d, now, settings={"github_user": USER, "github_token_file": "/nonexistent", **settings},
                                  interests=[], loops=[], getter=gh, adapters=[GitHubAdapter()])


def _tag(items):
    return sorted(i.title for i in items)


def test_the_recorded_prs_really_were_merged_before_the_digest():
    assert all(REC[f"issue_{n}"]["state"] == "closed" and REC[f"issue_{n}"]["pull_request"]["merged_at"]
               for n in (18, 15))
    assert all(REC[f"issue_{n}"]["user"]["login"] == "contrib" for n in (18, 15))


def test_merged_prs_are_not_reported_even_when_search_still_lists_them(tmp_path):
    d, gh = _store_dir(tmp_path), FakeGitHub()
    got = _collect(d, NOW, gh)
    assert [i for i in got if i.kind in ("pr", "issue")] == []
    state = companion_feed.load_feed(d)
    assert {f"github:pr:{MESH}#18", f"github:pr:{MESH}#15"} <= set(state["closed"])
    assert state["items"] == []


def test_the_search_asks_for_open_items_only():
    gh = FakeGitHub()
    ctx = companion_feed.FetchContext(now=NOW, cursor={}, interests=[], loops=[], settings={"github_user": USER},
                                      store_dir=Path("."), http_get=gh)
    GitHubAdapter().fetch(ctx)
    others = [q for q in gh.queries if "-author:" in q]
    assert others and all("is:open" in q for q in others)


def test_a_merged_item_never_comes_back_even_if_the_search_returns_it_again(tmp_path):
    d, gh = _store_dir(tmp_path), FakeGitHub()
    _collect(d, NOW, gh)
    # Three hours on, search lists them with a fresh updated_at (someone commented on the merged PR).
    for row in gh.search_rows:
        row["updated_at"] = "2026-12-07T10:00:00Z"
    gh.timelines[18].append({"event": "commented", "created_at": "2026-12-07T10:00:00Z", "actor": {"login": "contrib"}})
    later = NOW + timedelta(hours=4)
    assert [i for i in _collect(d, later, gh) if i.kind == "pr"] == []
    # And with the API unable to say (rate limited), the closed record alone still keeps it out.
    broken = FakeGitHub()
    broken.search_rows = gh.search_rows

    def only_search(url, headers=None):
        if "/search/issues" in url:
            return broken(url, headers)
        raise OSError("HTTP Error 403: rate limit")
    assert [i for i in _collect(d, later + timedelta(hours=4), only_search) if i.kind == "pr"] == []


def test_an_open_pr_by_someone_else_is_kept_until_the_user_acts_on_it(tmp_path):
    d, gh = _store_dir(tmp_path), FakeGitHub()
    gh.reopen(18, last_actor="contrib")
    got = [i for i in _collect(d, NOW, gh) if i.kind == "pr"]
    assert len(got) == 1 and "contrib" in got[0].title and f"{MESH}#18" in got[0].signals["thread"]

    d2, gh2 = _store_dir(tmp_path / "b"), FakeGitHub()
    gh2.reopen(18, last_actor=USER)  # he was the last to comment
    assert [i for i in _collect(d2, NOW, gh2) if i.kind == "pr"] == []
    # He acted, so it is dropped, not closed: when contrib answers, it is news again.
    assert f"github:pr:{MESH}#18" not in companion_feed.load_feed(d2)["closed"]


@pytest.mark.parametrize("his_action", ["reviewed", "closed", "merged"])
def test_his_own_review_close_or_merge_as_the_newest_event_drops_it(tmp_path, his_action):
    d, gh = _store_dir(tmp_path), FakeGitHub()
    gh.reopen(15, last_actor="contrib")
    gh.timelines[15].append({"event": his_action, "created_at": "2026-12-07T06:30:00Z", "actor": {"login": USER}})
    assert [i for i in _collect(d, NOW, gh) if i.kind == "pr"] == []


def test_failing_ci_is_dropped_once_a_newer_run_passed(tmp_path):
    fixed = FakeGitHub()  # recorded: red until d5d9abd4, then 6f3a7edf and later green
    assert fixed.runs[0]["conclusion"] == "success"
    assert [i for i in _collect(_store_dir(tmp_path / "a"), NOW, fixed) if i.kind == "ci"] == []

    red = FakeGitHub()
    red.runs = [r for r in red.runs if r["conclusion"] == "failure"]  # the night before the fix
    d = _store_dir(tmp_path / "b")
    got = [i for i in _collect(d, NOW, red) if i.kind == "ci"]
    assert len(got) == 1 and got[0].signals["run_id"] == 47722218967


def test_a_queued_ci_failure_is_dropped_before_the_digest_sends_it(tmp_path):
    d, gh = _store_dir(tmp_path), FakeGitHub()
    gh.runs = [r for r in gh.runs if r["conclusion"] == "failure"]
    assert [i.kind for i in _collect(d, NOW - timedelta(hours=9), gh)] == ["ci"]

    store = companion.load_store(d)
    store["settings"]["github_user"] = USER
    store["last_digest_at"] = (NOW - timedelta(days=1)).isoformat()
    still_red = companion_world.digest_packet(d, store, NOW - timedelta(hours=1), getter=gh)
    assert [r["kind"] for r in still_red["overnight"]] == ["ci"]  # control: it was real news

    gh.runs = copy.deepcopy(REC["secrets_runs"]["workflow_runs"])  # 6f3a7edf fixed it
    digest = companion_world.digest_packet(d, store, NOW, getter=gh)
    assert digest["overnight"] == []
    assert "github:ci:infra-secrets:main" in companion_feed.load_feed(d)["closed"]


def test_a_pr_merged_after_the_fetch_is_dropped_from_the_digest_and_the_check(tmp_path):
    d, gh = _store_dir(tmp_path), FakeGitHub()
    gh.reopen(18, last_actor="contrib")
    assert len([i for i in _collect(d, NOW - timedelta(hours=6), gh) if i.kind == "pr"]) == 1

    store = companion.load_store(d)
    store["settings"]["github_user"] = USER
    store["last_digest_at"] = (NOW - timedelta(days=1)).isoformat()
    gh.merge(18)  # merged between the fetch and the 7:30 digest
    gh.search_rows = []  # (and the digest's own fetch no longer lists it)
    digest = companion_world.digest_packet(d, store, NOW, getter=gh)
    assert digest["overnight"] == []

    d2, gh2 = _store_dir(tmp_path / "c"), FakeGitHub()
    gh2.reopen(18, last_actor="contrib")
    items = _collect(d2, NOW - timedelta(hours=6), gh2)
    assert len(items) == 1
    gh2.merge(18)
    kept = companion_feed.revalidate(d2, companion_feed.rank(items, interests=[], loops=[]), NOW,
                                     settings={"github_user": USER, "github_token_file": "/nonexistent"}, getter=gh2)
    assert kept == []

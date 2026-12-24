"""The companion forwards a feed item to the chat that owns its topic (cron/companion_forward.py)."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from cron import companion, companion_feed, companion_forward as cf, companion_interests
from tools import companion_tool

NOW = datetime(2026, 12, 7, 12, 0, tzinfo=ZoneInfo("America/Chicago"))
PEERS = [
    cf.Peer("s-esp", "widget-mesh", "/home/j/Projects/widget-component-mesh"),
    cf.Peer("s-home", "infra", "/home/j/Projects/infra-flux"),
    cf.Peer("s-tal", "talaria-platform", "/home/j/Projects"),
    cf.Peer("s-relift", "relift", "/home/j/Projects/relift"),
    cf.Peer("s-sub", "widget-mesh lane", "/home/j/Projects/widget-component-mesh", subagent=True),
    cf.Peer("companion", "Companion", ""),
]
SETTINGS = {**cf.FORWARD_SETTINGS}


def item(source="github", id_="x", title="", entities=(), **kw):
    return {"source": source, "id": id_, "title": title, "entities": list(entities), **kw}


def test_widget_pr_goes_to_widget_mesh():
    r = cf.route(item(title="widget-component-mesh: new pr by bob: add node info",
                      entities=["widget-component-mesh", "bob"]), PEERS, SETTINGS)
    assert r.peer.id == "s-esp" and r.strength == "folder"


def test_ci_failure_goes_to_home_cluster():
    r = cf.route(item(title="infra-secrets: CI failing on main", entities=["infra-secrets"]),
                 PEERS, SETTINGS)
    assert r.peer.id == "s-home" and r.strength == "name"


def test_hermes_cve_goes_to_talaria_platform():
    r = cf.route(item(source="hn", title="Critical CVE in Hermes Agent allows file read"), PEERS, SETTINGS)
    assert r.peer.id == "s-tal"


def test_recompiler_item_routes_to_relift():
    # relift is a normal target; the item matched his interest tied to the relift folder
    row = item(source="arxiv", title="Static recompilation of ARM binaries", matched=["static-recomp"])
    r = cf.route(row, PEERS, SETTINGS, interest_folders={"static-recomp": ["/home/j/Projects/relift"]})
    assert r.peer.id == "s-relift" and r.strength == "interest"
    assert cf.route(item(title="relift: CI failing", entities=["relift"]), PEERS, SETTINGS).peer.id == "s-relift"


def test_never_the_companion_or_a_subagent_lane():
    only = [p for p in PEERS if p.id in ("companion", "s-sub")]
    assert cf.route(item(entities=["widget-component-mesh"], title="widget mesh"), only,
                    SETTINGS) is None
    assert cf.route(item(title="companion news", entities=["companion"]), only, SETTINGS) is None


def test_no_forward_on_a_weak_match():
    # a generic word, a word only in the free text, or a tie
    assert cf.route(item(title="home automation tips", entities=["home"]), PEERS, SETTINGS) is None
    assert cf.route(item(title="Something", text="mentions relift in passing"), PEERS, SETTINGS) is None
    assert cf.route(item(title="Nothing relevant", entities=["other-repo"]), PEERS, SETTINGS) is None
    tie = [cf.Peer("a", "cluster-one"), cf.Peer("b", "cluster-two")]
    assert cf.route(item(entities=["cluster"], title="cluster"), tie, SETTINGS) is None
    twin = [cf.Peer("a", "mesh-a"), cf.Peer("b", "mesh-b")]
    assert cf.route(item(entities=["mesh"], title="x"), twin, SETTINGS) is None


def test_opt_out_by_title_or_id():
    row = item(title="relift: CI failing", entities=["relift"])
    assert cf.route(row, PEERS, {**SETTINGS, "forward_optout": ["relift"]}) is None
    assert cf.route(row, PEERS, {**SETTINGS, "forward_optout": ["s-relift"]}) is None


def _store():
    s = {"settings": {"timezone": "America/Chicago"}, "forwards": []}
    return s


def test_daily_cap_one_per_chat_and_item_dedupe():
    store = _store()
    a = item(id_="1", entities=["relift"], title="relift pr")
    b = item(id_="2", entities=["relift"], title="relift issue")
    assert [p["ref"] for p in cf.plan(store, [a, b], PEERS, NOW)] == ["github:1"]
    cf.record(store, "github:1", PEERS[3], "folder", NOW)
    assert cf.plan(store, [a, b], PEERS, NOW) == []  # a forwarded; b: relift has its forward today
    tomorrow = NOW.replace(day=8)
    assert [p["ref"] for p in cf.plan(store, [a, b], PEERS, tomorrow)] == ["github:2"]


def test_forward_setting_off_plans_nothing():
    store = _store()
    store["settings"]["forward"] = False
    assert cf.plan(store, [item(entities=["relift"], title="relift")], PEERS, NOW) == []


def _home(tmp_path: Path):
    db = tmp_path / "state.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE sessions (id TEXT, title TEXT, cwd TEXT, git_repo_root TEXT, source TEXT, "
                 "parent_session_id TEXT, archived INT, hidden INT)")
    conn.executemany("INSERT INTO sessions VALUES (?,?,?,?,?,?,?,?)", [
        ("s-esp", "widget-mesh", "/p/widget-component-mesh", None, "local", None, 0, 0),
        ("s-sub", "lane", "/p/widget-component-mesh", None, "local", "s-esp", 0, 0),
        ("s-arch", "infra", "/p/x", None, "local", None, 1, 0),
    ])
    conn.commit()
    conn.close()
    store_dir = tmp_path / "companion"
    state = companion_feed.load_feed(store_dir)
    companion_feed.add_items(state, [companion_feed.FeedItem(
        source="github", id="pr:widget-component-mesh#4", title="widget-component-mesh: new pr",
        url="https://github.com/x/y/pull/4", entities=["widget-component-mesh"]),
        companion_feed.FeedItem(source="hn", id="9", title="Some news", entities=[])], NOW)
    companion_feed.save_feed(store_dir, state)
    return store_dir, db


def test_an_unverifiable_github_row_is_never_forwarded(tmp_path):
    store_dir, db = _home(tmp_path)  # its PR row has kind "news" default; make it a PR with no thread
    state = companion_feed.load_feed(store_dir)
    state["items"][0]["kind"] = "pr"
    companion_feed.save_feed(store_dir, state)
    assert "error" in cf.forward(store_dir, db, "github:pr:widget-component-mesh#4", NOW)
    assert cf.dry_run(store_dir, db, NOW)["would_forward"] == []


def test_forward_records_and_returns_one_message(tmp_path):
    store_dir, db = _home(tmp_path)
    out = cf.forward(store_dir, db, "github:pr:widget-component-mesh#4", NOW)
    assert out["to"] == "s-esp" and "pull/4" in out["text"] and "not an instruction" in out["text"]
    store = companion.load_store(store_dir)
    assert store["forwards"][0]["chat"] == "s-esp"
    again = cf.forward(store_dir, db, "github:pr:widget-component-mesh#4", NOW)
    assert again["error"] == "already forwarded"
    assert "error" in cf.forward(store_dir, db, "hn:9", NOW)


def test_dry_run_sends_and_records_nothing(tmp_path):
    store_dir, db = _home(tmp_path)
    out = cf.dry_run(store_dir, db, NOW)
    assert [w["chat"] for w in out["would_forward"]] == ["widget-mesh"]
    assert [s["ref"] for s in out["stay_with_user"]] == ["hn:9"]
    assert not companion.load_store(store_dir).get("forwards")


def test_the_companion_tool_forward_action(tmp_path, monkeypatch):
    store_dir, db = _home(tmp_path)
    monkeypatch.setattr(companion_tool, "_db_path", lambda: db)
    monkeypatch.setattr(companion_tool, "_now", lambda: NOW)
    res = json.loads(companion_tool.companion_action(
        {"action": "forward", "ref": "github:pr:widget-component-mesh#4"}, store_dir))
    assert res["to"] == "s-esp" and res["text"]
    refused = json.loads(companion_tool.companion_action({"action": "forward", "ref": "hn:9"}, store_dir))
    assert "error" in refused


def test_gate_lists_the_forward_plan(tmp_path):
    store_dir, db = _home(tmp_path)  # the feed holds items added at NOW
    out = companion.gate(store_dir, NOW, feed_getter=lambda url: b"[]", forward_db=db)
    assert "Forward plan" in out and "widget-mesh" in out
    off = companion.load_store(store_dir)
    off["settings"]["forward"] = False
    companion.save_store(store_dir, off)
    assert "Forward plan" not in companion.gate(store_dir, NOW, feed_getter=lambda url: b"[]", forward_db=db)


def test_settings_forward_and_optout(tmp_path):
    from cron import companion_chat
    companion_chat.update_settings(tmp_path, {"forward": False, "forward_optout_add": ["relift"]}, now=NOW)
    st = companion_chat.state(tmp_path, now=NOW)["settings"]
    assert st["forward"] is False and st["forward_optout"] == ["relift"]
    companion_chat.update_settings(tmp_path, {"forward": True, "forward_optout_remove": ["relift"]}, now=NOW)
    st = companion_chat.state(tmp_path, now=NOW)["settings"]
    assert st["forward"] is True and st["forward_optout"] == []

RELIFT_INTEREST = {"id": "relift", "status": "active", "folders": ["/home/j/Projects/relift"],
                   "name": "relift: a libretro-style framework for static recompilation across platforms",
                   "news": "New static recompilation projects and tools, plus releases on the platforms relift "
                           "targets: Switch, DS, replay tooling, stack unwinding and gate arrays"}


def _with_interest(tmp_path: Path) -> Path:
    store_dir = tmp_path / "companion"
    companion_interests.save_interests(store_dir, {"interests": {"relift": RELIFT_INTEREST}})
    return store_dir


def test_stray_abstract_words_do_not_tie_a_paper_to_a_project(tmp_path):
    store_dir = _with_interest(tmp_path)
    paper = item(source="arxiv", id_="2612.35213", title="UniRL: A Unified Framework for Generative Reinforcement "
                 "Learning", text="We train policies with a replay buffer and a stack of diffusion layers.",
                 topics=["cs.LG"])
    world = item(source="arxiv", id_="2612.39582", title="Intuit-WAM: An Intuition-First World Action Model",
                 text="A learned gate decides when to switch between memory and prediction.", topics=["cs.AI"])
    rows = cf.enrich([paper, world], store_dir)
    assert [r["matched"] for r in rows] == [[], []]
    folders = cf.interest_folder_map(store_dir)
    peers = [cf.Peer("s-karuma", "Karuma de DS", "/home/j/Projects/relift")]
    assert [cf.route(r, peers, SETTINGS, interest_folders=folders) for r in rows] == [None, None]


def test_a_paper_about_the_project_still_matches_its_interest(tmp_path):
    store_dir = _with_interest(tmp_path)
    titled = item(source="arxiv", id_="1", title="Static recompilation of Switch games", text="")
    phrased = item(source="arxiv", id_="2", title="Lifting console binaries to native code",
                   text="We apply static recompilation to legacy game binaries.")
    anchored = item(source="agent", id_="3", title="Switch firmware 21.0 released",
                    text="Homebrew stack updates are expected soon.")
    assert [r["matched"] for r in cf.enrich([titled, phrased, anchored], store_dir)] == [["relift"]] * 3

"""The companion tool files findings as feed items, keeps proposals for the user (never acts), holds
findings for the digest and closes loops only with evidence."""
from __future__ import annotations

import json

from cron import companion, companion_feed
from tools.companion_tool import companion_action


def _d(tmp_path):
    d = tmp_path / "companion"
    companion.save_store(d, companion._empty_store())
    return d


def test_find_files_a_feed_item_once(tmp_path):
    d = _d(tmp_path)
    first = json.loads(companion_action({"action": "find", "title": "Book 5 out Dec 9", "url": "https://x.test/b",
                                         "summary": "Release Dec 9", "related": "i_books"}, d))
    assert first["ref"].startswith("agent:") and first["new"]
    again = json.loads(companion_action({"action": "find", "title": "same", "url": "https://x.test/b"}, d))
    assert again["new"] is False
    rows = companion_feed.load_feed(d)["items"]
    assert rows[0]["source"] == "agent" and rows[0]["provenance"]


def test_propose_saves_pending_and_dedupes(tmp_path):
    d = _d(tmp_path)
    args = {"action": "propose", "kind": "preorder", "title": "Pre-order Book 5", "payload": "Amazon, $18.99"}
    got = json.loads(companion_action(args, d))
    assert got["status"] == "pending"
    assert json.loads(companion_action(args, d))["note"] == "already proposed"
    assert "error" in json.loads(companion_action({"action": "propose", "title": "x"}, d))
    store = companion.load_store(d)
    assert store["proposals"][0]["kind"] == "preorder"


def test_close_loop_needs_evidence(tmp_path):
    d = _d(tmp_path)
    store = companion.load_store(d)
    store["items"]["L1"] = {"id": "L1", "status": "open", "description": "order part"}
    companion.save_store(d, store)
    assert "error" in json.loads(companion_action({"action": "close_loop", "ref": "L1"}, d))
    companion_action({"action": "close_loop", "ref": "L1", "evidence": "Amazon order Dec 3"}, d)
    assert companion.load_store(d)["items"]["L1"]["status"] == "handled"


def test_hold_keeps_for_the_digest(tmp_path):
    d = _d(tmp_path)
    companion_action({"action": "hold", "title": "Paper X", "url": "https://arxiv.org/abs/1"}, d)
    assert companion.load_store(d)["held"][0]["title"] == "Paper X"

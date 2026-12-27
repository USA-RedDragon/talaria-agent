"""The gateway that takes over answers its first stored listing from the verdicts its predecessor judged.

A cold stored page judged every local row again (``_stored_closed``: a receipt read, a row read, an admission read
each, about 0.75 ms a row): after a takeover the hub's reconnect asked it at once, about 1.3 CPU s on a busy profile,
the takeover's peak. Verdicts are keyed by everything they read, so they hold in any process: the restarting
gateway writes them when it releases the profile and the next one starts with them."""
import hashlib

from tests.gateway.test_session_list_scale import busy

from gateway import session_listing as L


def test_a_stored_version_is_the_same_in_every_process():
    from persistence.sqlite.authority import _local
    data = b'{"principal_id": "owner"}'
    expected = int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "big")
    assert _local._stored_version(data) == (len(data), expected)


def test_a_new_gateway_starts_with_the_verdicts_its_predecessor_judged(busy, monkeypatch, tmp_path):
    authority, peer, _ids = busy
    monkeypatch.setattr(L, "_carried_path", lambda: tmp_path / "listing-verdicts.json")
    first = L.stored_picker_sessions(authority, peer, limit=200, picker=True)
    assert L.export_listing_memo([authority]) > 0
    for key in ("_stored_listing_walks", "_stored_listing_reads", "_stored_listing_verdicts", "_stored_picker_pages"):
        authority.__dict__.pop(key, None)  # a fresh process: nothing in memory
    judged = []
    real = L._stored_closed
    monkeypatch.setattr(L, "_stored_closed", lambda *a: judged.append(a) or real(*a))
    again = L.stored_picker_sessions(authority, peer, limit=200, picker=True)
    assert again["sessions"] == first["sessions"]
    assert judged == []


def test_without_the_carry_a_fresh_gateway_judges_every_row(busy, monkeypatch, tmp_path):
    authority, peer, _ids = busy
    monkeypatch.setattr(L, "_carried_path", lambda: tmp_path / "none.json")
    for key in ("_stored_listing_walks", "_stored_listing_reads", "_stored_listing_verdicts"):
        authority.__dict__.pop(key, None)
    judged = []
    real = L._stored_closed
    monkeypatch.setattr(L, "_stored_closed", lambda *a: judged.append(a) or real(*a))
    L.stored_picker_sessions(authority, peer, limit=200, picker=True)
    assert len(judged) > 100


def test_an_unreadable_carry_file_is_ignored(busy, monkeypatch, tmp_path):
    authority, peer, _ids = busy
    path = tmp_path / "listing-verdicts.json"
    path.write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(L, "_carried_path", lambda: path)
    authority.__dict__.pop("_stored_listing_verdicts", None)
    assert L.stored_picker_sessions(authority, peer, limit=200, picker=True)["sessions"]


def test_the_keys_survive_the_file(monkeypatch):
    from persistence.authority.vocabulary import OwnerRule
    rule = OwnerRule(host_subject="uid:1", login_providers=frozenset({"a"}), messaging_labels=frozenset({"x", "y"}))
    key = ("p", "s", frozenset({"session:read"}), rule, "sid", None, "u", (10, 123), None, False)
    assert L._decode(L._encode(key)) == key


def test_only_the_profiles_own_verdicts_are_taken(monkeypatch, tmp_path):
    path = tmp_path / "listing-verdicts.json"
    monkeypatch.setattr(L, "_carried_path", lambda: path)
    import json
    mine = ("/p/a", "s", frozenset(), None, "sid", None, "u", (1, 2), None, False)
    theirs = ("/p/b", "s", frozenset(), None, "sid", None, "u", (1, 2), None, False)
    path.write_text(json.dumps({"version": L._CARRY_VERSION,
                                "verdicts": [[L._encode(mine), True], [L._encode(theirs), True]]}))
    memo = L._Verdicts()
    assert L._import_carried(memo, "/p/a") == 1
    assert memo.get(mine) is True and memo.get(theirs) is None


def test_the_release_writes_every_authoritys_verdicts(monkeypatch):
    from gateway import turn_carry
    seen = []
    monkeypatch.setattr(L, "export_listing_memo", lambda authorities: seen.append(list(authorities)) or 3)
    runner = type("R", (), {"session_authorities": None, "session_authority": "A"})()
    turn_carry._carry_listing_verdicts(runner)
    assert seen == [["A"]]


def test_a_failed_export_never_stops_the_release(monkeypatch):
    from gateway import turn_carry

    def boom(_):
        raise OSError("disk full")
    monkeypatch.setattr(L, "export_listing_memo", boom)
    turn_carry._carry_listing_verdicts(type("R", (), {"session_authority": "A"})())


def test_a_plain_restart_also_leaves_the_verdicts(monkeypatch):
    """A gateway with no turn to carry stops on the plain path, not through the carrier's release."""
    from gateway import run_bootstrap, turn_carry
    seen = []
    monkeypatch.setattr(turn_carry, "_carry_listing_verdicts", lambda runner: seen.append(runner))
    monkeypatch.setattr(turn_carry, "released", lambda: False)
    runner = type("R", (), {"_restart_requested": True})()
    run_bootstrap._export_listing_for_successor(runner)
    assert seen == [runner]


def test_a_stop_that_is_no_restart_leaves_nothing(monkeypatch):
    from gateway import run_bootstrap, turn_carry
    seen = []
    monkeypatch.setattr(turn_carry, "_carry_listing_verdicts", lambda runner: seen.append(runner))
    monkeypatch.setattr(turn_carry, "released", lambda: False)
    run_bootstrap._export_listing_for_successor(type("R", (), {"_restart_requested": False})())
    run_bootstrap._export_listing_for_successor(None)
    assert seen == []


def test_a_carrier_that_already_left_them_does_not_write_again(monkeypatch):
    from gateway import run_bootstrap, turn_carry
    seen = []
    monkeypatch.setattr(turn_carry, "_carry_listing_verdicts", lambda runner: seen.append(runner))
    monkeypatch.setattr(turn_carry, "released", lambda: True)
    run_bootstrap._export_listing_for_successor(type("R", (), {"_restart_requested": True})())
    assert seen == []

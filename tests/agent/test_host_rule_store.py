import pytest


def test_stale_revision_does_not_replace_persisted_policy(tmp_path):
    from agent.host_routing.store import HostRuleStore, RevisionConflict

    store = HostRuleStore(tmp_path)
    rule = {
        "targets": [{"connection_id": "openrouter", "model": "owner/release", "selector": "host"}],
        "try_next": False,
        "formats": [],
    }
    assert store.read() == {"version": 1, "revision": 0, "rules": {}}
    assert store.write("release-1", rule, expected_revision=0) == {
        "version": 1, "revision": 1, "rules": {"release-1": rule},
    }
    with pytest.raises(RevisionConflict, match="Expected revision 0; found 1"):
        HostRuleStore(tmp_path).write("release-1", None, expected_revision=0)
    assert store.read()["rules"] == {"release-1": rule}


def test_corrupt_or_missing_primary_recovers_latest_policy_without_downgrade(tmp_path):
    from agent.host_routing.store import HostRuleStore, HostRuleStateUnavailable

    store = HostRuleStore(tmp_path)
    rule = {
        "targets": [{"connection_id": "openrouter", "model": "owner/release", "selector": "host"}],
        "try_next": False,
        "formats": [],
    }
    expected = store.write("release-1", rule, expected_revision=0)
    store.path.write_text('{"version":1,"revision":1,"rules":{}}')
    assert HostRuleStore(tmp_path).read() == expected
    store.path.write_text('{')
    assert HostRuleStore(tmp_path).read() == expected
    store.path.unlink()
    assert HostRuleStore(tmp_path).read() == expected
    store.path.with_suffix(".last-good.json").write_text('{')
    with pytest.raises(HostRuleStateUnavailable, match="No request was sent"):
        HostRuleStore(tmp_path).read()
    store.path.with_suffix(".last-good.json").unlink()
    with pytest.raises(HostRuleStateUnavailable, match="No request was sent"):
        HostRuleStore(tmp_path).read()


@pytest.mark.parametrize("mutation", [
    {"targets": []},
    {"try_next": "false"},
    {"formats": ["high"]},
    {"bindings": [{"connection_id": "bad\nkey", "model": "different"}]},
    {"targets": [{"connection_id": "openrouter", "model": "owner/release", "selector": " "}]},
])
def test_invalid_policy_is_not_saved(tmp_path, mutation):
    from agent.host_routing.store import HostRuleStore

    store = HostRuleStore(tmp_path)
    rule = {
        "targets": [{"connection_id": "openrouter", "model": "owner/release", "selector": "host"}],
        "try_next": False,
        "formats": [],
    }
    with pytest.raises(ValueError):
        store.write("release-1", rule | mutation, expected_revision=0)
    assert store.read() == {"version": 1, "revision": 0, "rules": {}}

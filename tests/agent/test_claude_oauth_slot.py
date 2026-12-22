import json

import pytest

from agent import anthropic_credentials
from agent.secret_sources.rotation import CredentialSlot, open_rotating_credentials


@pytest.mark.asyncio
async def test_claude_oauth_refresh_commits_full_record_without_legacy_file(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "legacy"))
    source = open_rotating_credentials(root=tmp_path / "rotating")
    slot = CredentialSlot("claude", "fixture-account")
    calls = []

    def exchange(grant, *, use_json, single_attempt):
        assert grant == "fixture-grant"
        assert not use_json
        assert single_attempt
        calls.append(grant)
        return {"access_token": "fixture-new", "refresh_token": "fixture-next", "expires_at_ms": 100}

    monkeypatch.setattr(anthropic_credentials, "refresh_anthropic_oauth_pure", exchange)
    doc = {
        "unrelated": "keep",
        "claudeAiOauth": {
            "accessToken": "fixture-prior", "refreshToken": "fixture-grant", "scopes": ["user:inference"],
        },
    }
    initial = await source.provision(slot, 0, json.dumps(doc).encode())
    updated = await anthropic_credentials.rotate_claude_oauth_slot(source, slot, initial.version)
    assert updated == await source.read(slot)
    assert json.loads(updated.payload) == {
        "unrelated": "keep",
        "claudeAiOauth": {
            "accessToken": "fixture-new", "refreshToken": "fixture-next", "expiresAt": 100,
            "scopes": ["user:inference"],
        },
    }
    assert calls == ["fixture-grant"]
    assert not (tmp_path / "legacy").exists()


@pytest.mark.asyncio
async def test_claude_slot_never_retries_ambiguous_oauth_exchange(tmp_path, monkeypatch):
    import urllib.request

    from agent.secret_sources.rotation import RotationFailed

    calls = []

    def urlopen(request, *, timeout):
        calls.append(request.full_url)
        raise TimeoutError("fixture timeout after submitting")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    source = open_rotating_credentials(root=tmp_path)
    slot = CredentialSlot("claude", "fixture-account")
    initial = await source.provision(slot, 0, b'{"claudeAiOauth":{"refreshToken":"fixture-only"}}')
    with pytest.raises(RotationFailed):
        await anthropic_credentials.rotate_claude_oauth_slot(source, slot, initial.version)
    assert calls == [anthropic_credentials._OAUTH_TOKEN_URLS[0]]
    assert (await source.read(slot)).payload is None

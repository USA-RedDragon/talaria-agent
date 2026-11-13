"""``session.create`` on a profile with no model configured.

The launch policy has no model, and ``restore_policy`` refuses such a policy as ``storage_unavailable``,
which reads as a broken store. The create is refused up front with ``no_model_configured`` instead, and
a profile that names a model is not affected.
"""
import pytest

from tests.gateway.test_local_desktop_identity import _connect, _request


async def _create(tmp_path, monkeypatch, config=None):
    conn = await _connect(tmp_path, monkeypatch, config=config)
    try:
        await _request(conn, 1, "client.capabilities", {})
        return await _request(conn, 2, "session.create", {"source": "gui", "request_id": "a"})
    finally:
        await conn.connection.close()


@pytest.mark.asyncio
async def test_no_model_is_its_own_refusal(tmp_path, monkeypatch):
    reply = await _create(tmp_path, monkeypatch)
    error = reply["error"]
    assert error["message"] == "no_model_configured"
    assert error["data"]["reason"] == "no_model_configured"
    assert "hermes model" in error["data"]["detail"]
    assert "storage_unavailable" not in str(reply)


@pytest.mark.asyncio
async def test_an_empty_model_block_is_no_model(tmp_path, monkeypatch):
    reply = await _create(tmp_path, monkeypatch, config="model: {provider: custom}\n")
    assert reply["error"]["data"]["reason"] == "no_model_configured"


@pytest.mark.asyncio
async def test_a_configured_model_still_creates(tmp_path, monkeypatch):
    reply = await _create(tmp_path, monkeypatch, config="model: {provider: custom, default: m, base_url: http://x.invalid/v1}\n")
    assert "result" in reply, reply

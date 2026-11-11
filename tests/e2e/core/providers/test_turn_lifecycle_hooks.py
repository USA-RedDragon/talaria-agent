"""``agent_turn_start`` / ``agent_turn_end`` through a REAL ``hermes -z`` process.

A loopback fake provider answers with a non-retryable 400, so the turn leaves the loop on an
early return that never reaches ``finalize_turn``: ``post_llm_call`` and ``on_session_end`` do
not fire for it. The turn bracket still closes, and a normal turn closes it with ``success``.
"""

from __future__ import annotations

import json
import sys

import pytest

from tests.e2e.core.providers._openai_helpers import Home, bounded_turn, custom_chat_config
from tests.fakes.providers.chat_variants import CError, CText, FakeChatVariantServer

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="subprocess harness is Linux-gated")

PLUGIN = "turn-bracket-probe"
HOOKS = ("agent_turn_start", "agent_turn_end", "pre_llm_call", "post_llm_call", "on_session_end")


def _home(tmp_path, base_url) -> tuple[Home, object]:
    log = tmp_path / "hooks.log"
    cfg = custom_chat_config(base_url)
    cfg["plugins"] = {"enabled": [PLUGIN]}
    h = Home(tmp_path).write(cfg, {"OPENAI_API_KEY": "sk-fake"})
    plugin = h.hermes_home / "plugins" / PLUGIN
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text(f"name: {PLUGIN}\nversion: 1.0.0\ndescription: turn bracket probe\n")
    (plugin / "__init__.py").write_text(
        "import json\n"
        "def register(ctx):\n"
        f"    for name in {HOOKS!r}:\n"
        "        def cb(_name=name, **kw):\n"
        f"            with open({str(log)!r}, 'a') as fh:\n"
        "                fh.write(json.dumps({'hook': _name, 'session_id': kw.get('session_id'),\n"
        "                                     'turn_id': kw.get('turn_id'), 'outcome': kw.get('outcome')}) + '\\n')\n"
        "        ctx.register_hook(name, cb)\n"
    )
    return h, log


def _events(log) -> list[dict]:
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def test_turn_bracket_closes_on_an_early_return(tmp_path) -> None:
    with FakeChatVariantServer(lambda _r: CError(400, "bad request", code="invalid_request_error")) as provider:
        h, log = _home(tmp_path, provider.base_url)
        run = bounded_turn(h, "say hello", 60.0)
    events = _events(log)
    names = [e["hook"] for e in events]

    assert names.count("agent_turn_start") == 1 and names.count("agent_turn_end") == 1, run.describe()
    assert "post_llm_call" not in names and "on_session_end" not in names, names
    start = next(e for e in events if e["hook"] == "agent_turn_start")
    end = next(e for e in events if e["hook"] == "agent_turn_end")
    assert names.index("agent_turn_start") < names.index("pre_llm_call") < names.index("agent_turn_end")
    assert (end["session_id"], end["turn_id"]) == (start["session_id"], start["turn_id"])
    assert start["session_id"] == run.session_id
    assert end["outcome"] == "failed"


def test_turn_bracket_wraps_a_normal_turn(tmp_path) -> None:
    with FakeChatVariantServer(lambda _r: CText("hello there")) as provider:
        h, log = _home(tmp_path, provider.base_url)
        run = bounded_turn(h, "say hello", 60.0)
    names = [e["hook"] for e in _events(log)]

    assert run.stdout.strip() == "hello there", run.describe()
    assert names[0] == "agent_turn_start" and names[-1] == "agent_turn_end", names
    assert {"pre_llm_call", "post_llm_call", "on_session_end"} <= set(names)
    assert _events(log)[-1]["outcome"] == "success"

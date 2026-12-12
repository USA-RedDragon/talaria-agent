"""A non-Claude chat's thinking must survive a reload: the reasoning a provider streamed in any chat
dialect is in ``session.resume``'s rows, as the hub page reads them (``reasoning`` / ``reasoning_content``)."""

from __future__ import annotations

import sys

import pytest

from tests.e2e.core.providers._openai_helpers import READ_TOOL, Home, custom_chat_config
from tests.e2e.core.providers._openai_tui import TuiGateway
from tests.fakes.providers.chat_variants import CText, CTools, FakeChatVariantServer

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="subprocess harness is Linux-gated")

_DETAILS = lambda t: [{"type": "reasoning.text", "text": t, "index": 0}]  # noqa: E731

DIALECTS = {
    "reasoning_content": lambda t: {"reasoning_content": t},
    "reasoning": lambda t: {"reasoning": t},
    "reasoning_details": lambda t: {"reasoning_details": _DETAILS(t)},
}


def _shown(row: dict) -> str:
    return str(row.get("reasoning") or row.get("reasoning_content") or "")


@pytest.mark.parametrize("dialect", sorted(DIALECTS) + ["inline_think"])
def test_resume_rows_carry_the_thinking_of_every_dialect(tmp_path, dialect) -> None:
    h = Home(tmp_path)
    if dialect == "inline_think":
        script = [CTools([(READ_TOOL, {"path": "notes.txt"})], text="<think>THINK-1</think>"),
                  CText("<think>THINK-2</think>ANSWER")]
    else:
        script = [CTools([(READ_TOOL, {"path": "notes.txt"})], **DIALECTS[dialect]("THINK-1")),
                  CText("ANSWER", **DIALECTS[dialect]("THINK-2"))]
    with FakeChatVariantServer(script) as srv:
        h.write(custom_chat_config(srv.base_url, model="glm-5.3"), dotenv={"OPENAI_API_KEY": "sk-fake"})
        (h.project / "notes.txt").write_text("x\n", encoding="utf-8")
        gw = TuiGateway(h)
        try:
            created = gw.call("session.create", {"cols": 120})
            sid = created["session_id"]
            gw.turn(sid, "read notes.txt")
            live = "".join((e.get("payload") or {}).get("text", "") for e in gw.events
                           if e.get("type") in ("reasoning.delta", "reasoning.available"))
            rows = gw.call("session.resume", {"session_id": created["stored_session_id"]})["messages"]
        finally:
            gw.close()
    assistant = [r for r in rows if r.get("role") == "assistant"]
    shown = [_shown(r) for r in assistant]
    assert len(assistant) == 2, rows
    assert "THINK-1" in shown[0] and "THINK-2" in shown[1], (dialect, shown, f"live reasoning: {live!r}", assistant)

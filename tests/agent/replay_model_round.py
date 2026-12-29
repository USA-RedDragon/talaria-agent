import json
import hashlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import httpx
import openai
import pytest

from agent.codex_runtime import run_codex_stream
from agent.codex_headers import codex_request_compression_hooks
from agent.codex_responses_adapter import _normalize_codex_response
from agent.chat_completion_helpers import build_assistant_message
from gateway.session_events import SessionEvents
from gateway.config import GatewayConfig
from gateway.session import SessionStore
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.agent.test_codex_round_cpu import (
    BASE,
    mixed_events,
    history,
    request,
    tool_round,
)
from tests.agent.test_codex_stream_batch import Chunks, wire


@pytest.mark.parametrize("ending", [b"\n", b"\r\n"])
def test_replay(tmp_path, monkeypatch, ending):
    from run_agent import AIAgent
    from agent import phase_cpu
    from agent.usage_anchor import capture_usage_anchor
    from tests.agent.test_proactive_prune_archive import _compressor

    tools = [
        {
            "type": "function",
            "function": {
                "name": f"read_{i}",
                "description": "Look up the specified module and return its contents. "
                * 9,
                "parameters": {
                    "type": "object",
                    "properties": {
                        f"file{n}": {
                            "type": "string",
                            "description": "Source module path. " * 6,
                        }
                        for n in range(6)
                    },
                },
            },
        }
        for i in range(52)
    ]
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("agent.message_metadata.wall_time", lambda: 1700000000.0)
    monkeypatch.setattr("model_tools.get_tool_definitions", lambda **kwargs: [])
    monkeypatch.setattr("model_tools.check_toolset_requirements", dict)
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    db = store.persistence
    for n in range(210):
        sid = f"chat-{n}"
        seed_session(db, sid, "cli", title=f"Draft {n} 🦎")
        seed_messages(db, sid, {"role": "user", "content": f"question {n}"})
    lanes = [f"worker-{n}" for n in range(40)]
    history_rows = history()
    barrier = threading.Barrier(len(lanes), timeout=20)
    state = {}
    with ExitStack() as stack:
        for sid in lanes:
            seed_session(
                db, sid, "subagent", model_config={"_delegate_from": "chat-209"}
            )
            agent = AIAgent(
                model="gpt-5.4",
                provider="openai-codex",
                api_key="fixture",
                base_url=BASE,
                quiet_mode=True,
                skip_context_files=True,
                skip_memory=True,
                session_id=sid,
            )
            stack.callback(agent.close)
            agent._current_turn_timestamp = 1700000000
            agent._empty_content_retries = 0
            agent.is_subagent = True
            agent._session_db = agent.persistence = db
            agent._session_db_created = True
            agent.tools = tools
            agent.prune_fixture = _compressor()
            agent._model_supports_vision = lambda: True
            rows = [dict(row) for row in history_rows]
            rows[0]["content"] += sid
            chunks = [
                wire(dict(e, sequence_number=i, obfuscation=str(i))).replace(
                    b"\n", ending
                )
                for i, e in enumerate(mixed_events())
            ]
            captures = []

            def send(req, chunks=chunks, captures=captures):
                captures.append(hashlib.sha256(req.content).digest())
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=Chunks(chunks),
                )

            hooks = codex_request_compression_hooks(BASE) or {}

            def capture(req, captures=captures):
                captures.append(hashlib.sha256(req.content).digest())

            hooks.setdefault("request", []).insert(0, capture)
            client = stack.enter_context(
                openai.OpenAI(
                    api_key="fixture",
                    base_url="http://127.0.0.1/v1",
                    http_client=httpx.Client(
                        transport=httpx.MockTransport(send), event_hooks=hooks
                    ),
                    max_retries=0,
                )
            )
            state[sid] = agent, client, rows, [{}, {}], captures

        def complete(sid):
            agent, client, rows, caches, captures = state[sid]
            agent._codex_round_cache = caches[mode]
            captures.clear()
            frames = SessionEvents()
            visible = []

            def emit(label, text):
                visible.append((label, text))
                frames.publish(sid, {"text": text}, event_type=label)

            agent._fire_stream_delta = lambda text: emit("message.delta", text)
            agent._fire_reasoning_delta = lambda text: emit("reasoning.delta", text)
            barrier.wait()
            t = time.thread_time_ns()
            packet, approx, pressure = request(agent, rows)
            built = time.thread_time_ns()
            result = run_codex_stream(agent, packet, client)
            streamed = time.thread_time_ns()
            row = build_assistant_message(agent, *_normalize_codex_response(result))
            anchor = capture_usage_anchor(205000, 350, rows, round_cache=caches[mode])
            assert anchor
            priced = time.thread_time_ns()
            unchanged, count = agent.prune_fixture.prune_tool_results_only(
                rows, current_tokens=205000, turn_start=0, round_cache=caches[mode]
            )
            assert unchanged is rows and count == 0
            pruned = time.thread_time_ns()
            rendered = json.dumps(row, ensure_ascii=False).encode()
            assert agent._flush_messages_to_session_db([row]) is True
            done = time.thread_time_ns()
            frames.release()
            assert (
                result.output_text == " word" * 120
                and result.usage.output_tokens == 350
            )
            assert result.output[1].arguments == '{"file":"' + "abcd" * 128 + '"}'
            assert len(captures) == 2 and captures[0] != captures[1]
            projection = (
                anchor,
                tuple(captures),
                approx,
                pressure,
                rendered,
                "".join(t for k, t in visible if k == "message.delta"),
                "".join(t for k, t in visible if k == "reasoning.delta"),
            )
            return (
                projection,
                (
                    built - t,
                    streamed - built,
                    priced - streamed,
                    pruned - priced,
                    done - pruned,
                ),
                len(visible),
            )

        cpu = [[], []]
        with ThreadPoolExecutor(max_workers=40) as pool:
            for wave in range(7):
                arms = {}
                for mode in [0, 1] if wave % 2 else [1, 0]:
                    monkeypatch.setenv("TALARIA_NATIVE_ROUND", "on" if mode else "off")
                    before = phase_cpu.snapshot()
                    start = time.process_time_ns()
                    results = list(pool.map(complete, lanes))
                    cost = (time.process_time_ns() - start) / 40e6
                    after = phase_cpu.snapshot()
                    arms[mode] = [r[0] for r in results]
                    totals = [sum(r[1][i] for r in results) / 40e6 for i in range(5)]
                    totals.extend(
                        (
                            after.get(label, {}).get("cpu_ns", 0)
                            - before.get(label, {}).get("cpu_ns", 0)
                        )
                        / 40e6
                        for label in (
                            "provider.send.openai_codex",
                            "provider.receive.openai_codex",
                        )
                    )
                    events = sum(r[2] for r in results) / 40
                    if wave:
                        cpu[mode].append([cost, *totals, events])
                    print(wave, mode, cost, totals, events, flush=True)
                assert arms[0] == arms[1]
                for sid in lanes:
                    state[sid][2].extend(tool_round(wave + 200))
        for sid in lanes:
            rows = [row.as_wire_row() for row in db.messages.read_transcript(sid)]
            assert len(rows) == 14
            for a, b in zip(rows[::2], rows[1::2]):
                assert (
                    a["content"] == b["content"] and a["tool_calls"] == b["tool_calls"]
                )
        print(
            "mean PID, build, stream, anchor, prune, persist, send, receive, events",
            [[sum(col) / len(col) for col in zip(*arm)] for arm in cpu],
        )

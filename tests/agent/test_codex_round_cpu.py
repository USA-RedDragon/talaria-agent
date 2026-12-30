import json
import logging
import socket
import ssl
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from statistics import median

import openai
import pytest

from agent.codex_runtime import run_codex_stream
from agent.process_bootstrap import build_keepalive_http_client
from agent.turn_api_request import build_api_request
from agent.turn_request_assembly import assemble_api_request
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

BASE = "https://chatgpt.com/backend-api/codex"
SYSTEM = "Work on this synthetic repository. " * 600


def tool_round(i):
    call = f"call_{i}"
    fn = {"name": "read_0", "arguments": json.dumps({"file": f"module{i}.py"})}
    output = "".join(
        f'{n}|item_{i} = lookup("path/{n}", value) if n < {i} else "✓"\n'
        if i % 4 == 0
        else f"{n} | Module {i} is available for inspection and will be loaded with the current settings.\n"
        for n in range(55)
    )
    return [
        {
            "role": "assistant",
            "content": "Inspecting the next module.",
            "tool_calls": [{"type": "function", "id": call, "function": fn}],
        },
        {"role": "tool", "tool_call_id": call, "content": output},
    ]


def history():
    rows = [{"role": "user", "content": "Check the modules."}]
    for i in range(150):
        rows.extend(tool_round(i))
    return rows


def events():
    msg = dict(
        type="message", id="msg_1", role="assistant", status="in_progress", content=[]
    )
    response = dict(
        id="resp_1",
        object="response",
        status="in_progress",
        output=[],
        model="gpt-5.4",
        created_at=123,
    )
    yield dict(type="response.created", response=response)
    yield dict(type="response.output_item.added", output_index=0, item=msg)
    parts = [" The", " module", " is", " valid", "."] * 70
    for part in parts:
        yield dict(
            type="response.output_text.delta",
            delta=part,
            item_id="msg_1",
            output_index=0,
            content_index=0,
            logprobs=[],
        )
    text = "".join(parts)
    yield dict(
        type="response.output_text.done",
        text=text,
        item_id="msg_1",
        output_index=0,
        content_index=0,
        logprobs=[],
    )
    item = dict(
        msg,
        status="completed",
        content=[dict(type="output_text", text=text, annotations=[], logprobs=[])],
    )
    yield dict(type="response.output_item.done", output_index=0, item=item)
    usage = dict(input_tokens=205000, output_tokens=350, total_tokens=205350)
    yield dict(
        type="response.completed",
        response=dict(response, status="completed", output=[item], usage=usage),
    )


@pytest.fixture
def replay(tmp_path, monkeypatch, request):
    import run_agent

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
    monkeypatch.setattr("model_tools.get_tool_definitions", lambda **kwargs: tools)
    monkeypatch.setattr("model_tools.check_toolset_requirements", dict)
    agent = run_agent.AIAgent(
        model="gpt-5.4",
        provider="openai-codex",
        api_key="fixture",
        base_url=BASE,
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        session_id="round-test",
    )
    agent._current_turn_timestamp = 1700000000
    agent._empty_content_retries = 0
    agent.is_subagent = True
    agent._model_supports_vision = lambda: True
    agent.tools = tools
    agent._session_db = agent.persistence = storage_handle(tmp_path)
    agent._ensure_db_session()
    bodies = []
    agent._codex_round_cache = {}
    agent.first_seen = threading.Event()
    agent.late = []
    source = getattr(request, "param", events)
    paced = source is mixed_events
    records = [
        f"event: {e['type']}\ndata: {json.dumps(dict(e, sequence_number=i))}\n\n".encode()
        for i, e in enumerate(source())
    ]
    data = b"".join(records)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            bodies.append(self.rfile.read(int(self.headers["content-length"])))
            if (
                getattr(agent, "reject_first_zstd", False)
                and len(bodies) == 1
                and self.headers.get("Content-Encoding") == "zstd"
            ):
                body = b'{"detail":"Bad Request"}'
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            if paced:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                start = time.monotonic()
                for i, record in enumerate(records):
                    time.sleep(max(0, start + i * 0.003 - time.monotonic()))
                    self.wfile.write(b"%x\r\n" % len(record) + record + b"\r\n")
                    if (
                        b"response.output_text.delta" in record
                        and not agent.late
                        and not agent.first_seen.is_set()
                    ):
                        if not agent.first_seen.wait(3):
                            agent.late.append(True)
                self.wfile.write(b"0\r\n\r\n")
                return
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if not agent.first_seen.is_set():
                split = (
                    data.index(b"\n\n", data.index(b"response.output_text.delta")) + 2
                )
                self.wfile.write(data[:split])
                if not agent.first_seen.wait(3):
                    agent.late.append(True)
                self.wfile.write(data[split:])
            else:
                self.wfile.write(data)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        scheme, verify = "http", True
        if paced:
            from tests.fakes.providers.oauth_token_server import make_test_ca

            ca = make_test_ca(tmp_path / "tls", ["127.0.0.1"])
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(ca.leaf_pem, ca.leaf_key)
            server.socket = context.wrap_socket(server.socket, server_side=True)
            scheme, verify = "https", ssl.create_default_context(cafile=ca.ca_pem)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with openai.OpenAI(
                api_key="fixture",
                base_url=f"{scheme}://127.0.0.1:{server.server_port}/",
                http_client=build_keepalive_http_client(BASE, verify=verify),
                max_retries=0,
            ) as client:
                yield agent, client, bodies
        finally:
            server.shutdown()
            worker.join(5)
            agent.close()


def request(agent, rows, *, current=0):
    assembled = assemble_api_request(
        agent,
        messages=rows,
        current_turn_user_idx=current,
        _ext_prefetch_cache=None,
        _plugin_user_context=None,
        moa_config=None,
        active_system_prompt=SYSTEM,
        original_user_message="Check the modules.",
        pending_moa_prepared_request=None,
        request_logger=logging.getLogger(__name__),
    )
    built = build_api_request(
        agent,
        api_messages=assembled.api_messages,
        tools_for_api=assembled.tools_for_api,
        _moa_prepared_request=None,
        system_message=SYSTEM,
        messages=rows,
        original_user_message="Check the modules.",
        approx_tokens=assembled.approx_tokens,
        total_chars=assembled.total_chars,
        retry_count=0,
        api_call_count=1,
        api_request_id="r1",
        api_start_time=time.time(),
        effective_task_id="task",
        turn_id="turn",
    )
    return built.api_kwargs, assembled.approx_tokens, assembled.request_pressure_tokens


def measure(agent, client, rows, extra):
    first = []
    received = []

    def callback(text):
        received.append(text)
        if not first:
            agent.first_seen.set()
        first.append(time.monotonic())

    agent._fire_stream_delta = callback
    wall = time.monotonic()
    start = time.thread_time_ns()
    kwargs, approx, pressure = request(agent, rows)
    built = time.thread_time_ns()
    result = run_codex_stream(agent, kwargs, client)
    end = time.thread_time_ns()
    rows.extend(extra)
    agent._flush_messages_to_session_db(rows)
    done = time.thread_time_ns()
    assert result.status == "completed" and first
    assert "".join(received) == result.output_text == " The module is valid." * 70
    assert pressure >= approx > 145_000
    return (
        (built - start) / 1e6,
        (end - built) / 1e6,
        (done - end) / 1e6,
        (done - start) / 1e6,
        (first[0] - wall) * 1000,
    )


@pytest.mark.skipif(
    openai.__version__ != "2.54.0", reason="pinned SDK serialization path"
)
def test_round_cpu(replay):
    agent, client, bodies = replay
    rows = history()
    agent._flush_messages_to_session_db(rows)
    cache = agent._codex_round_cache
    times = {True: [], False: []}
    for i, hot in enumerate([True, False, False, True] * 8):
        agent._codex_round_cache = cache if hot else None
        sample = measure(agent, client, rows, tool_round(200 + i))
        if i >= 4:
            times[hot].append(sample)
    cold, warm = (list(map(median, zip(*times[key]))) for key in (False, True))
    print("build, stream, persist, total, first (ms)", cold, warm)
    assert not agent.late
    assert len(bodies) == 32
    assert warm[1] < cold[1] * 0.90
    assert warm[3] < cold[3] * 0.97
    assert warm[4] <= cold[4] * 1.2 + 2


@pytest.mark.parametrize(
    "reject_zstd", [False, True], ids=["one-upload", "plain-replay"]
)
def test_codex_provider_cpu_splits_sdk_create_from_stream_consumption(
    replay, reject_zstd, monkeypatch
):
    import httpx

    from agent.phase_cpu import snapshot

    agent, client, bodies = replay
    if reject_zstd:
        zstd = pytest.importorskip("compression.zstd")
    agent.reject_first_zstd = reject_zstd
    send = "provider.send.openai_codex"
    receive = "provider.receive.openai_codex"
    before = snapshot()
    before_body = []
    chunks = []

    def count(values, label):
        return values.get(label, {}).get("count", 0)

    iter_bytes = httpx.Response.iter_bytes

    def observe_sse(response, *args, **kwargs):
        if response.headers.get("content-type") == "text/event-stream":
            current = snapshot()
            before_body.append(
                (
                    count(current, send) - count(before, send),
                    count(current, receive) - count(before, receive),
                )
            )
        yield from iter_bytes(response, *args, **kwargs)

    def on_text(text):
        chunks.append(text)
        agent.first_seen.set()

    monkeypatch.setattr(httpx.Response, "iter_bytes", observe_sse)
    agent._fire_stream_delta = on_text
    kwargs, _, _ = request(agent, history())
    response = run_codex_stream(agent, kwargs, client)
    after = snapshot()

    assert not agent.late
    assert len(bodies) == (2 if reject_zstd else 1)
    if reject_zstd:
        assert zstd.decompress(bodies[0]) == bodies[1]
    assert "".join(chunks) == response.output_text == " The module is valid." * 70
    assert before_body == [(1, 0)]
    assert count(after, send) - count(before, send) == 1
    assert count(after, receive) - count(before, receive) == 1
    assert after[receive]["cpu_ns"] > before.get(receive, {}).get("cpu_ns", 0)


def test_usage_prefix_reused_across_round_checks(replay, monkeypatch):
    from agent import usage_anchor
    from agent.turn_preflight import compress_after_tool_results
    from agent.turn_usage import record_response_usage

    agent, client, _ = replay
    rows = history()
    agent.compression_enabled = False
    agent._fire_stream_delta = lambda text: agent.first_seen.set()
    result = run_codex_stream(agent, request(agent, rows)[0], client)
    expected = usage_anchor.capture_usage_anchor(205000, 350, rows)
    record_response_usage(
        agent,
        result,
        messages=rows,
        api_call_count=1,
        api_duration=1,
        compression_attempts=0,
        max_compression_attempts=3,
    )
    assert agent._usage_anchor == expected
    rows.extend(tool_round(200))
    pressure = usage_anchor.anchored_context_tokens(rows, expected)
    original = usage_anchor.message_fingerprint
    calls = []

    def count(row):
        calls.append(1)
        return original(row)

    monkeypatch.setattr(usage_anchor, "message_fingerprint", count)
    compress_after_tool_results(
        agent,
        messages=rows,
        system_message=SYSTEM,
        user_message="continue",
        active_system_prompt=SYSTEM,
        conversation_history=None,
        compression_attempts=0,
        max_compression_attempts=3,
        effective_task_id="task",
        final_response=None,
        turn_exit_reason=None,
        current_turn_user_idx=0,
    )
    assert request(agent, rows)[2] == pressure
    assert len(calls) <= 2
    rows[1]["tool_calls"][0]["function"]["arguments"] = "{}"
    request(agent, rows)
    assert not agent._request_pressure_anchored


def test_usage_prefix_limits_and_fallback(monkeypatch):
    from agent import usage_anchor

    rows = history()[:11]
    cache = {}

    def verify(retained):
        ref = usage_anchor.capture_usage_anchor(200000, 350, rows)
        assert (
            usage_anchor.capture_usage_anchor(200000, 350, rows, round_cache=cache)
            == ref
        )
        assert len(cache["usage_prefix"]) == retained
        assert (
            usage_anchor.anchored_context_tokens(rows, ref, round_cache=cache) == 200350
        )
        rows[-2]["content"] = str(retained)
        assert (
            usage_anchor.anchored_context_tokens(rows, ref, round_cache=cache) is None
        )

    monkeypatch.setattr(usage_anchor, "_PREFIX_ROWS", 5)
    verify(5)
    rows[3]["content"] = ("tuple",)
    verify(3)
    rows[1]["content"] = "y" * usage_anchor._PREFIX_BYTES
    verify(1)


def test_codex_round_wire(replay, monkeypatch):
    from openai import _base_client
    from agent.sdk_transform_bypass import bypass_sdk_request_transform

    agent, client, bodies = replay
    rows = history()[:27]
    rows[1]["codex_reasoning_items"] = [
        dict(
            type="reasoning",
            encrypted_content="SEALED",
            summary=[],
            _issuer_kind="codex_backend",
            _issuer_model="gpt-5.4",
        )
    ]
    rows[0]["content"] = [
        {"type": "text", "text": "pixels"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}},
    ]
    agent.first_seen.set()
    cache = agent._codex_round_cache
    serialized = []
    dumps = _base_client.openapi_dumps

    def count(value):
        if isinstance(value, dict) and "input" in value:
            serialized.append(len(value["input"]))
        return dumps(value)

    monkeypatch.setattr(_base_client, "openapi_dumps", count)
    for i in range(24):
        if i == 12:
            rows = [dict(role="user", content="Compacted summary")] + rows[-10:]
        rows.extend(tool_round(300 + i))
        if i % 5 == 1:
            rows[-4]["content"] = "replaced <|channel|> 🌏" + str(i)
        if i % 4 == 2:
            agent.tools[1]["function"]["parameters"]["properties"]["file2"][
                "description"
            ] = f"changed {i}"
        agent._codex_round_cache = None
        kwargs, approx, pressure = request(agent, rows)
        if i == 0:
            assert "SEALED" in str(kwargs["input"])
            assert "input_image" in str(kwargs["input"])
        with client.responses.create(
            **bypass_sdk_request_transform(dict(kwargs, stream=True))
        ) as stream:
            stream.response.read()
        agent._codex_round_cache = cache
        actual = request(agent, rows)
        assert actual == (kwargs, approx, pressure)
        serialized.clear()
        run_codex_stream(agent, actual[0], client)
        assert bodies[-1] == bodies[-2]
    if openai.__version__ == "2.54.0":
        assert not serialized


def test_sdk_rendered_array_revision(replay, monkeypatch):
    from openai import _base_client
    from agent.sdk_transform_bypass import bypass_sdk_request_transform

    agent, client, bodies = replay
    agent.first_seen.set()
    kwargs, _, _ = request(agent, history()[:15])
    sizes = []
    dumps = _base_client.openapi_dumps

    def count(value):
        if isinstance(value, list):
            sizes.append(len(value))
        elif isinstance(value, dict) and "input" in value:
            sizes.append(len(value["input"]))
        return dumps(value)

    monkeypatch.setattr(_base_client, "openapi_dumps", count)
    extra = kwargs["tools"][1]["parameters"]["properties"]
    extra["n"] = 1
    for i, value in enumerate((1, True, 1.0, -0.0, 0.0, 0.0, 0.0)):
        extra["n"] = value
        if i == 5:
            extra["file2"] = extra.pop("file2")
        if i == 6:
            kwargs["extra_body"] = {}
            kwargs["input"].append(dict(type="message", role="user", content="again"))
        with client.responses.create(
            **bypass_sdk_request_transform(dict(kwargs, stream=True))
        ) as stream:
            stream.response.read()
        sizes.clear()
        run_codex_stream(agent, kwargs, client)
        assert bodies[-1] == bodies[-2]
        if openai.__version__ == "2.54.0" and i:
            assert sizes == ([1] if i == 6 else [len(kwargs["tools"])])


def test_hook_reuses_stable_rows_without_sharing_with_plugins(replay, monkeypatch):
    agent, _, _ = replay
    packet = request(agent, history())[0]
    packet["input"][0]["authorization"] = "private"
    packet["input"][1]["content"] = "fixture"
    calls = []
    original = type(agent)._is_sensitive_hook_key

    def observe(key):
        calls.append(key)
        return original(key)

    monkeypatch.setattr(type(agent), "_is_sensitive_hook_key", staticmethod(observe))
    for i in range(6):
        if i == 2:
            packet["input"][1]["content"] = "changed"
            packet["tools"][0]["parameters"]["properties"].clear()
        if i == 3:
            monkeypatch.setenv("HERMES_PLUGIN_PAYLOAD_MAX_CHARS", "2000000")
        if i == 5:
            packet["input"] = packet["input"][-6:]
        packet["input"].append({"role": "user", "content": str(i)})
        expected = agent._sanitize_hook_payload({
            "method": "POST", "body": {k: v for k, v in packet.items() if k != "timeout"}
        })
        calls.clear()
        result = agent._api_request_payload_for_hook(packet)
        assert json.dumps(result) == json.dumps(expected)
        assert "private" not in str(result)
        if i == 1:
            assert calls.count("description") == 0
            assert calls.count("role") == 0
        if "body" in result:
            result["body"]["input"][0].clear()
            result["body"]["tools"][0].clear()


def test_turn_forgets_fragments_on_interrupt(replay, monkeypatch):
    from agent import conversation_loop

    agent, _, _ = replay

    def cancelled(agent, *args, **kwargs):
        assert agent._codex_round_cache == {}
        agent._codex_round_cache["input"] = "private turn"
        raise InterruptedError

    monkeypatch.setattr(conversation_loop, "_run_conversation_turn", cancelled)
    with pytest.raises(InterruptedError):
        conversation_loop.run_conversation(agent, "fixture")
    assert agent._codex_round_cache is None


def test_sdk_overrides_and_limits(replay, monkeypatch):
    from agent.sdk_transform_bypass import bypass_sdk_request_transform
    from agent import codex_round

    agent, client, bodies = replay
    agent.first_seen.set()
    kwargs, _, _ = request(agent, history()[:13])
    monkeypatch.setattr(codex_round, "_MAX_BYTES", 256)
    monkeypatch.setattr(codex_round, "_INPUT_BUDGET", 256)
    for overrides in (
        {},
        {"extra_body": {"input": [dict(role="user", content="override")]}},
        {"extra_body": {"x": 1}},
    ):
        packet = {**kwargs, **overrides}
        with client.responses.create(
            **bypass_sdk_request_transform(dict(packet, stream=True))
        ) as stream:
            stream.response.read()
        run_codex_stream(agent, packet, client)
        assert bodies[-1] == bodies[-2]
    assert not agent._codex_round_cache.keys() & {"input", "tools"}


def test_estimate_reuses_only_matching_prefix(replay, monkeypatch):
    from agent import image_token_cost, model_metadata

    agent, _, _ = replay
    rows = history()[:31]
    rows[0]["content"] = [
        {"type": "text", "text": "pixels"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}},
    ]
    original = model_metadata._estimate_message_tokens_cached
    visits = []

    def count(msg, price):
        visits.append(msg)
        return original(msg, price)

    monkeypatch.setattr(model_metadata, "_estimate_message_tokens_cached", count)
    cache = agent._codex_round_cache

    def compare():
        agent._codex_round_cache = None
        expected = request(agent, rows)
        agent._codex_round_cache = cache
        visits.clear()
        assert request(agent, rows) == expected
        return expected[1]

    before = compare()
    rows.extend(tool_round(41))
    assert compare() > before
    assert len(visits) == 2
    rows[-1]["content"] += " more text" * 200
    prior = compare()
    assert len(visits) == 1
    monkeypatch.setattr(image_token_cost, "current_image_token_cost", lambda: 4060)
    assert compare() > prior
    rows[1]["tool_calls"][0]["function"]["arguments"] = json.dumps({"file": "z" * 800})
    compare()
    rows[:] = rows[:1] + rows[-10:]
    assert compare() < before
    assert compare() < before
    assert not visits


def test_sdk_scalar_overrides_keep_prefix(replay, monkeypatch):
    from openai import _base_client
    from agent.sdk_transform_bypass import bypass_sdk_request_transform

    agent, client, bodies = replay
    agent.first_seen.set()
    kwargs, _, _ = request(agent, history()[:13])
    kwargs.pop("tools")
    kwargs["extra_body"] = {
        "stream_options": {"include_usage": True},
        "service_tier": "default",
        "parallel_tool_calls": False,
    }
    with client.responses.create(
        **bypass_sdk_request_transform(dict(kwargs, stream=True))
    ) as stream:
        stream.response.read()
    serialized = []
    dumps = _base_client.openapi_dumps

    def count(value):
        if isinstance(value, dict) and "input" in value:
            serialized.append(len(value["input"]))
        return dumps(value)

    monkeypatch.setattr(_base_client, "openapi_dumps", count)
    run_codex_stream(agent, kwargs, client)
    assert bodies[-1] == bodies[-2]
    if openai.__version__ == "2.54.0":
        assert not serialized


def test_prompt_marker_reuses_only_exact_tool_revision(replay, monkeypatch):
    agent, _, _ = replay
    rows = history()[:15]
    rendered = []
    dumps = json.dumps

    def count(value, **kwargs):
        if (
            kwargs.get("sort_keys")
            and isinstance(value, list)
            and len(value) == len(agent.tools)
        ):
            rendered.append(len(value))
        return dumps(value, **kwargs)

    monkeypatch.setattr(json, "dumps", count)
    original = request(agent, rows)[0]["prompt_cache_key"]
    rows.extend(tool_round(23))
    assert request(agent, rows)[0]["prompt_cache_key"] == original
    assert len(rendered) == 1
    properties = agent.tools[1]["function"]["parameters"]["properties"]
    properties["file1"]["description"] = "revised"
    changed = request(agent, rows)[0]["prompt_cache_key"]
    assert changed != original
    assert len(rendered) == 2
    agent._codex_round_cache = None
    assert request(agent, rows)[0]["prompt_cache_key"] == changed


def mixed_events():
    start, added, *_, completed = events()
    yield start
    for i in range(100):
        yield dict(
            type="response.reasoning_summary_text.delta",
            item_id="rs",
            summary_index=i // 50,
            output_index=0,
            delta=" fact",
        )
    yield dict(added, output_index=1)
    for _ in range(120):
        yield dict(
            type="response.output_text.delta",
            delta=" word",
            item_id="msg_1",
            output_index=1,
            content_index=0,
            logprobs=[],
        )
    call = dict(
        id="fc", type="function_call", call_id="call_1", name="read_0", arguments=""
    )
    yield dict(type="response.output_item.added", output_index=2, item=call)
    for part in ['{"file":"', *(["abcd"] * 128), '"}']:
        yield dict(
            type="response.function_call_arguments.delta",
            item_id="fc",
            output_index=2,
            delta=part,
        )
    yield dict(completed, response=dict(completed["response"], output=[]))


@pytest.mark.skipif(openai.__version__ != "2.54.0", reason="pinned stream decoder")
@pytest.mark.parametrize("replay", [mixed_events], indirect=True)
def test_mixed_stream_cpu(replay, monkeypatch):
    from agent.chat_completion_helpers import build_assistant_message
    from agent.codex_responses_adapter import _normalize_codex_response
    from gateway.session_events import SessionEvents
    from openai._streaming import SSEDecoder

    class CustomDecoder(SSEDecoder):
        pass

    agent, client, bodies = replay
    packet, approx, _ = request(agent, history())
    assert approx > 145_000
    values = {False: [], True: []}
    expected = None
    original = client._make_sse_decoder
    rows = []
    for i, batch in enumerate([True, False, False, True] * 3):
        monkeypatch.setattr(
            client, "_make_sse_decoder", original if batch else CustomDecoder
        )
        frames = SessionEvents()
        visible, reasoning, first = [], [], []

        def forward(text):
            if not visible:
                first.append(time.monotonic())
                agent.first_seen.set()
            visible.append(text)
            frames.publish(agent.session_id, {"text": text}, event_type="message.delta")

        def think(text):
            reasoning.append(text)
            frames.publish(
                agent.session_id, {"text": text}, event_type="reasoning.delta"
            )

        agent.stream_delta_callback = forward
        agent.reasoning_callback = think
        generation = getattr(agent, "_turn_liveness_activity_generation", 0)
        wall = time.monotonic()
        start = time.thread_time_ns()
        result = run_codex_stream(agent, packet, client)
        agent._finish_reasoning_stream(True)
        cpu = (time.thread_time_ns() - start) / 1e6
        assert "".join(visible) == result.output_text == " word" * 120
        assert "".join(reasoning) == " fact" * 50 + "\n\n" + " fact" * 50
        assert result.output[1].arguments == '{"file":"' + "abcd" * 128 + '"}'
        assert result.usage.output_tokens == 350
        if expected is None:
            expected = result
        assert expected == result
        if i < 2:
            rows.append(
                build_assistant_message(agent, *_normalize_codex_response(result))
            )
        if i >= 4:
            values[batch].append(
                (
                    cpu,
                    frames.sequence,
                    agent._turn_liveness_activity_generation - generation,
                    (first[0] - wall) * 1000,
                )
            )
        frames.release()
    agent._flush_messages_to_session_db(rows)
    saved = [
        row.as_wire_row()
        for row in agent.persistence.messages.read_transcript(agent.session_id)
    ]
    assert len(saved) == 2
    assert saved[0]["tool_calls"] and saved[0]["content"] == result.output_text.strip()
    generated = {"id", "timestamp", "message_uid", "tool_call_uids"}
    assert {k: v for k, v in saved[0].items() if k not in generated} == {
        k: v for k, v in saved[1].items() if k not in generated
    }
    assert not agent.late and len(set(bodies)) == 1
    old, new = [list(map(median, zip(*values[k]))) for k in (False, True)]
    print("stream CPU ms, published, activity, first ms", old, new)
    assert new[0] < old[0] * 0.85
    assert new[1] < old[1] / 3
    assert new[2] < old[2] / 3
    assert new[3] <= old[3] + 100


def compressed_history(agent):
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage, ReplaceResult, stamp_live

    agent.tools = agent.tools[:40]
    agent.compression_enabled = True
    agent.context_compressor.threshold_tokens = 500000
    rows = history() + [dict(role="user", content="Continue")]
    for i in range(150, 163):
        rows.extend(tool_round(i))
    for n, row in enumerate(rows):
        row["timestamp"] = 1700000000 + n
        if row["role"] == "tool":
            row["content"] = json.dumps(
                dict(
                    output="".join(row["content"].splitlines(keepends=True)[:52]),
                    exit_code=0,
                ),
                ensure_ascii=False,
            )
    stamps = agent.persistence.lineage.publish_compression_child(
        agent.session_id,
        CompressionChild("replay", "cli", model=agent.model),
        [NewMessage.from_live(row) for row in rows],
        require_compression_lease=False,
    )
    agent.session_id = "replay"
    stamp_live(rows, ReplaceResult(rows=stamps))
    return rows


def test_incremental_codex_assembly(replay, monkeypatch):
    from agent import codex_responses_adapter as adapter

    agent, _, _ = replay
    rows = compressed_history(agent)
    calls = []
    convert = adapter._replay_tool_call_items

    def observed(msg, **kwargs):
        calls.append(msg)
        return convert(msg, **kwargs)

    monkeypatch.setattr(adapter, "_replay_tool_call_items", observed)
    replayed = []
    import agent.turn_context as context

    stamp = context.stamped_reasoning_tokens

    def priced(msg):
        replayed.append(msg)
        return stamp(msg)

    monkeypatch.setattr(context, "stamped_reasoning_tokens", priced)
    first, tokens, _ = request(agent, rows, current=301)
    assert tokens >= 195000 and len(calls) >= 163
    first["input"][1]["content"][0]["text"] = "mutated by hook"
    calls.clear()
    replayed.clear()
    rows.extend(tool_round(163))
    warm = request(agent, rows, current=301)
    assert len(calls) == 1
    assert len(replayed) <= 3
    agent._codex_round_cache = None
    assert warm == request(agent, rows, current=301)


def test_codex_assembly_reuses_work(replay, monkeypatch):
    from agent import codex_responses_adapter as adapter
    from agent import model_metadata, turn_context

    agent, _, _ = replay
    rows = compressed_history(agent)
    cache = agent._codex_round_cache
    calls = Counter()

    def observe(module, name, stage):
        original = getattr(module, name)

        def counted(*args, **kwargs):
            calls[stage] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, counted)

    observe(turn_context, "stamped_reasoning_tokens", "history projection")
    observe(model_metadata, "_estimate_message_tokens_cached", "token estimate")
    observe(adapter, "_replay_tool_call_items", "tool call replay")
    observe(adapter, "_tool_output_items", "tool result replay")
    limits = {
        "history projection": 3,
        "token estimate": 2,
        "tool call replay": 1,
        "tool result replay": 1,
    }

    def assemble(round_cache):
        agent._codex_round_cache = round_cache
        calls.clear()
        result = request(agent, rows, current=301)
        return result, calls.copy()

    assemble(cache)
    for i in range(40):
        rows.extend(tool_round(200 + i))
        expected, cold = assemble(None)
        actual, warm = assemble(cache)
        assert actual == expected
        for stage, limit in limits.items():
            assert cold[stage] >= 150, (stage, cold)
            assert warm[stage] <= limit, f"Codex assembly redid {stage}: {warm[stage]} > {limit}"


@pytest.mark.skipif(
    openai.__version__ != "2.54.0", reason="pinned SDK serialization path"
)
def test_codex_instruction_bytes(replay, monkeypatch):
    from openai import _base_client

    agent, client, bodies = replay
    agent.first_seen.set()
    agent.tools = agent.tools[:40]
    rows = history()[:15]
    seen = []
    dumps = _base_client.openapi_dumps

    def observe(value):
        if isinstance(value, dict) and "instructions" in value:
            seen.append(value["instructions"])
        return dumps(value)

    monkeypatch.setattr(_base_client, "openapi_dumps", observe)
    for i in range(3):
        rows.extend(tool_round(300 + i))
        packet = request(agent, rows)[0]
        if i == 2:
            packet["instructions"] = "changed"
        run_codex_stream(agent, packet, client)
    assert len(bodies) == 3
    assert seen == [SYSTEM.strip(), "changed"]


@pytest.mark.skipif(
    openai.__version__ != "2.54.0", reason="pinned SDK serialization path"
)
def test_codex_replaces_only_volatile_tail(replay, monkeypatch):
    from openai import _base_client
    from agent.sdk_transform_bypass import bypass_sdk_request_transform

    agent, client, bodies = replay
    agent.first_seen.set()
    rows = history()[:19]
    counts = []
    dumps = _base_client.openapi_dumps

    def observe(value):
        if type(value) is list:
            counts.append(len(value))
        return dumps(value)

    monkeypatch.setattr(_base_client, "openapi_dumps", observe)
    for i in range(4):
        rows.extend(tool_round(300 + i))
        packet = request(agent, rows)[0]
        if i:
            packet["input"].append(dict(role="user", content=f"reminder {i}"))
        with client.responses.create(
            **bypass_sdk_request_transform(dict(packet, stream=True))
        ) as stream:
            stream.response.read()
        counts.clear()
        run_codex_stream(agent, packet, client)
        assert bodies[-1] == bodies[-2]
        if i:
            assert counts == [4]


def test_codex_replay_state_survives_append_and_revalidates():
    from agent.codex_responses_adapter import (
        _chat_messages_to_responses_input as convert,
    )

    rows = history()[:11]
    rows[1]["codex_reasoning_items"] = [
        dict(
            type="reasoning",
            id="rs_a",
            encrypted_content="blob",
            summary=[dict(text="précis")],
        )
    ]
    rows.extend(tool_round(0)[:1])
    cache = {}
    flags = dict(current_issuer_kind="codex_backend", current_issuer_model="gpt-5.6")
    for i in range(10):
        if i == 1:
            rows.extend(tool_round(0)[1:])
            rows.extend(tool_round(0))
            rows[-2]["codex_reasoning_items"] = rows[1]["codex_reasoning_items"]
        if i == 2:
            rows[-2]["codex_reasoning_items"] = [
                dict(type="compaction", encrypted_content="checkpoint")
            ]
            flags["native_compaction_eligible"] = True
        if i == 3:
            rows.extend(tool_round(6))
        if i == 4:
            flags["replay_encrypted_reasoning"] = False
        if i == 5:
            flags.update(
                replay_encrypted_reasoning=True, native_compaction_eligible=False
            )
        if i == 6:
            rows[1]["codex_reasoning_items"][0]["_issuer_model"] = "gpt-5.6"
        if i == 7:
            flags["current_issuer_model"] = "gpt-5.4"
        if i == 8:
            rows[0]["content"] = [
                dict(type="image_url", image_url=dict(url="data:image/png;base64,YQ=="))
            ]
        if i == 9:
            rows[0]["content"][0]["image_url"]["url"] = "data:image/png;base64,Yg=="
        expected = convert(rows, **flags)
        actual = convert(rows, replay_cache=cache, **flags)
        assert json.dumps(actual) == json.dumps(expected)
        actual[0].clear()


def test_codex_stamped_injection_reuses_history(replay, monkeypatch):
    from agent import turn_context

    agent, _, _ = replay
    rows = history()[:15]
    user = dict(role="user", content="next", api_content="next with guidance")
    rows.append(user)
    rows.extend(tool_round(8))
    stamp = turn_context.stamped_reasoning_tokens
    visits = []

    def count(row):
        visits.append(row)
        return stamp(row)

    def build(note):
        visits.clear()
        messages, _ = turn_context.build_api_messages(
            agent,
            rows,
            current_turn_user_idx=15,
            ext_prefetch_cache="memory",
            plugin_user_context=note,
            moa_config=None,
            active_system_prompt="",
        )
        return messages

    monkeypatch.setattr(turn_context, "stamped_reasoning_tokens", count)
    build("guidance")[1]["tool_calls"].clear()
    rows.extend(tool_round(9))
    result = build("new guidance")
    assert result[1]["tool_calls"]
    assert result[15]["content"] == "next with guidance"
    assert len(visits) == 3
    user["api_content"] = "revised"
    assert build("more")[15]["content"] == "revised"
    del user["api_content"]
    for note in ("one", "two"):
        assert build(note)[15]["content"] == turn_context.compose_user_api_content(
            "next", "memory", note
        )


def test_codex_history_changed_during_projection(replay, monkeypatch):
    from agent import turn_context

    agent, _, _ = replay
    rows = history()[:19]
    price = turn_context.stamped_reasoning_tokens

    def adjust(row):
        if row.get("tool_call_id") == "call_0":
            rows[0]["content"] = "new message"
        return price(row)

    monkeypatch.setattr(turn_context, "stamped_reasoning_tokens", adjust)
    request(agent, rows)
    assert rows[0]["content"] == "new message"
    assert request(agent, rows)[0]["input"][0]["content"][0]["text"] == "new message"


@pytest.mark.parametrize("model", ["gpt-5.4", "gpt-6.3"])
def test_preflight_releases_converted_items_but_not_overrides(replay, monkeypatch, model):
    from agent import codex_responses_adapter as adapter

    agent, _, _ = replay
    agent.model = model
    rows = history()[:25]
    baseline = request(agent, rows)[0]
    captured = []
    original = adapter._preflight_codex_input_items
    handle = adapter._PREFLIGHT_ITEM_HANDLERS["function_call_output"]
    released = []

    def observe(items, **kwargs):
        captured.append(items)
        return original(items, **kwargs)

    def check(item, idx, ctx):
        released.append(captured[-1][idx - 1] is None)
        return handle(item, idx, ctx)

    monkeypatch.setattr(adapter, "_preflight_codex_input_items", observe)
    monkeypatch.setitem(adapter._PREFLIGHT_ITEM_HANDLERS, "function_call_output", check)
    assert request(agent, rows)[0] == baseline
    assert released and all(released)
    override = [{"role": "user", "content": "override"}]
    agent.request_overrides = {"input": override}
    result = request(agent, rows)[0]
    assert override == [{"role": "user", "content": "override"}]
    assert result["input"][-1]["content"] == "override"
    assert observe(baseline["input"], sanitize_harmony_tokens=True) == baseline["input"]


@pytest.mark.parametrize("native", [None, "on"])
def test_codex_owned_replay_only_allocates_new_items(replay, monkeypatch, native):
    from agent import codex_responses_adapter as adapter

    if native is None:
        monkeypatch.delenv("TALARIA_NATIVE_ROUND", raising=False)
    else:
        monkeypatch.setenv("TALARIA_NATIVE_ROUND", native)
    agent, _, _ = replay
    rows = history()
    cache = agent._codex_round_cache
    request(agent, rows)
    previous = cache["prompt_marker"]["replay"][2]
    allocated = []
    preflight = adapter._preflight_codex_input_items

    def observe(items, **kwargs):
        shared = sum(a is b for a, b in zip(previous, items))
        allocated.append(len(items) - shared)
        return preflight(items, **kwargs)

    monkeypatch.setattr(adapter, "_preflight_codex_input_items", observe)
    rows.extend(tool_round(200))
    packet = request(agent, rows)[0]
    assert allocated == [3]
    expected = json.dumps(packet["input"])
    packet["input"][0]["content"][0]["text"] = "hook edit"
    packet["input"][2]["arguments"] = "{}"
    assert json.dumps(request(agent, rows)[0]["input"]) == expected
    agent._force_ascii_payload = True
    request(agent, rows)
    agent._force_ascii_payload = False
    warm = request(agent, rows)
    agent._codex_round_cache = None
    assert warm == request(agent, rows)


def test_input_ownership_ends_on_error_and_restores_outer_attempt():
    from agent import codex_responses_adapter as adapter

    convert = adapter._chat_messages_to_responses_input
    preflight = adapter._preflight_codex_input_items
    rows = history()[:3]
    with adapter.consume_converted_input():
        with adapter.consume_converted_input():
            pass
        outer = convert(rows)
        with pytest.raises(ValueError, match="must be an object"):
            with adapter.consume_converted_input():
                inner = convert(rows)
                inner[0] = None
                preflight(inner)
        assert preflight(outer) and all(item is None for item in outer)
    standalone = convert(rows)
    assert preflight(standalone) and standalone == convert(rows)


def test_codex_replay_hook_does_not_alias_revision():
    from agent.codex_responses_adapter import (
        _chat_messages_to_responses_input as convert,
    )

    rows = history()[:11]
    rows[1]["codex_reasoning_items"] = [
        dict(type="reasoning", encrypted_content="blob", summary=[dict(text="first")])
    ]
    cache = {}
    result = convert(rows, replay_cache=cache)
    result[1]["summary"][0]["text"] = "second"
    rows[1]["codex_reasoning_items"][0]["summary"][0]["text"] = "second"
    assert convert(rows, replay_cache=cache) == convert(rows)


def test_codex_oversized_suffix_keeps_bounded_projection(replay, monkeypatch):
    from agent import codex_round, turn_context
    from agent import codex_responses_adapter as adapter

    agent, _, _ = replay
    rows = history()[:27]
    rows[-3]["content"] = "large" * 100000
    monkeypatch.setattr(codex_round, "_MAX_BYTES", 150000)
    request(agent, rows)
    priced = []
    calls = []
    stamp = turn_context.stamped_reasoning_tokens
    convert = adapter._replay_tool_call_items

    def observe(row):
        priced.append(row)
        return stamp(row)

    def render(row, **kwargs):
        calls.append(row)
        return convert(row, **kwargs)

    monkeypatch.setattr(turn_context, "stamped_reasoning_tokens", observe)
    monkeypatch.setattr(adapter, "_replay_tool_call_items", render)
    rows.extend(tool_round(14))
    actual = request(agent, rows)
    assert 1 <= len(priced) <= 5
    assert 1 <= len(calls) <= 3
    agent._codex_round_cache = None
    assert actual == request(agent, rows)


def test_post_tool_prune_prices_only_revised_rows(replay, monkeypatch):
    import random

    from agent import context_compressor as cc
    from agent.conversation_compression_feasibility import (
        _mark_checked,
        compression_route_identity,
    )
    from agent.turn_preflight import compress_after_tool_results
    from agent.usage_anchor import capture_usage_anchor

    agent, _, _ = replay
    rows = compressed_history(agent)
    compressor = agent.context_compressor
    compressor.bind_session_state(
        agent._session_db, agent.session_id, persistence=agent.persistence
    )
    compressor.proactive_prune_tokens = 100000
    compressor._proactive_prune_rearm_tokens = 900000
    _mark_checked(agent, compression_route_identity())
    agent._usage_anchor = capture_usage_anchor(
        205000, 350, rows, round_cache=agent._codex_round_cache
    )
    compressor.last_prompt_tokens = 205000
    rows.extend(tool_round(200))
    rows[-1]["content"] *= 20
    priced = []
    original = cc._estimate_msg_budget_tokens

    def price(row, *args, **kwargs):
        priced.append(row)
        return original(row, *args, **kwargs)

    def check():
        return compress_after_tool_results(
            agent,
            messages=rows,
            system_message=SYSTEM,
            user_message="Continue",
            active_system_prompt=SYSTEM,
            conversation_history=None,
            compression_attempts=0,
            max_compression_attempts=3,
            effective_task_id="task",
            final_response=None,
            turn_exit_reason=None,
            current_turn_user_idx=301,
        )

    monkeypatch.setattr(cc, "_estimate_msg_budget_tokens", price)
    assert check().messages is rows
    assert len(priced) == len(rows)
    priced.clear()
    assert check().messages is rows
    assert not priced
    rows.extend(tool_round(201))
    check()
    assert priced == rows[-2:]
    scans = []

    def scan(messages, **kwargs):
        scans.append(True)
        return messages, 0

    monkeypatch.setattr(compressor, "_prune_old_tool_results", scan)
    rng = random.Random(397)
    for index in range(128):
        row = rows[rng.randrange(1, 301, 2)]
        value = "x" * rng.randrange(1, 10000)
        if index % 4 == 0:
            row["tool_calls"][0]["function"]["arguments"] = value
        elif index % 4 == 1:
            row["codex_reasoning_items"] = [{"encrypted_content": value}]
        elif index % 4 == 2:
            row["api_content"] = value
        else:
            row["reasoning_details"] = [{"text": value}]
        budget = sum(map(original, rows))
        compressor._proactive_prune_rearm_tokens = budget + index % 2
        scans.clear()
        priced.clear()
        assert check().messages is rows
        assert bool(scans) == (index % 2 == 0)
        assert len(priced) <= 1


def test_appending_usage_anchor_encodes_only_new_rows(monkeypatch):
    from agent import usage_anchor

    rows = history()
    cache = {}
    capture = usage_anchor.capture_usage_anchor
    capture(205000, 350, rows, round_cache=cache)
    encoded = []
    dumps = json.dumps

    def observe(value, **kwargs):
        if type(value) is list:
            encoded.append(len(value))
        return dumps(value, **kwargs)

    monkeypatch.setattr(json, "dumps", observe)
    for step in range(3):
        rows.extend(tool_round(200 + step))
        expected = capture(205000, 350, rows)
        encoded.clear()
        assert capture(205000, 350, rows, round_cache=cache) == expected
        assert encoded == [2]
    rows[1]["tool_calls"][0]["function"]["arguments"] = "{}"
    rows.extend(tool_round(203))
    assert capture(205000, 350, rows, round_cache=cache) == capture(205000, 350, rows)


def test_usage_anchor_skips_unchanged_prefix_digest(monkeypatch):
    from agent import usage_anchor

    rows = history()
    cache = {}
    anchor = usage_anchor.capture_usage_anchor(205000, 350, rows, round_cache=cache)
    encoded = []
    dumps = json.dumps

    def encode(value, **kwargs):
        if type(value) is list:
            encoded.append(len(value))
        return dumps(value, **kwargs)

    monkeypatch.setattr(json, "dumps", encode)
    assert (
        usage_anchor.anchored_context_tokens(rows, anchor, round_cache=cache) == 205350
    )
    assert not encoded
    rows[1]["tool_calls"][0]["function"]["arguments"] = "{}"
    assert usage_anchor.anchored_context_tokens(rows, anchor, round_cache=cache) is None
    assert encoded == [len(rows)]


def test_prune_skips_unchanged_empty_scan(replay, monkeypatch):
    from agent.image_token_cost import image_cost_context

    agent, _, _ = replay
    rows = compressed_history(agent)
    compressor = agent.context_compressor
    compressor.proactive_prune_tokens = 100000
    compressor.proactive_prune_min_result_chars = 100000
    compressor.proactive_prune_min_reclaim_tokens = 900000
    scans = []
    original = compressor._prune_old_tool_results

    def scan(messages, **kwargs):
        scans.append(len(messages))
        return original(messages, **kwargs)

    monkeypatch.setattr(compressor, "_prune_old_tool_results", scan)

    def check():
        compressor.prune_tool_results_only(
            rows,
            current_tokens=205000,
            turn_start=301,
            round_cache=agent._codex_round_cache,
        )

    check()
    check()
    assert len(scans) == 1
    with image_cost_context(2500):
        check()
    assert len(scans) == 2
    check()
    assert len(scans) == 3
    rows[1]["tool_calls"][0]["function"]["arguments"] = "{}"
    check()
    assert len(scans) == 4
    compressor.proactive_prune_min_result_chars = 100
    check()
    check()
    assert len(scans) == 6


def test_estimate_reuses_wide_history_across_prompt_and_nested_edits(monkeypatch):
    from agent import codex_round, model_metadata

    rows = [{"role": "system", "content": "guidance"}, *history()[:81]]
    for row in rows:
        if row["role"] == "tool":
            row["content"] += "🔎" * 16000
    cache = {}
    visits = []
    price = model_metadata._estimate_message_tokens_cached

    def observe(row, cost):
        visits.append(row)
        return price(row, cost)

    def check():
        expected = model_metadata.estimate_messages_tokens_rough(rows)
        visits.clear()
        assert codex_round.estimate_messages(cache, rows, charge_stale_thinking=True) == expected

    monkeypatch.setattr(model_metadata, "_estimate_message_tokens_cached", observe)
    check()
    rows[0]["content"] += " updated" * 600
    rows[2]["tool_calls"][0]["function"]["arguments"] = "x" * 800
    rows.extend(tool_round(89))
    check()
    assert visits == [rows[0], rows[2], *rows[-2:]]
    check()
    assert not visits
    monkeypatch.setattr(codex_round, "_ESTIMATE_TEXT_BYTES", 1000)
    check()
    assert not cache["estimate"][1]
    rows[-3]["content"] = "changed"
    check()
    assert len(visits) == len(rows)

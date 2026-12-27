import json
import logging
import threading
import time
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
def replay(tmp_path, monkeypatch):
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
    data = b"".join(
        f"event: {e['type']}\ndata: {json.dumps(dict(e, sequence_number=i))}\n\n".encode()
        for i, e in enumerate(events())
    )

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            bodies.append(self.rfile.read(int(self.headers["content-length"])))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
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
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with openai.OpenAI(
                api_key="fixture",
                base_url=f"http://127.0.0.1:{server.server_port}/",
                http_client=build_keepalive_http_client(BASE),
                max_retries=0,
            ) as client:
                yield agent, client, bodies
        finally:
            server.shutdown()
            worker.join(5)
            agent.close()


def request(agent, rows):
    assembled = assemble_api_request(
        agent,
        messages=rows,
        current_turn_user_idx=0,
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

    def callback(text):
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
    assert result.status == "completed" and len(first) == 350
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

import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import ModuleType


BIRTHS_PER_WORKER_SECOND = 93 / 1200 / 9.4
INPUT_BYTES = 820_000
INPUT_TOKENS = 204_944
OUTPUT_TOKENS = 348
MODEL = "claude-sonnet-4-6"


def _json(value):
    return json.dumps(value, separators=(",", ":"))


def _sse_batches():
    words = (
        "The fixture verifies that each synthetic request crosses the replay boundary "
        "and returns a complete streaming response with consistent usage counts. "
    ).split()
    words = (words * OUTPUT_TOKENS)[:OUTPUT_TOKENS]
    usage = {
        "input_tokens": 1_024,
        "cache_read_input_tokens": INPUT_TOKENS - 1_024,
        "cache_creation_input_tokens": 0,
        "output_tokens": 0,
    }
    events = [
        {
            "type": "message_start",
            "message": {
                "type": "message",
                "id": "msg_calibration",
                "role": "assistant",
                "model": MODEL,
                "content": [],
                "usage": usage,
                "stop_reason": None,
                "stop_sequence": None,
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
    ]
    for i in range(0, OUTPUT_TOKENS, 6):
        text = " ".join(words[i : i + 6]) + (" " if i + 6 < OUTPUT_TOKENS else "")
        events.append(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": text},
            }
        )
    events.extend(
        [
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": OUTPUT_TOKENS},
            },
            {"type": "message_stop"},
        ]
    )
    return tuple(
        "".join(
            f"event: {e['type']}\ndata: {_json(e)}\n\n" for e in events[i : i + 8]
        ).encode()
        for i in range(0, len(events), 8)
    )


def _make_upstream(stream_seconds):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    batches = _sse_batches()
    size = sum(map(len, batches))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.path != "/v1/messages":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            if not INPUT_BYTES * 0.95 <= length <= INPUT_BYTES * 1.05:
                self.send_error(400, "unexpected fixture request size")
                return
            self.connection.settimeout(5)
            if len(self.rfile.read(length)) != length:
                self.send_error(400, "truncated fixture request")
                return
            with self.server.count_lock:
                self.server.requests += 1
                self.server.input_bytes += length
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(size))
            self.end_headers()
            start_at = time.monotonic()
            try:
                for i, batch in enumerate(batches):
                    delay = (
                        start_at
                        + stream_seconds * i / (len(batches) - 1)
                        - time.monotonic()
                    )
                    if delay > 0:
                        time.sleep(delay)
                    self.wfile.write(batch)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.count_lock = threading.Lock()
    server.requests = server.input_bytes = 0
    return server


def _native_cli():
    from http.client import HTTPConnection
    from urllib.parse import urlsplit

    def emit(frame):
        print(_json(frame), flush=True)

    history = []
    for line in sys.stdin:
        frame = json.loads(line)
        history.append({"role": frame["type"], "content": frame["message"]["content"]})
        if frame["type"] == "assistant":
            continue
        if frame.get("shouldQuery") is False:
            emit({"type": "result", "num_turns": 0, "is_error": False})
            continue
        break
    else:
        raise RuntimeError("native fixture received no query")

    args = sys.argv
    model = args[args.index("--model") + 1]
    system = Path(args[args.index("--system-prompt-file") + 1]).read_text(
        encoding="utf-8"
    )
    settings = json.loads(
        Path(args[args.index("--settings") + 1]).read_text(encoding="utf-8")
    )
    extra = json.loads(settings["env"]["CLAUDE_CODE_EXTRA_BODY"])
    payload = _json(
        {**extra, "model": model, "system": system, "stream": True, "messages": history}
    ).encode()
    address = urlsplit(os.environ["ANTHROPIC_BASE_URL"])
    if (
        address.scheme != "http"
        or address.hostname != "127.0.0.1"
        or not address.path.startswith("/admit/")
    ):
        raise RuntimeError("native fixture requires a loopback admission relay")
    emit({"type": "system", "subtype": "init", "model": model})
    conn = HTTPConnection("127.0.0.1", address.port, timeout=5)
    try:
        conn.request(
            "POST",
            address.path + "/v1/messages",
            payload,
            {"Content-Type": "application/json"},
        )
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(
                    f"fixture admission rejected request: {response.status}"
                )
            message = None
            text = []
            while line := response.readline():
                if not line.startswith(b"data: "):
                    continue
                event = json.loads(line[6:])
                kind = event["type"]
                if kind == "message_start":
                    message = event["message"]
                elif kind == "content_block_delta":
                    text.append(event["delta"]["text"])
                elif kind == "message_delta":
                    message.update(event["delta"])
                    message["usage"].update(event["usage"])
                emit({"type": "stream_event", "event": event})
    finally:
        conn.close()
    message["content"] = [{"type": "text", "text": "".join(text)}]
    emit({"type": "assistant", "message": message})
    emit(
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "num_turns": 1,
            "usage": message["usage"],
            "result": message["content"][0]["text"],
        }
    )


_sdk_lock = threading.Lock()
_native = threading.local()


def _load_sdk(root):
    root = Path(root).resolve(strict=True)
    name = f"_calibration_directsdk_{abs(hash(root))}"
    with _sdk_lock:
        if sdk := sys.modules.get(name + ".directsdk"):
            return sdk
        package = ModuleType(name)
        package.__path__ = [str(root)]
        sys.modules[name] = package
        sdk = importlib.import_module(name + ".directsdk")
        spawn = sdk.Request.spawn

        def counted_spawn(request, command, **kwargs):
            child = spawn(request, command, **kwargs)
            _native.children.append((child, request.admission))
            return child

        sdk.Request.spawn = counted_spawn
        return sdk


def _history():
    fixture = (
        "2026-12-27T00:00:00Z replay INFO request finished; phase=fixture "
        "result=success bytes=100 stream=synthetic elapsed_ms=24\n"
    )
    block_size = INPUT_BYTES // 8
    block = (fixture * (block_size // len(fixture) + 1))[:block_size]
    messages = [
        {
            "role": "system",
            "content": "Analyze the synthetic calibration records without using tools.",
        }
    ]
    for i in range(8):
        messages.extend(
            [
                {"role": "user", "content": f"Part {i + 1}:\n" + block},
                {
                    "role": "assistant",
                    "content": f"Synthetic records part {i + 1} received.",
                },
            ]
        )
    return messages


class _Replay:
    def __init__(
        self, workers, duration, scratch, start_at, directsdk_root, stream_seconds
    ):
        self.scheduled = round(BIRTHS_PER_WORKER_SECOND * workers * duration)
        self.duration = duration
        self.halt = threading.Event()
        self.lock = threading.Lock()
        self.active = set()
        self.turns = []
        self.missed = 0
        self.server = self.server_thread = self.scheduler = self.client = None
        self.stats = None
        if self.scheduled:
            sdk = _load_sdk(directsdk_root)
            home = Path(scratch).resolve() / "native-home"
            home.mkdir(parents=True, exist_ok=True)
            self.history = _history()
            self.server = _make_upstream(stream_seconds)
            self.server_thread = threading.Thread(
                target=self.server.serve_forever, name="calibration-claude-upstream"
            )
            self.server_thread.start()
            self.client = sdk.Client(
                command=[
                    sys.executable,
                    "-I",
                    str(Path(__file__).resolve()),
                    "--native-fixture",
                ],
                env={
                    "PATH": os.defpath,
                    "HOME": str(home),
                    "CLAUDE_CONFIG_DIR": str(home / ".claude"),
                    "LANG": "C.UTF-8",
                    "USER": "calibration",
                },
                timeout=5,
            )
            self.client.env["ANTHROPIC_BASE_URL"] = (
                f"http://127.0.0.1:{self.server.server_port}"
            )
        self.start_at = time.monotonic() if start_at is None else start_at
        self.end_at = self.start_at + duration
        if self.scheduled:
            self.scheduler = threading.Thread(
                target=self._schedule, name="calibration-claude-schedule"
            )
            self.scheduler.start()

    def _schedule(self):
        spacing = self.duration / self.scheduled
        for i in range(self.scheduled):
            due = self.start_at + (i + 0.5) * spacing
            if self.halt.wait(max(0, due - time.monotonic())):
                break
            now = time.monotonic()
            if now >= self.start_at + (i + 1) * spacing:
                self.missed += 1
                continue
            turn = {"started_at": now, "due": due}
            thread = threading.Thread(
                target=self._turn, args=(i, turn), name="calibration-claude-turn"
            )
            with self.lock:
                self.turns.append(turn)
                self.active.add(thread)
            thread.start()

    def _turn(self, i, turn):
        _native.children = []
        chunks = 0
        output_tokens = 0
        input_tokens = 0
        error = None
        reaped = 0
        try:
            messages = [
                *self.history,
                {"role": "user", "content": f"Summarize replay turn {i + 1}."},
            ]
            stream = self.client.create(
                model=MODEL,
                messages=messages,
                stream=True,
                max_tokens=512,
                hermes_auxiliary=True,
            )
            try:
                for chunk in stream:
                    chunks += bool(chunk.choices[0].delta.content)
                    if chunk.usage:
                        output_tokens = chunk.usage.completion_tokens
                        input_tokens = chunk.usage.prompt_tokens
                        if chunk.usage.native_admission.upstream_requests != 1:
                            raise RuntimeError(
                                "fixture did not complete exactly one upstream admission"
                            )
            finally:
                stream.close()
            if (
                not chunks
                or output_tokens != OUTPUT_TOKENS
                or input_tokens != INPUT_TOKENS
            ):
                raise RuntimeError(
                    f"incomplete fixture stream ({chunks} text chunks, {input_tokens} in, {output_tokens} out)"
                )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            if len(_native.children) != 1 and error is None:
                error = f"expected one native subprocess, got {len(_native.children)}"
            for child, admission in _native.children:
                try:
                    status = child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    child.kill()
                    status = child.wait()
                    if error is None:
                        error = "native fixture did not exit promptly"
                reaped += 1
                if status and error is None:
                    error = f"native fixture exited with status {status}"
                admission.thread.join(timeout=5)
                if admission.thread.is_alive() and error is None:
                    error = "admission thread did not stop"
            with self.lock:
                turn.update(
                    done_at=time.monotonic(),
                    subprocesses=len(_native.children),
                    reaped=reaped,
                    chunks=chunks,
                    output_tokens=output_tokens,
                    input_tokens=input_tokens,
                    error=error,
                )
                self.active.discard(threading.current_thread())

    def stop(self):
        if self.stats is not None:
            return self.stats
        cutoff = min(time.monotonic(), self.end_at)
        self.halt.set()
        if self.scheduler is not None:
            self.scheduler.join()
            with self.lock:
                pending = tuple(self.active)
            for thread in pending:
                thread.join()
            self.client.close()
            self.server.shutdown()
            self.server_thread.join()
            self.server.server_close()
        failures = [turn["error"] for turn in self.turns if turn["error"]]
        self.stats = {
            "scheduled": self.scheduled,
            "launched": len(self.turns),
            "completed": len(self.turns) - len(failures),
            "failed": len(failures),
            "missed": self.missed,
            "drained": sum(turn["done_at"] > cutoff for turn in self.turns),
            "completed_in_window": sum(
                turn["done_at"] <= cutoff and not turn["error"] for turn in self.turns
            ),
            "subprocesses": sum(turn["subprocesses"] for turn in self.turns),
            "reaped": sum(turn["reaped"] for turn in self.turns),
            "input_bytes": self.server.input_bytes if self.server else 0,
            "upstream_requests": self.server.requests if self.server else 0,
            "input_tokens": sum(turn["input_tokens"] for turn in self.turns),
            "output_tokens": sum(turn["output_tokens"] for turn in self.turns),
            "text_chunks": sum(turn["chunks"] for turn in self.turns),
            "max_birth_lateness_s": max(
                (turn["started_at"] - turn["due"] for turn in self.turns), default=0
            ),
            "max_turn_s": max(
                (turn["done_at"] - turn["started_at"] for turn in self.turns), default=0
            ),
            "errors": failures[:5],
        }
        return self.stats


def start(
    workers,
    duration=1200.0,
    *,
    scratch="/w/claude",
    start_at=None,
    directsdk_root="/directsdk",
    stream_seconds=0.12,
):
    """Start a fixed monotonic window of cold native CLI turns, one per centered slot."""
    if not math.isfinite(workers) or workers < 0:
        raise ValueError("workers must be finite and nonnegative")
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be finite and positive")
    if start_at is not None and not math.isfinite(start_at):
        raise ValueError("start_at must be a finite monotonic timestamp")
    if not math.isfinite(stream_seconds) or not 0 <= stream_seconds < 5:
        raise ValueError(
            "stream_seconds must be finite, nonnegative, and below the replay timeout"
        )
    return _Replay(workers, duration, scratch, start_at, directsdk_root, stream_seconds)


def stop(peer):
    """Cancel future births and drain admitted turns; return counts, including late finishes."""
    return peer.stop()


if __name__ == "__main__" and sys.argv[1:2] == ["--native-fixture"]:
    _native_cli()

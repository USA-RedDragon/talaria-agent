"""Bound device kernel. The exec stream carries one ordered exchange at a time."""
from __future__ import annotations

import json
import os
import secrets
import selectors
import shlex
import threading
import time

from tools.code_execution_rpc import _default_dispatch, _handle_rpc_request, _rpc_token_ok
from tools.code_kernel import RUNNER_CELL_SOURCE
from tools.thread_context import propagate_context_to_thread

_FRAME_LIMIT = 4 << 20

_RUNNER = r'''
import contextlib, io, json, os, queue, signal, sys, tempfile, threading, time, traceback, types, weakref

reader = os.fdopen(os.dup(0), "rb")
writer = os.fdopen(os.dup(1), "wb")
with open(os.devnull, "r+b") as sink:
    for fd in (0, 1, 2):
        os.dup2(sink.fileno(), fd)

incoming = queue.Queue(maxsize=2)

def read_input():
    while True:
        line = reader.readline(LIMIT + 1)
        incoming.put(line)
        if not line or len(line) > LIMIT:
            return

def receive(timeout):
    line = incoming.get(timeout=timeout)
    if not line or len(line) > LIMIT:
        raise EOFError
    return json.loads(line)

def send(**frame):
    frame.update(token=token, id=cell)
    line = json.dumps(frame, separators=(",", ":")).encode() + b"\n"
    if len(line) > LIMIT:
        raise ValueError("kernel frame too large")
    writer.write(line)
    writer.flush()

lock = threading.Lock()
stale = weakref.WeakSet()

def call(tool, args):
    global seq
    with lock:
        if not cell or threading.current_thread() in stale:
            raise RuntimeError("tool call outside active cell")
        seq += 1
        send(kind="call", seq=seq, tool=tool, args=args)
        reply = receive(300)
        if (reply["kind"], reply["token"], reply["id"], reply["seq"]) != ("reply", token, cell, seq):
            raise RuntimeError("bad kernel response")
        result = json.loads(reply["result"])
        if isinstance(result, str):
            try:
                return json.loads(result)
            except ValueError:
                pass
        return result

threading.Thread(target=read_input, daemon=True).start()
writer.write(b'{"kind":"hello"}\n')
writer.flush()
config = receive(30)
token, cell = config["token"], None
if config["tz"]:
    os.environ["TZ"] = config["tz"]
    if hasattr(time, "tzset"):
        time.tzset()
module = sys.modules["hermes_tools"] = types.ModuleType("hermes_tools")
module._call = call
exec(config["stubs"], vars(module))
def terminate(*_args):
    try:
        os.chdir(os.path.dirname(path))
        work.cleanup()
    finally:
        os._exit(0)

work = tempfile.TemporaryDirectory(prefix="hermes_rkernel_")
with work as path:
    signal.signal(signal.SIGTERM, terminate)
    os.chdir(path)
    os.environ["HERMES_KERNEL_DIR"] = path
    send(kind="ready")
    count = 0
    while True:
        try:
            request = receive(config["idle"])
        except (queue.Empty, EOFError):
            break
        if request["kind"] != "cell" or request["token"] != token:
            break
        count += 1
        cell, seq = request["id"], 0
        payload, _ = run_cell(request, count)
        with lock:
            stale.update(t for t in threading.enumerate() if t is not threading.current_thread())
            send(kind="result", payload=payload)
            cell = None
        if payload["status"] == "exit":
            break
    os.chdir(os.path.dirname(path))
'''


def open_channel(env, binding):
    from tools.code_execution_tool import MAX_STDOUT_BYTES
    source = f"LIMIT = {_FRAME_LIMIT}\n_CAPTURE_LIMIT = {MAX_STDOUT_BYTES}\nimport os\n" + RUNNER_CELL_SOURCE + _RUNNER
    return env.open_kernel_channel("exec python3 -u -B -c " + shlex.quote(source), binding)


def _read(channel, deadline):
    data = bytearray()
    with selectors.DefaultSelector() as selector:
        with os.fdopen(os.dup(channel.stdout.fileno()), "rb", buffering=0) as pipe:
            selector.register(pipe, selectors.EVENT_READ)
            while len(data) <= _FRAME_LIMIT:
                left = deadline - time.monotonic()
                if left <= 0 or not selector.select(left):
                    raise TimeoutError
                chunk = pipe.read(65536)
                if not chunk:
                    raise EOFError
                data.extend(chunk)
                if b"\n" in chunk:
                    if len(data) > _FRAME_LIMIT or data.count(b"\n") != 1 or not data.endswith(b"\n"):
                        break
                    return json.loads(data)
    raise ValueError("invalid kernel frame")


def run_channel_cell(kernel, code, *, timeout, idle_exit, sandbox_tools, max_tool_calls,
                     task_env_id, session_id, turn_id, conversation_id, counter, log):
    from tools import interrupt
    from tools.code_execution_tool import generate_hermes_tools_module, get_timezone_name

    channel, token = kernel.channel, kernel.rpc_token
    deadline = time.monotonic() + timeout
    cell = secrets.token_hex(16)
    done = threading.Event()
    stopped = threading.Event()
    answer = []
    parent = threading.get_ident()
    acting = interrupt.acting_for_tid.get()

    def remaining():
        left = deadline - time.monotonic()
        if left <= 0 or stopped.is_set():
            raise TimeoutError
        return left

    def send(**frame):
        line = json.dumps(dict(frame, token=token), separators=(",", ":")) + "\n"
        if len(line) > _FRAME_LIMIT:
            raise ValueError("kernel frame too large")
        channel.send(line, timeout=remaining())

    def exchange():
        if not kernel.execution_count:
            if _read(channel, deadline) != {"kind": "hello"}:
                raise ValueError("invalid kernel hello")
            send(kind="init", idle=idle_exit, tz=get_timezone_name(),
                 stubs=generate_hermes_tools_module(list(sandbox_tools), transport="channel"))
            ready = _read(channel, deadline)
            if ready.get("kind") != "ready" or not _rpc_token_ok(ready, token):
                raise ValueError("invalid kernel ready")
        send(kind="cell", id=cell, code=code)
        seq = 1
        dispatch = _default_dispatch(task_env_id, session_id, turn_id, conversation_id)
        while True:
            frame = _read(channel, deadline)
            remaining()
            if not _rpc_token_ok(frame, token) or frame.get("id") != cell:
                raise ValueError("invalid kernel authority")
            if kernel.env.kernel_binding(timeout=remaining()) != kernel.binding:
                raise ValueError("kernel binding changed")
            if frame.get("kind") == "result":
                payload = frame["payload"]
                if (payload.get("id") != cell or payload.get("execution_count") != kernel.execution_count + 1
                        or payload.get("status") not in ("ok", "exit", "error")
                        or not all(isinstance(payload.get(k), str) for k in ("stdout", "stderr", "traceback"))):
                    raise ValueError("invalid cell result")
                return payload["status"], payload
            if (frame.get("kind") != "call" or type(frame.get("seq")) is not int or frame["seq"] != seq
                    or not isinstance(frame.get("args"), dict) or not isinstance(frame.get("tool"), str)):
                raise ValueError("invalid tool request")
            remaining()
            result = _handle_rpc_request(
                frame, allowed_tools=sandbox_tools, tool_call_counter=counter, max_tool_calls=max_tool_calls,
                dispatch=dispatch, tool_call_log=log, call_start=time.monotonic(), where="device kernel",
            )
            send(kind="reply", id=cell, seq=seq, result=result)
            seq += 1

    def worker():
        interrupt.acting_for_tid.set(acting or parent)
        try:
            answer.append(exchange())
        except TimeoutError:
            answer.append(("timeout", {}))
        except Exception:
            answer.append(("protocol-error", {}))
        finally:
            done.set()

    remove = interrupt.add_waker((parent, acting), done.set)
    try:
        if interrupt.is_interrupted():
            return "interrupted", {}
        threading.Thread(target=propagate_context_to_thread(worker), daemon=True).start()
        while not answer:
            done.clear()
            if interrupt.is_interrupted():
                return "interrupted", {}
            if not answer and not done.wait(max(0, deadline - time.monotonic())):
                return "timeout", {}
        return answer[0]
    finally:
        stopped.set()
        remove()

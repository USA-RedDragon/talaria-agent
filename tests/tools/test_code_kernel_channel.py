import json
import subprocess
import threading

import pytest

from tools import code_execution_tool as execution
from tools import code_kernel_remote as remote


class Pipe:
    def __init__(self, command, cwd):
        self.proc = subprocess.Popen(
            ["bash", "-c", command], cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        self.stdout = self.proc.stdout
        self.sent = []

    def send(self, data, *, timeout):
        assert timeout > 0
        self.sent.append(json.loads(data))
        self.proc.stdin.write(data.encode())
        self.proc.stdin.flush()

    def poll(self):
        return self.proc.poll()

    def close(self):
        self.proc.terminate()
        self.proc.wait(timeout=3)
        self.proc.stdin.close()
        self.stdout.close()


class Router:
    def __init__(self, cwd):
        self.cwd = cwd
        self.binding = ("lane", "generation", "device", "user")
        self.commands = []
        self.channels = []

    def kernel_binding(self, timeout=0):
        return self.binding

    def open_kernel_channel(self, command, binding):
        assert binding == self.binding
        channel = Pipe(command, self.cwd)
        self.channels.append(channel)
        return channel

    def execute(self, command, **kwargs):
        self.commands.append(command)
        raise AssertionError("unexpected shell execution")


@pytest.fixture
def router(tmp_path, monkeypatch):
    env = Router(tmp_path)
    monkeypatch.setattr(execution, "_get_or_create_env", lambda task: (env, "device"))
    monkeypatch.setattr(execution, "_load_config", lambda: {"timeout": 5, "max_tool_calls": 2})
    yield env
    remote.shutdown_all_remote_kernels()


def cell(code, turn="one", reset=False):
    return json.loads(execution._execute_remote(
        code, "task", ["read_file"], reset=reset,
        session_id="lane", turn_id=turn, conversation_id="conv",
    ))


def test_one_channel_multiple_cells_and_fresh_authority(router, monkeypatch):
    calls = []

    def dispatch(name, args, **kwargs):
        calls.append((name, args["path"], kwargs))
        return json.dumps({"text": kwargs["turn_id"] + args["path"]})

    monkeypatch.setattr("model_tools.handle_function_call", dispatch)
    first = cell("from hermes_tools import read_file; x = read_file('α'); print(x['text'])")
    assert first["status"] == "success", first
    assert first["output"].strip() == "oneα"
    second = cell("print(x['text'], read_file('β')['text'], read_file('γ')['text']); "
                  "print(read_file('δ')['error'])", "two")
    assert second["kernel"]["execution_count"] == 2
    assert second["kernel"]["reused"]
    assert second["output"].startswith("oneα twoβ twoγ\nTool call limit reached")
    assert second["tool_calls_made"] == 2
    assert calls == [("read_file", path, {"task_id": "task", "session_id": "lane", "turn_id": turn,
                                         "conversation_id": "conv"})
                     for path, turn in [("α", "one"), ("β", "two"), ("γ", "two")]]
    assert not router.commands
    assert len(router.channels) == 1


def test_interrupt_wakes_cell_and_loses_kernel(router, monkeypatch):
    from tools import interrupt
    caller = threading.get_ident()
    release = threading.Event()
    observed = threading.Event()

    def dispatch(*args, **kwargs):
        interrupt.set_interrupt(True, caller)
        if interrupt.is_interrupted():
            observed.set()
        release.wait(3)
        return '{}'

    monkeypatch.setattr("model_tools.handle_function_call", dispatch)
    try:
        result = cell("from hermes_tools import read_file; read_file('during')")
        assert result["status"] == "interrupted"
        assert observed.wait(1)
        assert result["kernel"]["state_lost"]
        assert router.channels[0].poll() is not None
    finally:
        release.set()
        interrupt.clear_current_thread_interrupt()
    assert not cell("print(1)")["kernel"]["reused"]


def test_timeout_discards_without_replay(router, monkeypatch):
    assert cell("x = 17")["status"] == "success"
    monkeypatch.setattr(execution, "_load_config", lambda: {"timeout": 0.15})
    result = cell("import time; time.sleep(10)")
    assert result["status"] == "timeout"
    assert result["kernel"]["state_lost"]
    assert router.channels[0].poll() is not None
    assert not router.commands


def test_disconnect_and_ambiguous_send_do_not_replay(router, monkeypatch):
    assert cell("x = 17")["status"] == "success"
    pipe = router.channels[0]
    send = pipe.send

    def lose_ack(*args, **kwargs):
        send(*args, **kwargs)
        raise ConnectionError("connection lost")

    monkeypatch.setattr(pipe, "send", lose_ack)
    result = cell("print(x)")
    assert result["status"] == "error"
    assert result["kernel"]["state_lost"]
    assert [f.get("code") for f in pipe.sent if f["kind"] == "cell"] == ["x = 17", "print(x)"]
    assert not router.commands
    assert not cell("print(1)")["kernel"]["reused"]
    router.channels[-1].close()
    result = cell("print(2)")
    assert result["kernel"]["state_lost"]
    assert result["status"] == "success"


@pytest.mark.parametrize("field", ["token", "id", "seq"])
def test_invalid_authority_or_order_never_dispatches(router, monkeypatch, field):
    from tools import code_kernel_channel as wire
    calls = []
    monkeypatch.setattr("model_tools.handle_function_call", lambda *a, **kw: calls.append(a))
    read = wire._read

    def corrupt(*args):
        frame = read(*args)
        if frame["kind"] == "call":
            frame[field] = 0
        return frame

    monkeypatch.setattr(wire, "_read", corrupt)
    result = cell("from hermes_tools import read_file; read_file('a')")
    assert result["status"] == "error"
    assert result["kernel"]["state_lost"]
    assert not calls and not router.commands


def test_interleaved_owner_scopes_and_reset(router):
    assert cell("x = 17")["status"] == "success"
    old = router.binding
    router.binding = ("child", *old[1:])
    assert cell("print('x' in globals())")["output"].strip() == "False"
    router.binding = old
    assert cell("print(x)")["output"].strip() == "17"
    result = cell("print('x' in globals())", reset=True)
    assert result["output"].strip() == "False"
    assert result["kernel"]["state_reset"]


def test_late_tool_from_previous_thread_has_no_new_cell_authority(router, monkeypatch):
    calls = []
    monkeypatch.setattr("model_tools.handle_function_call", lambda *a, **kw: calls.append(a))
    first = cell("""import threading
from hermes_tools import read_file
gate = threading.Event()
def late():
    gate.wait(3)
    try:
        read_file('old')
    except RuntimeError:
        print('refused')
t = threading.Thread(target=late)
t.start()""")
    assert first["status"] == "success"
    result = cell("gate.set(); t.join()")
    assert result["output"].strip() == "refused"
    assert not calls


def test_shutdown_during_open_never_publishes_a_cell(router, monkeypatch):
    opening = router.open_kernel_channel

    def closing(command, binding):
        remote.shutdown_all_remote_kernels()
        return opening(command, binding)

    monkeypatch.setattr(router, "open_kernel_channel", closing)
    result = cell("print('must not run')")
    assert result["status"] == "error"
    assert not router.channels[0].sent
    assert router.channels[0].poll() is not None
    assert not remote._REMOTE_KERNELS


def test_bad_result_ends_the_stream(router, monkeypatch):
    from tools import code_kernel_channel as wire
    read = wire._read

    def corrupt(*args):
        frame = read(*args)
        if frame["kind"] == "result":
            frame["payload"]["status"] = "impossible"
        return frame

    monkeypatch.setattr(wire, "_read", corrupt)
    result = cell("print('sent')")
    assert result["kernel"]["state_lost"]
    assert not router.commands


def test_runner_retirement_removes_its_private_directory(router):
    from pathlib import Path
    result = cell("import os; print(os.getcwd())")
    directory = Path(result["output"].strip())
    assert directory.name.startswith("hermes_rkernel_") and directory.is_dir()
    remote.shutdown_all_remote_kernels()
    assert not directory.exists()


def test_rebind_while_receiving_a_result_drops_the_old_output(router, monkeypatch):
    from tools import code_kernel_channel as wire
    read = wire._read

    def change_owner(*args):
        frame = read(*args)
        if frame["kind"] == "result":
            router.binding = ("new", *router.binding[1:])
        return frame

    monkeypatch.setattr(wire, "_read", change_owner)
    result = cell("print('old session')")
    assert result["status"] == "error"
    assert "old session" not in result["output"]
    assert router.channels[0].poll() is not None

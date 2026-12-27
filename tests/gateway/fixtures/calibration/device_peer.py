import asyncio
import codecs
from collections import Counter
from contextlib import contextmanager, suppress
from dataclasses import dataclass
import importlib.util
import json
import os
from pathlib import Path
import re
import selectors
import signal
import socket
import subprocess
import sys
import threading
import zlib


TOOLSETS = ("terminal", "file", "code_execution")
_DEVICE_ID = "calibration-device"
_DEV_TOKEN = "synthetic-calibration-device-only"
_ROUTE = "/api/plugins/device/ws"
_FIXTURE_MARKER = "calibration-device-fixture"
_LOG_NAME = "telemetry.log"
_LOG_ROWS = 768
_TOOL_CODE = """import json
from hermes_tools import read_file, search_files, terminal

sample_id, offset, shard = __SAMPLE__
sample = read_file(path="telemetry.log", offset=offset, limit=6)
warnings = search_files(pattern=f"WARN.*shard=sample-{shard}", path="telemetry.log", limit=6)
size = terminal(command=f"printf 'calibration-shell-rpc-sample:%s ' '{sample_id}'; wc -l < telemetry.log")
for response in (sample, warnings, size):
    if response.get("error"):
        raise RuntimeError(response["error"])
assert "calibration-device-fixture" in sample["content"], sample
assert len(warnings["matches"]) == 6, warnings
assert size["exit_code"] == 0, size
print(json.dumps({"marker": "calibration-execute-code", "sample": sample_id, "warnings": len(warnings["matches"]),
                  "lines": int(size["output"].split()[-1])}))
"""


def _sample(sample_id):
    if sample_id is None:
        return "", 1, 0
    if not isinstance(sample_id, str) or not re.fullmatch(
        r"[a-zA-Z0-9_-]{1,64}", sample_id
    ):
        raise ValueError("sample_id must be an alphanumeric fixture identifier")
    if match := re.fullmatch(r"\d+_(\d+)_(\d+)", sample_id):
        index = int(match[1]) * 8 + int(match[2])
    else:
        index = zlib.crc32(sample_id.encode("ascii"))
    return sample_id, 1 + index % (_LOG_ROWS - 96), index % 7


def tool_calls(case, process_id=None, *, sample_id=None):
    sample_id, offset, shard = _sample(sample_id)
    if case == "terminal":
        return [
            (
                "terminal",
                {
                    "command": f"printf 'calibration-terminal:%s\\n' '{sample_id}'; pwd; "
                    f"awk 'NR >= {offset} && NR < {offset + 97}' telemetry.log"
                },
            )
        ]
    if case == "read_file":
        return [("read_file", {"path": _LOG_NAME, "offset": offset, "limit": 48})]
    if case == "execute_code":
        return [
            (
                "execute_code",
                {
                    "code": _TOOL_CODE.replace(
                        "__SAMPLE__", repr((sample_id, offset, shard))
                    )
                },
            )
        ]
    if case == "process_start":
        return [
            (
                "terminal",
                {
                    "command": f"printf 'calibration-process-start:%s\\n' '{sample_id}'; sleep 2.25; "
                    "printf 'calibration-process-done\\n'",
                    "background": True,
                },
            )
        ]
    if case == "process_wait" and isinstance(process_id, str) and process_id:
        return [
            (
                "process_manage",
                {"action": "wait", "session_id": process_id, "timeout": 12},
            )
        ]
    raise ValueError(f"unknown or incomplete device case: {case!r}")


def verify_result(case, result):
    result = json.loads(result) if isinstance(result, str) else result
    if not isinstance(result, dict) or result.get("error"):
        raise AssertionError((case, result))
    output = result.get("output", "")
    if case == "terminal":
        assert result.get("exit_code") == 0 and "calibration-terminal" in output, result
        assert _FIXTURE_MARKER in output and output.count("row=") >= 90, result
    elif case == "read_file":
        assert _FIXTURE_MARKER in result.get("content", ""), result
    elif case == "execute_code":
        assert (
            result.get("status") == "success" and result.get("tool_calls_made") == 3
        ), result
        assert not result.get("tool_errors"), result
        summary = json.loads(output.strip())
        assert (
            summary["marker"] == "calibration-execute-code" and summary["warnings"] == 6
        ), result
        assert summary["lines"] == _LOG_ROWS + 1 and isinstance(
            summary["sample"], str
        ), result
    elif case == "process_start":
        assert result.get("session_id"), result
    elif case == "process_wait":
        assert result.get("status") == "exited" and result.get("exit_code") == 0, result
        assert (
            "calibration-process-start" in output
            and "calibration-process-done" in output
        ), result
    else:
        raise ValueError(f"unknown device case: {case!r}")
    return result


def _fixture_log():
    lines = [f"{_FIXTURE_MARKER} service=sample-collector environment=replay"]
    for row in range(_LOG_ROWS):
        level = "WARN" if row % 11 == 0 else "INFO"
        lines.append(
            f"2026-12-27T03:{row // 60:02d}:{row % 60:02d}Z {level} "
            f"row={row:04d} shard=sample-{row % 7} source={_FIXTURE_MARKER} elapsed_ms={17 + row % 23} "
            f"queue_depth={row % 13} state={'retry' if level == 'WARN' else 'complete'}"
        )
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class DevicePeer:
    root: Path
    placeholder: Path
    _core: object

    def bind(self, session_id):
        if not isinstance(session_id, str) or not re.fullmatch(
            r"[A-Za-z0-9_.-]+", session_id
        ):
            raise ValueError("a synthetic Hermes session ID is required")
        work = self.root / "projects" / f"session-{session_id}"
        work.mkdir(mode=0o700, exist_ok=True)
        (work / _LOG_NAME).write_text(_fixture_log(), encoding="utf-8")
        return self._core.hub().bind(session_id, _DEVICE_ID, str(work), operator=True)

    tool_calls = staticmethod(tool_calls)

    def wire_counts(self):
        with (self.root / "wire.log").open(encoding="ascii") as journal:
            return dict(Counter(line.strip() for line in journal))


def _ensure_offline():
    if {name for _, name in socket.if_nameindex()} != {"lo"}:
        raise RuntimeError(
            "the calibration device requires a private loopback-only namespace"
        )


def _private_path(path):
    path = Path(path).resolve()
    if not path.is_relative_to("/w") or path == Path("/w"):
        raise ValueError(
            f"calibration state must be inside the sandbox scratch mount: {path}"
        )
    return path


@contextmanager
def install(scratch_path):
    _ensure_offline()
    from fastapi import FastAPI
    import uvicorn
    import hermes_yaml as yaml
    from hermes_cli.plugins import discover_plugins, get_plugin_manager
    from hermes_constants import get_hermes_home

    scratch = _private_path(scratch_path)
    home = _private_path(get_hermes_home())
    root, placeholder = scratch / "remote", scratch / "placeholder"
    for path in (root / "home", root / "tmp", root / "projects", placeholder):
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
    manifest = Path("/plugin/device/plugin.yaml")
    if not manifest.is_file():
        raise RuntimeError(f"actual Talaria device plugin not mounted: {manifest}")
    plugin_link = home / "plugins" / "device"
    plugin_link.parent.mkdir(parents=True, exist_ok=True)
    plugin_link.symlink_to(manifest.parent, target_is_directory=True)
    config_file = home / "config.yaml"
    original = config_file.read_bytes() if config_file.exists() else None
    manager = get_plugin_manager()
    try:
        config = yaml.safe_load(original) if original else {}
        config = config or {}
        config.setdefault("terminal", {})["backend"] = "device"
        plugins = config.setdefault("plugins", {})
        plugins["enabled"] = list(
            dict.fromkeys([*plugins.get("enabled", []), "device"])
        )
        entry = plugins.setdefault("entries", {}).setdefault("device", {})
        entry["granted_capabilities"] = list(
            dict.fromkeys([*entry.get("granted_capabilities", []), "tools.override"])
        )
        settings = entry.setdefault("settings", {})
        settings.update(
            backend_id="calibration",
            placeholder=str(placeholder),
            fallback="local",
            grace_seconds=0,
            reconnect_wait_seconds=0.2,
            dev_static_tokens=True,
            devices={_DEVICE_ID: {"token": _DEV_TOKEN}},
        )
        config_file.write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
        )
        discover_plugins()

        def device_registration():
            return next(
                (
                    plugin
                    for plugin in manager.list_plugins()
                    if plugin["name"] == "device"
                ),
                {},
            )

        loaded = device_registration()
        if not loaded.get("enabled"):
            discover_plugins(force=True)
            loaded = device_registration()
        core = sys.modules.get("hermes_device_core")
        if not loaded.get("enabled") or core is None:
            raise RuntimeError(f"Talaria device plugin was not loaded: {loaded}")
        peer = DevicePeer(root, placeholder, core)
        spec = importlib.util.spec_from_file_location(
            "_calibration_device_routes",
            manifest.parent / "dashboard" / "plugin_api.py",
        )
        routes = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(routes)
        app = FastAPI()
        app.include_router(routes.router, prefix="/api/plugins/device")
        accepting = threading.Event()

        class Server(uvicorn.Server):
            async def startup(self, sockets=None):
                await super().startup(sockets)
                if self.started:
                    accepting.set()

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
            server = Server(
                uvicorn.Config(
                    app,
                    log_level="warning",
                    access_log=False,
                    lifespan="off",
                    timeout_graceful_shutdown=3,
                )
            )
            thread = threading.Thread(
                target=server.run,
                kwargs={"sockets": [listener]},
                name="calibration-device-leg",
                daemon=True,
            )
            thread.start()
            try:
                if not accepting.wait(10):
                    raise RuntimeError("the loopback device endpoint did not start")
                url = f"ws://127.0.0.1:{port}{_ROUTE}"
                with subprocess.Popen(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--serve-device",
                        url,
                        str(root),
                        str(core.PROTOCOL_VERSION),
                    ],
                    stdout=subprocess.PIPE,
                    start_new_session=True,
                ) as remote:
                    try:
                        with selectors.DefaultSelector() as selector:
                            selector.register(remote.stdout, selectors.EVENT_READ)
                            if (
                                not selector.select(timeout=10)
                                or remote.stdout.readline() != b"ready\n"
                            ):
                                raise RuntimeError(
                                    "synthetic device did not complete the Talaria handshake"
                                )
                        if core.hub().device(_DEVICE_ID) is None:
                            raise RuntimeError(
                                "synthetic device leg did not register with the Talaria hub"
                            )
                        yield peer
                        if remote.poll() is not None:
                            raise RuntimeError(
                                f"synthetic device exited during replay: {remote.returncode}"
                            )
                    finally:
                        with suppress(ProcessLookupError):
                            os.killpg(remote.pid, signal.SIGTERM)
                        try:
                            remote.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            with suppress(ProcessLookupError):
                                os.killpg(remote.pid, signal.SIGKILL)
            finally:
                server.should_exit = True
                thread.join(8)
                if thread.is_alive():
                    raise RuntimeError("the loopback device endpoint did not stop")
    finally:
        manager.unload("device")
        if original is None:
            config_file.unlink(missing_ok=True)
        else:
            config_file.write_bytes(original)
        plugin_link.unlink()


@dataclass
class _Command:
    process: asyncio.subprocess.Process | None = None
    deadline: asyncio.TimerHandle | None = None
    stopped: bool = False
    timed_out: bool = False
    detached: bool = False

    def kill(self, timed_out=False):
        self.stopped = True
        self.timed_out |= timed_out
        if self.process is not None and self.process.returncode is None:
            with suppress(ProcessLookupError):
                self.process.kill()

    def detach(self):
        self.detached = True
        if self.deadline is not None:
            self.deadline.cancel()


async def _exec(send, root, frame, job):
    rid = frame["id"]
    cwd = Path(frame["cwd"]).resolve()
    if not cwd.is_relative_to(root):
        await send(
            {
                "type": "exit",
                "id": rid,
                "code": 126,
                "error": f"device refused: working directory {cwd}: outside the allowed roots",
            }
        )
        return
    if not cwd.is_dir():
        await send(
            {
                "type": "exit",
                "id": rid,
                "code": 126,
                "error": f"device refused: working directory {cwd}: no such file or directory",
            }
        )
        return
    stdin = frame.get("stdin")
    argv = ["/usr/bin/bash", "--noprofile", "--norc"]
    if frame.get("login"):
        argv.append("-l")
    argv.extend(("-c", frame["cmd"]))
    env = {
        "HOME": str(root / "home"),
        "TMPDIR": str(root / "tmp"),
        "PATH": "/usr/bin",
        "USER": "replay-device",
        "LOGNAME": "replay-device",
        "LANG": "C.UTF-8",
        "TZ": "UTC",
    }
    proc = await asyncio.create_subprocess_exec(
        *argv,
        cwd=cwd,
        env=env,
        stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    job.process = proc
    if job.stopped:
        job.kill()
    timeout = float(frame.get("timeout", 0))
    if timeout > 0 and not job.detached:
        job.deadline = asyncio.get_running_loop().call_later(timeout, job.kill, True)

    async def write_input():
        if stdin is not None:
            try:
                proc.stdin.write(stdin.encode())
                await proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                proc.stdin.close()

    async def forward_output():
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        offset = 0
        while True:
            raw = await proc.stdout.read(8192)
            data = decoder.decode(raw, final=not raw)
            if data:
                await send(
                    {"type": "output", "id": rid, "offset": offset, "data": data}
                )
                offset += len(data.encode())
            if not raw:
                return

    try:
        await asyncio.gather(write_input(), forward_output())
        rc = await proc.wait()
        if job.timed_out:
            rc = 124
        await send({"type": "exit", "id": rid, "code": 128 - rc if rc < 0 else rc})
    finally:
        if job.deadline is not None:
            job.deadline.cancel()
        if proc.returncode is None:
            job.kill()
            await proc.wait()


async def _serve_device(url, root, version):
    _ensure_offline()
    from websockets.asyncio.client import connect

    root = _private_path(root)
    jobs = {}
    lock = asyncio.Lock()
    with (root / "wire.log").open("w", encoding="ascii", buffering=1) as journal:
        async with connect(url, proxy=None, open_timeout=5, ping_interval=None) as ws:

            async def send(frame):
                async with lock:
                    await ws.send(json.dumps(frame, ensure_ascii=False))

            await send(
                {
                    "type": "hello",
                    "version": version,
                    "name": _DEVICE_ID,
                    "token": _DEV_TOKEN,
                    "roots": [str(root)],
                    "tmp_dir": str(root / "tmp"),
                    "home": str(root / "home"),
                    "hostname": "synthetic-workstation",
                    "os": "linux",
                    "arch": "amd64",
                    "shell": "bash",
                    "capabilities": ["detach"],
                    "client_version": "calibration",
                }
            )
            welcome = json.loads(await asyncio.wait_for(ws.recv(), 5))
            if welcome["type"] != "welcome" or welcome["device_id"] != _DEVICE_ID:
                raise RuntimeError("invalid device welcome frame")
            print("ready", flush=True)

            async def run(frame, job):
                try:
                    await _exec(send, root, frame, job)
                finally:
                    jobs.pop(frame["id"], None)

            async with asyncio.TaskGroup() as tasks:
                async for text in ws:
                    frame = json.loads(text)
                    kind = frame["type"]
                    journal.write(kind + "\n")
                    if kind == "exec":
                        job = _Command()
                        jobs[frame["id"]] = job
                        tasks.create_task(run(frame, job))
                    elif kind == "kill" and frame["id"] in jobs:
                        jobs[frame["id"]].kill()
                    elif kind == "detach" and frame["id"] in jobs:
                        jobs[frame["id"]].detach()
                    elif kind == "ping":
                        await send({"type": "pong", "seq": frame["seq"]})
                    elif kind not in ("resume", "kill", "detach"):
                        raise RuntimeError(
                            f"unexpected device protocol request: {kind!r}"
                        )
                for job in jobs.values():
                    job.kill()


if __name__ == "__main__" and len(sys.argv) == 5 and sys.argv[1] == "--serve-device":
    asyncio.run(_serve_device(sys.argv[2], sys.argv[3], int(sys.argv[4])))

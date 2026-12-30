import asyncio
import time
import socket
import tool_mix
from collections import Counter
import pathlib
import shutil
import subprocess
import sys
import os

import aiohttp

import hermes_yaml

_NAME = "load40-device"
_TOKEN = "load40-local-device-token"


def configure(home: pathlib.Path, inbound=False) -> None:
    dest = home / "plugins"
    extra = []
    if pathlib.Path("/talaria").is_file():
        env = dict(os.environ, PATH="/install:" + os.environ["PATH"])
        commands = [
            ["/talaria", "plugin", "install", "--dest", dest / "device"],
            ["talaria-install-plugins", dest],
        ]
        for name in ("advanced-delegation", "hermes-mobile-app-connector"):
            commands.append(["talaria-install-plugin", "/" + name, dest / name])
        for command in commands:
            subprocess.run(command, env=env, check=True, stdout=sys.stderr, timeout=25)
        extra = sorted(
            f.name
            for f in dest.iterdir()
            if f.is_dir() and f.name not in ("device", "load40")
        )
    else:
        shutil.copytree("/plugin", dest / "device", dirs_exist_ok=True)
    path = home / "config.yaml"
    config = (hermes_yaml.safe_load(path.read_bytes()) or {}) if path.exists() else {}
    plugins = config.setdefault("plugins", {})
    enabled = plugins.setdefault("enabled", [])
    enabled.extend(extra)
    if "device" not in enabled:
        enabled.append("device")
    entry = plugins.setdefault("entries", {}).setdefault("device", {})
    settings = entry.setdefault("settings", {})
    settings["dev_static_tokens"] = True
    settings["devices"] = {_NAME: {"token": _TOKEN}}
    if inbound:
        settings.update(
            backend_id="load40",
            placeholder="/work/user",
            devices={name: {"token": _TOKEN} for name in NAMES},
        )
    path.write_text(hermes_yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


NAMES = (_NAME, "load40-second", "load40-third")
EVENTS = []
KERNELS = {}


async def bind(origin, sid):
    url = f"{origin}/api/plugins/device/sessions/{sid}/binding"
    async with aiohttp.ClientSession(
        headers={"Authorization": "Bearer load40-key"}
    ) as client:
        async with client.put(
            url, json={"device_id": _NAME, "dir": "/work/files"}
        ) as response:
            assert response.status == 200, (
                response.status,
                (await response.text())[:240],
            )
        async with client.get(url) as response:
            assert response.status == 200 and _NAME in await response.text()


async def execute(ws, msg):
    assert (
        socket.if_nameindex() == [(1, "lo")]
        and pathlib.Path("/fixture/load.py").exists()
    )
    cwd = pathlib.Path(msg["cwd"]).resolve()
    assert cwd.is_relative_to("/work/files"), cwd
    args = ["bash"] + (["-l"] if msg.get("login") else []) + ["-c", msg["cmd"]]
    p = await asyncio.create_subprocess_exec(
        *args, cwd=cwd, stdout=-1, stderr=-2, stdin=-1
    )
    rid = msg["id"]
    if msg.get("kernel_input"):
        KERNELS[rid] = p
        offset = 0
        try:
            while chunk := await p.stdout.read(65536):
                await ws.send_json(
                    dict(type="output", id=rid, data=chunk.decode(), offset=offset)
                )
                offset += len(chunk)
                EVENTS.append((time.monotonic(), "kernel", 1, len(chunk)))
            await ws.send_json(dict(type="exit", id=rid, code=await p.wait()))
            EVENTS.append((time.monotonic(), "kernel_exit", 0, 0))
        finally:
            KERNELS.pop(rid, None)
            if p.returncode is None:
                p.kill()
                await p.wait()
        return
    async with asyncio.timeout(30):
        out, _ = await p.communicate((msg.get("stdin") or "").encode())
    text = out.decode(errors="replace")
    chunks = 0
    offset = 0
    block = 640 * tool_mix.FACTOR
    for pos in range(0, len(text), block):
        chunk = text[pos : pos + block]
        await ws.send_json(dict(type="output", id=rid, data=chunk, offset=offset))
        offset += len(chunk.encode())
        chunks += 1
    await ws.send_json(dict(type="exit", id=rid, code=p.returncode))
    kind = (
        "direct"
        if 'printf "row' in msg["cmd"]
        else "nested"
        if f"head -n {72 * tool_mix.FACTOR} " in msg["cmd"]
        else "other"
    )
    EVENTS.append((time.monotonic(), kind, chunks, offset))


async def ping(ws):
    seq = 0
    while True:
        await asyncio.sleep(25)
        seq += 1
        await ws.send_json(dict(type="ping", seq=seq))


def counts(lo, hi):
    c = Counter()
    for ts, kind, chunks, size in EVENTS:
        if lo <= ts < hi:
            c[kind] += 1
            c["exit"] += int(kind != "kernel")
            c["output"] += chunks
            c["bytes"] += size
    return c


async def device(
    ready: asyncio.Event, origin: str = "ws://127.0.0.1:9100", name=_NAME, inbound=False
) -> None:
    url = f"{origin.rstrip('/')}/api/plugins/device/ws"
    headers = {"Authorization": "Bearer load40-key"}
    async with (
        aiohttp.ClientSession() as client,
        client.ws_connect(url, headers=headers) as ws,
    ):
        await ws.send_json(
            {
                "type": "hello",
                "version": 2,
                "max_version": 3,
                **({"capabilities": ["kernel_input"]} if inbound else {}),
                "name": name,
                "token": _TOKEN,
                "hostname": name,
                "os": "linux",
                "arch": "amd64",
                "shell": "bash",
                "roots": ["/work/files" if inbound else "/work"],
                "home": "/work/files" if inbound else "/work",
            }
        )
        welcome = await ws.receive_json(timeout=10)
        if (
            welcome.get("type") != "welcome"
            or welcome.get("device_id") != name
            or welcome.get("version") != 3
        ):
            raise RuntimeError(f"Unexpected device welcome: {welcome!r}")
        resume = await ws.receive_json(timeout=10)
        if resume != {"type": "resume", "commands": []}:
            raise RuntimeError("Expected an idle device resume")
        ready.set()
        async with asyncio.TaskGroup() as group:
            if inbound:
                group.create_task(ping(ws))
            while True:
                message = await ws.receive_json()
                if message.get("type") == "ping":
                    await ws.send_json({"type": "pong", "seq": message["seq"]})
                elif inbound and message.get("type") == "exec":
                    group.create_task(execute(ws, message))
                elif inbound and message.get("type") == "kernel_input":
                    async with asyncio.timeout(3):
                        while message["id"] not in KERNELS:
                            await asyncio.sleep(0.001)
                    p = KERNELS[message["id"]]
                    p.stdin.write(message["data"].encode())
                    await p.stdin.drain()
                elif (
                    inbound
                    and message.get("type") == "kill"
                    and message["id"] in KERNELS
                ):
                    KERNELS[message["id"]].kill()
                elif inbound and message.get("type") not in ("ack", "pong"):
                    raise RuntimeError(
                        ("unexpected device message", message.get("type"))
                    )

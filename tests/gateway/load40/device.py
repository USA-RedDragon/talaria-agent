import asyncio
import pathlib
import shutil
import subprocess
import sys
import os

import aiohttp

import hermes_yaml

_NAME = "load40-device"
_TOKEN = "load40-local-device-token"


def configure(home: pathlib.Path) -> None:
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
    path.write_text(hermes_yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


async def device(ready: asyncio.Event, origin: str = "ws://127.0.0.1:9100") -> None:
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
                "name": _NAME,
                "token": _TOKEN,
                "hostname": _NAME,
                "os": "linux",
                "arch": "amd64",
                "shell": "bash",
                "roots": ["/work"],
                "home": "/work",
            }
        )
        welcome = await ws.receive_json(timeout=10)
        if (
            welcome.get("type") != "welcome"
            or welcome.get("device_id") != _NAME
            or welcome.get("version") != 3
        ):
            raise RuntimeError(f"Unexpected device welcome: {welcome!r}")
        resume = await ws.receive_json(timeout=10)
        if resume != {"type": "resume", "commands": []}:
            raise RuntimeError("Expected an idle device resume")
        ready.set()
        while True:
            message = await ws.receive_json()
            if message.get("type") == "ping":
                await ws.send_json({"type": "pong", "seq": message["seq"]})

"""Admission checks for scheduled jobs bound through Talaria's device plugin."""

import json
import sys
import time
from pathlib import Path


class DeviceUnavailable(RuntimeError):
    pass


def _binding(home: Path, job_id: str) -> dict | None:
    try:
        raw = (home / "device" / "browser.json").read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    data = json.loads(raw)
    if data.get("version") != 1:
        raise ValueError("Cannot verify scheduled device bindings: unknown version")
    binding = data.get("jobs", {}).get(job_id)
    if binding is not None and not (binding.get("device_id") and binding.get("user")):
        raise ValueError("Cannot verify scheduled device binding")
    return binding


def _probe(job_id: str, binding: dict) -> tuple[set[str], str]:
    try:
        return _registered_tools(job_id, binding)
    except Exception as exc:
        return set(), f"device plugin unavailable ({type(exc).__name__})"


def _registered_tools(job_id: str, binding: dict) -> tuple[set[str], str]:
    from tools.registry import registry

    browser = sys.modules.get("hermes_device_browser")
    if not browser or not getattr(browser, "device_now", None):
        return set(), "device plugin not yet registered"
    if browser.choices().job(job_id) != binding:
        return set(), "device binding changed"
    conn = browser.device_now(binding["device_id"])
    if conn is None:
        return set(), "not connected"
    if conn.user != binding["user"]:
        return set(), "device owner does not match the binding"
    if "browser" not in conn.capabilities and not binding.get("dir"):
        return set(), "browser control not connected"
    required = set(browser.SCHEMAS) | {"browser_allow_site"}
    if not required.issubset(registry.get_tool_names_for_toolset("device-browser")):
        return set(), "browser tools not yet registered"
    agents = sys.modules.get("hermes_device_agents")
    if agents and agents.enabled() and not agents.BUS.connected():
        return set(), "device messaging hub not connected"
    return required, ""


def ready(home: Path, job_id: str) -> bool:
    try:
        binding = _binding(home, job_id)
        return binding is None or not _probe(job_id, binding)[1]
    except Exception:
        return False


def wait_for_device(home: Path, job_id: str, cancel_event, timeout: float) -> dict | None:
    from cron.cancellation import cancel_reason

    binding = _binding(home, job_id)
    if binding is None:
        return None
    deadline = time.monotonic() + timeout
    if "hermes_device_browser" not in sys.modules:
        from hermes_cli.plugins import start_background_plugin_discovery
        start_background_plugin_discovery()
    while True:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError(f"Cron job was stopped: {cancel_reason(cancel_event)}")
        _, reason = _probe(job_id, binding)
        if not reason:
            return binding
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise _failure(binding, reason)
        time.sleep(min(0.5, remaining))


def verify_device(job_id: str, binding: dict | None, agent) -> None:
    if binding is None:
        return
    required, reason = _probe(job_id, binding)
    if reason:
        raise _failure(binding, reason)
    from tools.registry import registry
    from tools.tool_search_catalog import BRIDGE_TOOL_NAMES
    if "device-agents" in (agent.enabled_toolsets or ()) and "device-agents" not in (agent.disabled_toolsets or ()):
        agents = sys.modules.get("hermes_device_agents")
        if agents and agents.enabled():
            required.update(registry.get_tool_names_for_toolset("device-agents"))
    missing = required.difference(agent.valid_tool_names)
    if missing and BRIDGE_TOOL_NAMES.issubset(agent.valid_tool_names):
        from agent.tool_executor import _tool_search_scoped_names
        missing.difference_update(_tool_search_scoped_names(agent))
    if missing:
        raise _failure(binding, "missing tools: " + ", ".join(sorted(missing)))


def _failure(binding: dict, reason: str) -> DeviceUnavailable:
    name = binding.get("name") or binding["device_id"]
    return DeviceUnavailable(f"[CRON_FAILURE]\nDevice {name}: {reason}. No agent turn started.")

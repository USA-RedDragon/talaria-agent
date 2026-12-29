"""Admission checks for scheduled jobs bound through Talaria's device plugin."""

import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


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


@dataclass
class _FirefoxStartup:
    deadline: float
    agent: object
    attempted: bool = False
    reason: str = "Firefox extension not connected"

    def start(self, browser, device_id: str, required: set[str]) -> str:
        if _missing_tools(self.agent, required):
            return ""
        remaining = self.deadline - time.monotonic()
        if not self.attempted and remaining >= 1.0:
            self.attempted = True
            timeout = min(browser.START_TIMEOUT_S, remaining)
            try:
                browser._core().hub().browser_call(device_id, "start", {}, timeout, start=True, slack=0)
            except Exception as exc:
                self.reason = f"Firefox start failed ({type(exc).__name__})"
        return self.reason


def _probe(job: dict, binding: dict, startup: _FirefoxStartup | None = None) -> tuple[set[str], str]:
    try:
        return _registered_tools(job, binding, startup)
    except Exception as exc:
        return set(), f"device plugin unavailable ({type(exc).__name__})"


def _registered_tools(job: dict, binding: dict, startup: _FirefoxStartup | None) -> tuple[set[str], str]:
    from tools.registry import registry

    browser = sys.modules.get("hermes_device_browser")
    if not browser or not getattr(browser, "device_now", None):
        return set(), "device plugin not yet registered"
    if browser.choices().job(job["id"]) != binding:
        return set(), "device binding changed"
    conn = browser.device_now(binding["device_id"])
    if conn is None:
        return set(), "not connected"
    if conn.user != binding["user"]:
        return set(), "device owner does not match the binding"
    toolsets = job.get("enabled_toolsets")
    if toolsets is not None and "device-browser" not in toolsets:
        return set(), ""
    implicit = toolsets is None and binding.get("dir")
    if implicit:
        if "browser" not in conn.capabilities:
            return set(), ""
        if startup is not None and not _selected(startup.agent, "device-browser"):
            return set(), ""
    if "browser" not in conn.capabilities:
        return set(), "browser control not connected"
    required = set(browser.SCHEMAS) | {"browser_allow_site"}
    if not required.issubset(registry.get_tool_names_for_toolset("device-browser")):
        return set(), "browser tools not yet registered"
    if not implicit and not conn.browser.get("connected"):
        if not conn.browser.get("can_start"):
            return set(), "Firefox extension not connected and cannot start"
        if startup is not None:
            return required, startup.start(browser, binding["device_id"], required)
    return required, ""


def _hub_tools() -> tuple[set[str], str]:
    from tools.registry import registry

    agents = sys.modules.get("hermes_device_agents")
    registered = set(registry.get_tool_names_for_toolset("device-agents"))
    enabled = getattr(agents, "enabled", None)
    connected = getattr(getattr(agents, "BUS", None), "connected", None)
    if not enabled or not connected:
        return registered, "Talaria hub plugin not yet registered"
    if not enabled():
        return registered, "Talaria hub tools disabled"
    if not connected():
        return registered, "Talaria hub not connected"
    pages = sys.modules.get("hermes_device_pages")
    expected = {"page_publish"} | set(getattr(agents, "SCHEMAS", ())) | set(getattr(pages, "SCHEMAS", ()))
    if not expected.issubset(registered):
        return registered, "Talaria hub tools not yet registered"
    return registered, ""


def ready(home: Path, job: dict) -> bool:
    try:
        binding = _binding(home, job["id"])
        require_hub = "device-agents" in (job.get("enabled_toolsets") or ())
        return binding is None or (not _probe(job, binding)[1] and (not require_hub or not _hub_tools()[1]))
    except Exception:
        return False


def _check_cancelled(cancel_event) -> None:
    from cron.cancellation import cancel_reason

    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError(f"Cron job was stopped: {cancel_reason(cancel_event)}")


def wait_for_device(home: Path, job: dict, cancel_event, timeout: float) -> tuple[dict | None, float]:
    deadline = time.monotonic() + timeout
    binding = _binding(home, job["id"])
    if binding is None:
        return None, deadline
    if "hermes_device_browser" not in sys.modules:
        from hermes_cli.plugins import start_background_plugin_discovery
        start_background_plugin_discovery()
    while True:
        _check_cancelled(cancel_event)
        _, reason = _probe(job, binding)
        if not reason:
            return binding, deadline
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise _failure(binding, f"startup deadline expired ({reason})")
        time.sleep(min(0.5, remaining))


def _missing_tools(agent, required: set[str]) -> set[str]:
    from tools.tool_search_catalog import BRIDGE_TOOL_NAMES

    missing = required.difference(agent.valid_tool_names)
    if missing and BRIDGE_TOOL_NAMES.issubset(agent.valid_tool_names):
        from agent.tool_executor import _tool_search_scoped_names
        missing.difference_update(_tool_search_scoped_names(agent))
    return missing


def _directory_tools(agent) -> set[str]:
    from model_tools import _select_tool_names
    from tools.terminal_tool import TERMINAL_FILE_TOOL_NAMES

    selected = _select_tool_names(agent.enabled_toolsets, agent.disabled_toolsets, quiet_mode=True)
    return selected & (TERMINAL_FILE_TOOL_NAMES | {"terminal", "process_manage"})


def _selected(agent, toolset: str) -> bool:
    return toolset in (agent.enabled_toolsets or ()) and toolset not in (agent.disabled_toolsets or ())


def verify_device(job: dict, binding: dict | None, agent, *, deadline: float, cancel_event) -> None:
    if binding is None:
        return
    from tools.mcp_tool_agent import refresh_agent_mcp_tools
    from tools.registry import invalidate_tool_check_fn_cache

    require_hub = "device-agents" in (job.get("enabled_toolsets") or ())
    selected = _selected(agent, "device-agents")
    if require_hub and not selected:
        raise RuntimeError("Cron required device-agents toolset is disabled or excluded. No agent turn started.")
    agents_enabled = getattr(sys.modules.get("hermes_device_agents"), "enabled", None)
    look_for_hub = require_hub or (selected and agents_enabled is not None and agents_enabled())
    next_refresh = time.monotonic()
    refresh_delay = 1.0
    startup = _FirefoxStartup(deadline, agent)
    directory_tools = _directory_tools(agent) if binding.get("dir") else set()
    while True:
        _check_cancelled(cancel_event)
        browser, device_reason = _probe(job, binding, startup)
        if not device_reason:
            device_tools = browser | directory_tools
            hub, hub_reason = _hub_tools() if look_for_hub else (set(), "")
            missing = _missing_tools(agent, device_tools | (hub if not hub_reason else set()))
            if not missing and not hub_reason:
                return
            now = time.monotonic()
            if missing and now < deadline and now >= next_refresh:
                invalidate_tool_check_fn_cache(missing)
                refresh_agent_mcp_tools(agent)
                next_refresh = time.monotonic() + refresh_delay
                refresh_delay = min(2 * refresh_delay, 8.0)
                continue
            if device_missing := missing & device_tools:
                device_reason = "missing device tools: " + ", ".join(sorted(device_missing))
            elif missing:
                hub_reason = "missing Talaria hub tools: " + ", ".join(sorted(missing))
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            if device_reason or require_hub:
                raise _failure(binding, f"startup deadline expired ({device_reason or hub_reason})")
            logger.warning("Cron %s starting without optional Talaria hub tools: %s", job["id"], hub_reason)
            return
        time.sleep(min(0.5, remaining))


def _failure(binding: dict, reason: str) -> DeviceUnavailable:
    name = binding.get("name") or binding["device_id"]
    return DeviceUnavailable(f"[CRON_FAILURE]\nDevice {name}: {reason}. No agent turn started.")

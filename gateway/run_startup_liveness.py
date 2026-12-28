"""Startup loop guards, separate from the gateway startup coordinator."""
import asyncio
import gc
import logging

from agent.phase_cpu import enabled as phase_cpu_enabled, install_gc_timing
from gateway.phase_cpu_report import report_periodically
from gateway.run_shutdown import _log_suppressed
from gateway.shutdown_watchdog import (
    DEFAULT_LOOP_WATCHDOG_INTERVAL_S, DEFAULT_LOOP_WATCHDOG_MAX_STRIKES,
    DEFAULT_LOOP_WATCHDOG_TIMEOUT_S,
)

logger = logging.getLogger("gateway.run")


def start_cpu_observability(runner, loop: asyncio.AbstractEventLoop) -> None:
    from gateway.run import get_hermes_home

    if gc.isenabled() and gc.get_threshold() == (2000, 10, 10):
        gc.set_threshold(4000, 10, 64)

    with _log_suppressed(logging.DEBUG, "Failed to start the gateway CPU sampler", exc_info=True):
        from gateway import cpu_sampler, rpc_latency, stall_watchdog

        sampler_enabled = stall_watchdog._setting("cpu_sampler", True) is not False
        if sampler_enabled or phase_cpu_enabled():
            rpc_latency.install_executor(loop, sample_cpu=sampler_enabled)
        if sampler_enabled:
            from gateway import loop_lag

            cpu_sampler.start(get_hermes_home() / "logs")
            loop_lag.start(loop)
    if phase_cpu_enabled():
        with _log_suppressed(logging.DEBUG, "Failed to start the gateway phase CPU reporter", exc_info=True):
            install_gc_timing()
            report_dir = get_hermes_home() / "logs"
            runner._spawn_supervised(lambda: report_periodically(report_dir), "phase-cpu-report")


def start_loop_liveness_guards(self, loop: asyncio.AbstractEventLoop) -> None:
    """Arm the selector floor and out-of-loop watchdog before adapters. Disabled entirely with
    ``gateway.loop_watchdog: false`` in config.yaml (config-only knob).

    See #69089.
    """
    from gateway.shutdown_watchdog import _arm_loop_floor_timer, start_loop_liveness_watchdog
    from gateway.run import _load_gateway_config
    from hermes_state_loop_guard import install_from_config
    install_from_config(_load_gateway_config())  # gateway.sessiondb_loop_guard (debug, default off)
    config = getattr(self, "config", None)
    if config is not None and not getattr(config, "loop_watchdog", True):
        return
    if getattr(self, "_loop_floor_timer_handle", None) is None:
        with _log_suppressed(logging.DEBUG, "Failed to arm gateway loop floor timer", exc_info=True):
            self._loop_floor_timer_handle = _arm_loop_floor_timer(loop)
    watchdog = getattr(self, "_loop_liveness_watchdog", None)
    if watchdog is None or not watchdog.is_alive():
        try:
            # getattr defaults cover config=None test paths; loaded values are already clamped.
            self._loop_liveness_watchdog = start_loop_liveness_watchdog(
                loop,
                probe_interval=float(getattr(
                    config, "loop_watchdog_probe_interval_s", DEFAULT_LOOP_WATCHDOG_INTERVAL_S
                )),
                probe_timeout=float(getattr(
                    config, "loop_watchdog_probe_timeout_s", DEFAULT_LOOP_WATCHDOG_TIMEOUT_S
                )),
                max_strikes=int(getattr(
                    config, "loop_watchdog_max_strikes", DEFAULT_LOOP_WATCHDOG_MAX_STRIKES
                )),
            )
        except Exception:
            logger.debug("Failed to start gateway loop liveness watchdog", exc_info=True)

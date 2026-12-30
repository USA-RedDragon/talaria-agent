import os

if os.environ.pop("LOAD40_OBSERVE", None):
    import asyncio
    import gc
    import threading
    import time

    clock = time.monotonic
    trace = open("/work/trace", "w", buffering=1)
    started = None

    def collection(phase, info):
        global started
        if info["generation"] == 2:
            if phase == "start":
                started = clock()
            elif started is not None:
                trace.write(f"gc {started} {clock()}\n")

    def beat(loop, last):
        now = clock()
        if now - last > 1.1:
            trace.write(f"stall {last + 0.1} {now}\n")
        loop.call_later(0.1, beat, loop, now)

    run = asyncio.BaseEventLoop.run_forever

    def plugins():
        from hermes_cli.plugins import get_plugin_manager
        import json

        with open("/work/plugins", "w") as f:
            json.dump(
                {
                    k: [p.enabled, p.deferred, p.error]
                    for k, p in get_plugin_manager()._plugins.items()
                    if p.manifest.source != "bundled"
                },
                f,
            )

    def observed(loop):
        if threading.current_thread() is threading.main_thread() and not getattr(
            loop, "load40", False
        ):
            loop.load40 = True
            if os.environ.get("LOAD40_SHORT_PHASES"):
                from gateway.phase_cpu_report import report_periodically

                report_periodically.__kwdefaults__["interval_s"] = 15
            trace.write(f"loop {clock()} {os.getpid()}\n")
            beat(loop, clock())
            if os.path.isfile("/talaria"):
                loop.call_later(18, plugins)
        return run(loop)

    gc.callbacks.append(collection)
    asyncio.BaseEventLoop.run_forever = observed

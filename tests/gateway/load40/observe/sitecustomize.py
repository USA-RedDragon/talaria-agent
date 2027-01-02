import os

if os.environ.pop("LOAD40_OBSERVE", None):
    import asyncio
    import gc
    import threading
    import sys
    import time

    if os.environ.get("LOAD40_LIVE_PROVIDERS"):
        import socket

        # Keep TLS verification, SNI, SDK routing and production HTTP clients.
        # Redirect only the final dial: port 443 is privileged inside bwrap.
        resolve = socket.getaddrinfo

        def loopback(host, port, *args, **kwargs):
            if (
                host in ("chatgpt.com", "api.anthropic.com", "openrouter.ai")
                and port == 443
            ):
                host, port = "127.0.0.1", 9443
            return resolve(host, port, *args, **kwargs)

        socket.getaddrinfo = loopback

    clock = time.monotonic
    trace = open("/work/trace", "w", buffering=1)
    started = None

    def collection(phase, info):
        global started
        if info["generation"] == 2:
            if phase == "start":
                started = clock()
                if os.environ.get("LOAD40_ACCEPTANCE"):
                    # Only the collecting thread. No heap walk or phase lock in GC.
                    counts = gc.get_count()
                    module = sys.modules.get("agent.phase_cpu")
                    state = getattr(getattr(module, "_LOCAL", None), "state", None)
                    span = getattr(state, "current", None)
                    name = getattr(span, "name", "unscoped")
                    trace.write(
                        f"gcscope {started} {name}:{counts[0]},{counts[1]},{counts[2]}\n"
                    )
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
            if os.environ.get("LOAD40_ACCEPTANCE"):
                sys.path.append("/fixture")
                import acceptance

                acceptance.launch()
            if os.path.isfile("/talaria"):
                loop.call_later(18, plugins)
        return run(loop)

    gc.callbacks.append(collection)
    asyncio.BaseEventLoop.run_forever = observed

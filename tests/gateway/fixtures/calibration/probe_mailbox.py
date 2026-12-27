"""Isolate the cost of an empty mailbox check over the real bound device route."""

import contextvars
import json
import os
import threading
import time
import traceback
from pathlib import Path

import diagnostic


def run():
    original = diagnostic.Profile.install
    stop = diagnostic.Profile.results
    first = {}

    def install(profile):
        original(profile)
        import hermes_device_core as core

        route = core.DeviceRouterEnvironment.execute

        def capture(env, cmd, *args, **kwargs):
            if not first and "req_*" in cmd:
                first.setdefault("probe", (env, contextvars.copy_context()))
            return route(env, cmd, *args, **kwargs)

        core.DeviceRouterEnvironment.execute = capture

    def finish(profile, seconds):
        result = stop(profile, seconds)
        env, ctx = first["probe"]
        counts = Path("/w/device/remote/wire.log")
        report = []

        def measure():
            for n in [10, 250, 250, 250]:
                prior = counts.read_text().splitlines().count("exec")
                start = time.monotonic()
                cpu = time.process_time()
                caller = time.thread_time()
                for i in range(n):
                    res = env.execute(
                        f"ls -1 /w/device/remote/empty-{i}/req_* 2>/dev/null || true",
                        cwd="",
                        timeout=10,
                    )
                    assert res["returncode"] == 0 and not res["output"].strip(), res
                cost = time.process_time() - cpu
                elapsed = time.monotonic() - start
                local = time.thread_time() - caller
                observed = counts.read_text().splitlines().count("exec") - prior
                assert observed == n, (observed, n)
                report.append(dict(commands=n, wall=elapsed, cpu=cost, caller=local))

        task = threading.Thread(target=ctx.run, args=(measure,))
        task.start()
        task.join(120)
        assert len(report) == 4
        Path("/w/mailbox.json").write_text(json.dumps(report))
        return result

    diagnostic.Profile.install = install
    diagnostic.Profile.results = finish
    diagnostic.main()


if __name__ == "__main__":
    try:
        run()
    except BaseException:
        traceback.print_exc()
        os._exit(1)
    os._exit(0)

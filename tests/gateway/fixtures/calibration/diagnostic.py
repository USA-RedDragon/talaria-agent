"""Wall-independent CPU spans and optional nested-call sensitivity for -m replay."""

import argparse
import functools
import json
import os
import socket
import sys
import threading
import time
import traceback
from collections import Counter

import device_peer
import replay
from ticks import Sampler


def vary_groups(groups):
    original = device_peer.tool_calls
    verify = device_peer.verify_result

    def calls(case, process_id=None, *, sample_id=None):
        result = original(case, process_id, sample_id=sample_id)
        if case == "execute_code":
            program = result[0][1]["code"]
            head, body = program.split("sample = read_file", 1)
            loop, report = ("sample = read_file" + body).split("print(json.dumps", 1)
            code = head + f"for section in range({groups}):\n"
            code += "    offset = 1 + (offset + section * 23) % 600\n    shard = (shard + section) % 7\n"
            code += (
                "\n".join("    " + line for line in loop.splitlines())
                + "\nprint(json.dumps"
                + report
            )
            result[0][1]["code"] = code
        return result

    def validate(case, result):
        if case != "execute_code":
            return verify(case, result)
        row = json.loads(result)
        assert row["tool_calls_made"] == groups * 3 and not row.get("tool_errors"), row
        assert json.loads(row["output"])["warnings"] == 6 and row["kernel"]["remote"], (
            row
        )
        assert row["status"] == "success", row
        return row

    device_peer.tool_calls = calls
    device_peer.DevicePeer.tool_calls = staticmethod(calls)
    device_peer.verify_result = validate


class Profile:
    def __init__(self):
        self.local = threading.local()
        self.count = Counter()
        self.total = Counter()
        self.self_ns = Counter()
        self.removers = []

    def wrap(self, owner, method, tag=None):
        original = getattr(owner, method)
        label = original.__qualname__

        @functools.wraps(original)
        def span(*args, **kw):
            stack = getattr(self.local, "stack", None)
            if stack is None:
                stack = self.local.stack = []
            name = label if not tag else label + ":" + tag(stack, args)
            entry = [name, 0]
            stack.append(entry)
            start = time.thread_time_ns()
            try:
                return original(*args, **kw)
            finally:
                used = time.thread_time_ns() - start
                stack.pop()
                if stack:
                    stack[-1][1] += used
                self.count[name] += 1
                self.total[name] += used
                self.self_ns[name] += used - entry[1]

        self.removers.append((owner, method, original))
        setattr(owner, method, span)

    def install(self):
        from hermes_cli.web_routers import cron
        import tools.code_kernel_remote as kernel
        import tools.code_execution_tool as code
        import tools.code_execution_rpc as rpc
        import tools.created_paths as paths
        import tools.disk_footprint as disk
        import gateway.session_listing as listing
        import gateway.session_stored_reads as stored
        from tools import terminal_tool_guards as guards
        from tools import file_tools
        from tools import terminal_tool

        def group(stack, args):
            for name, _ in reversed(stack):
                if name.startswith("_handle_rpc_request:"):
                    return "nested"
                if name in ("_run_remote_cell", "_rpc_poll_loop", "_run_attached_cell"):
                    return "mailbox"
                if name in ("_spawn_remote_kernel", "_acquire_remote_kernel"):
                    return "setup"
            return "other"

        def request(stack, args):
            return args[0].get("tool", args[0].get("tool_name", "?"))

        self.wrap(cron, "_job_owner_profile")
        self.wrap(cron, "_open_session_db_for_profile")
        self.wrap(cron, "_list_cron_job_runs_sync")
        self.wrap(cron, "_list_cron_output_runs")
        self.wrap(listing, "stored_picker_sessions")
        self.wrap(stored, "read_transcript")
        self.wrap(guards, "gateway_lifecycle_block")
        self.wrap(paths, "record_command")
        self.wrap(paths, "_write_base")
        self.wrap(paths, "_load_uncached")
        self.wrap(disk, "_build")
        self.wrap(file_tools, "read_file_tool")
        self.wrap(terminal_tool, "terminal_tool")
        self.wrap(kernel, "_acquire_remote_kernel")
        self.wrap(kernel, "_spawn_remote_kernel")
        self.wrap(kernel, "_run_remote_cell")
        self.wrap(kernel, "_run_attached_cell")
        self.wrap(code, "_execute_remote")
        self.wrap(code, "_rpc_poll_loop")
        self.wrap(rpc, "_handle_rpc_request", request)
        core = sys.modules.get("hermes_device_core")
        if core:
            self.wrap(core.Hub, "on_message")
            self.wrap(core.Hub, "start", group)
            self.wrap(core.DeviceRouterEnvironment, "execute", group)
            self.wrap(core.DeviceShell, "execute", group)
            self.wrap(core.DeviceConn, "send", group)
            self.wrap(core.Hub, "resolve")
            self.wrap(core, "pre_tool_call")
            self.wrap(core, "run_script")
            self.wrap(core, "run_script_bounded")

    def results(self, seconds):
        for owner, method, original in self.removers:
            setattr(owner, method, original)
        return {
            k: [n, self.total[k] / 1e6 / seconds, self.self_ns[k] / 1e6 / seconds]
            for k, n in self.count.items()
        }


def main():
    assert socket.if_nameindex() == [(1, "lo")]
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--groups", type=int, default=1, choices=range(1, 17))
    parser.add_argument("--profile", action="store_true")
    diagnostic, rest = parser.parse_known_args()
    sys.argv[1:] = rest
    if diagnostic.groups != 1:
        vary_groups(diagnostic.groups)
    begin, stop = replay.Charge.begin, replay.Charge.stop
    profile = Profile()
    from tests.gateway.fixtures.subagent_live_peer import Viewer

    rpc, exercise = Viewer.rpc, replay.exercise
    edges = {}

    async def track_rpc(self, method, **params):
        if method == "prompt.submit":
            edges.setdefault("submitted", time.process_time())
        return await rpc(self, method, **params)

    async def track_exercise(*a):
        stats = await exercise(*a)
        stats["fanout_cpu"] = edges["ready"] - edges["submitted"]
        stats["drain_and_verify_cpu"] = time.process_time() - edges["measured"]
        return stats

    Viewer.rpc = track_rpc
    replay.exercise = track_exercise

    orig_thread = threading.Thread._bootstrap_inner
    exits = {}

    def on_exit(t):
        try:
            return orig_thread(t)
        finally:
            exits[t] = time.thread_time_ns()

    threading.Thread._bootstrap_inner = on_exit

    def begin_measurement(self):
        exits.clear()
        edges["ready"] = time.process_time()
        if diagnostic.profile:
            profile.install()
            self.sample = Sampler()
        begin(self)

    def end_measurement(self):
        self.dead.update(exits)
        result = stop(self)
        edges["measured"] = time.process_time()
        if diagnostic.profile:
            result["ticks"] = self.sample.finish()
            result["spans"] = profile.results(result["wall"])
        result["groups"] = diagnostic.groups
        return result

    replay.Charge.begin = begin_measurement
    replay.Charge.stop = end_measurement
    replay.main()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        os._exit(1)
    os._exit(0)

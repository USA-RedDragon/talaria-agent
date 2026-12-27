"""Loopback-only Responses peer; all timing and fake event production are out of PID."""

import json
import multiprocessing
import os
import random
import re
import ssl
import subprocess
import time
import traceback
from collections import Counter
from compression import zstd
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def plan(args):
    lanes = [[["read_file"] for _ in range(args.rounds)] for _ in range(args.workers)]
    for i, rounds in enumerate(lanes):
        for j, calls in enumerate(rounds):
            if (j + i) % 5 in (1, 3):
                calls.append("read_file")
    slots = [
        (i, j, k)
        for i, rounds in enumerate(lanes)
        for j, calls in enumerate(rounds)
        for k in range(len(calls))
    ]
    rng = random.Random(314)
    rng.shuffle(slots)
    if args.stage < 5:
        for i, j, k in slots[: round(len(slots) * 133 / 280)]:
            lanes[i][j][k] = "terminal"
        return lanes
    scale = len(slots) / 924
    waits = round(89 * scale)
    pairs = [
        (i, j, 0) for i, j, k in slots if not k and j % 2 == 0 and j + 1 < args.rounds
    ]
    assert len(pairs) >= waits
    for i, j, k in pairs[:waits]:
        lanes[i][j][0] = "process_start"
        lanes[i][j + 1][0] = "process_wait"
    free = [(i, j, k) for i, j, k in slots if lanes[i][j][k] == "read_file"]
    for case, n in [
        ("terminal", round(259 * scale) - waits),
        ("execute_code", round(254 * scale)),
    ]:
        for _ in range(n):
            i, j, k = free.pop()
            lanes[i][j][k] = case
    return lanes


def calls_for(args, lane, turn, outputs):
    for k, case in enumerate(args.plan[lane][turn]):
        uid = f"{lane}_{turn}_{k}"
        if args.stage >= 5:
            import device_peer

            process_id = None
            if case == "process_wait":
                process_id = json.loads(outputs[f"call_{lane}_{turn - 1}_0"])[
                    "session_id"
                ]
            [(name, payload)] = device_peer.tool_calls(
                case, process_id=process_id, sample_id=uid
            )
        elif case == "terminal":
            name, payload = case, {"command": f'printf "%s\\n" {uid} >> /w/markers'}
        else:
            name, payload = case, {"path": f"/w/read-{uid}"}
        yield name, payload, uid


def frames(calls, final, deltas):
    items = []
    for i, (name, payload, uid) in enumerate(calls):
        item = dict(
            type="function_call",
            id="fc_" + uid,
            name=name,
            call_id="call_" + uid,
            arguments="",
        )
        yield dict(type="response.output_item.added", item=item.copy(), output_index=i)
        count = deltas // len(calls) + int(i < deltas % len(calls))
        text = json.dumps(payload).ljust(4 * count)
        for k in range(count):
            yield dict(
                type="response.function_call_arguments.delta",
                output_index=i,
                item_id=item["id"],
                delta=text[k * len(text) // count : (k + 1) * len(text) // count],
            )
        item["arguments"] = text
        yield dict(type="response.output_item.done", item=item, output_index=i)
        items.append(item)
    if not calls:
        message = dict(
            type="message",
            id="msg_replay",
            role="assistant",
            status="completed",
            content=[dict(type="output_text", text=final, annotations=[])],
        )
        yield dict(
            type="response.output_text.delta",
            output_index=0,
            item_id=message["id"],
            content_index=0,
            delta=final,
        )
        yield dict(type="response.output_item.done", output_index=0, item=message)
        items.append(message)
    yield dict(
        type="response.completed",
        response=dict(
            id="resp_replay",
            object="response",
            status="completed",
            output=items,
            model="local-live",
            usage=dict(input_tokens=204944, output_tokens=348, total_tokens=205292),
        ),
    )


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def handle(self):
        try:
            super().handle()
        except ConnectionResetError:
            if not getattr(self, "requestline", None):
                raise

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "11")
        self.end_headers()
        self.wfile.write(b'{"data":[]}')

    def do_POST(self):
        try:
            self.reply()
        except Exception:
            traceback.print_exc()
            self.server.state.failed.set()
            self.close_connection = True

    def reply(self):
        state, args = self.server.state, self.server.args
        wire = self.rfile.read(int(self.headers["Content-Length"]))
        assert (
            self.path.endswith("/responses")
            and self.headers.get("Content-Encoding") == "zstd"
        ), (self.path, len(wire))
        raw = zstd.decompress(wire)
        req = json.loads(raw)
        assert req["stream"]
        messages = req["input"]
        outputs = {
            m["call_id"]: m["output"]
            for m in messages
            if m.get("type") == "function_call_output"
        }
        goals = [
            re.search(r"CALIB_LANE_(\d+)", str(m.get("content")))
            for m in messages
            if m.get("role") == "user"
        ]
        lane = next((int(m[1]) for m in goals if m), None)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        end = 0
        if lane is None:
            match = re.search(
                r"Run calibration root (\d+)",
                str([m.get("content") for m in messages if m.get("role") == "user"]),
            )
            root = int(match[1]) if match else 0
            lanes = range(root, args.workers, args.parents)
            calls = (
                []
                if root in self.server.parents
                else [
                    (
                        "delegate_task",
                        {"tasks": [dict(goal=f"CALIB_LANE_{i}") for i in lanes]},
                        f"parent{root}",
                    )
                ]
            )
            self.server.parents.add(root)
            final = "PARENT_DONE"
        else:
            turn = self.server.turns[lane]
            self.server.turns[lane] += 1
            assert len(raw) > args.history * 4000, (lane, len(raw), len(messages))
            if turn:
                for k, case in enumerate(args.plan[lane][turn - 1]):
                    uid = f"{lane}_{turn - 1}_{k}"
                    result = outputs["call_" + uid]
                    if args.stage >= 5:
                        import device_peer

                        device_peer.verify_result(case, result)
                    elif case == "terminal":
                        assert json.loads(result)["exit_code"] == 0, result[:400]
                    else:
                        assert "READ_OK_" + uid in result, result[:400]
                    self.server.tools[case] += 1
            self.server.sizes.append((len(raw), len(wire)))
            if not turn:
                if len(self.server.turns) == args.workers:
                    state.ready.set()
                assert state.go.wait(180)
            final = f"FINAL_{lane}"
            if turn == args.rounds:
                if min(self.server.turns.values()) == args.rounds + 1:
                    Path("/w/peer.json").write_text(
                        json.dumps(
                            dict(
                                turns=self.server.turns,
                                tools=self.server.tools,
                                requests=len(self.server.sizes),
                                raw_mean=sum(i for i, _ in self.server.sizes)
                                // len(self.server.sizes),
                                wire_mean=sum(j for _, j in self.server.sizes)
                                // len(self.server.sizes),
                            )
                        )
                    )
                    state.done.set()
                assert state.release.wait(180)
                calls = []
            else:
                calls = list(calls_for(args, lane, turn, outputs))
                end = (
                    state.start.value
                    + (turn + (lane + 0.5) / args.workers) * args.period
                )
        batch = list(frames(calls, final, 350 if lane is not None else 1))
        start = max(time.monotonic(), end - args.period * 0.65)
        for seq, event in enumerate(batch):
            when = start + (end - start) * (seq + 1) / len(batch)
            if when > time.monotonic():
                time.sleep(max(0, when - time.monotonic()))
            chunk = (
                b"data: "
                + json.dumps(dict(event, sequence_number=seq)).encode()
                + b"\n\n"
            )
            self.wfile.write(b"%x\r\n" % len(chunk) + chunk + b"\r\n")
        self.wfile.write(b"0\r\n\r\n")


class Server(ThreadingHTTPServer):
    request_queue_size = 128

    def get_request(self):
        sock, addr = super().get_request()
        return self.context.wrap_socket(
            sock, server_side=True, do_handshake_on_connect=False
        ), addr


class Model:
    def __init__(self, args):
        ctx = multiprocessing.get_context("fork")
        self.ready, self.go, self.done, self.release, self.failed = (
            ctx.Event() for _ in range(5)
        )
        self.start = ctx.Value("d", 0)
        cert = "/w/test.crt"
        subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-newkey",
                "ec",
                "-pkeyopt",
                "ec_paramgen_curve:P-256",
                "-nodes",
                "-days",
                "1",
                "-subj",
                "/CN=localhost",
                "-addext",
                "subjectAltName=IP:127.0.0.1",
                "-keyout",
                "/w/test.key",
                "-out",
                cert,
            ],
            check=True,
        )
        os.environ["SSL_CERT_FILE"] = cert
        server = Server(("127.0.0.1", 0), Handler)
        server.context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        server.context.load_cert_chain(cert, "/w/test.key")
        server.args, server.state, server.parents = args, self, set()
        server.turns, server.tools, server.sizes = Counter(), Counter(), []
        self.url = f"https://127.0.0.1:{server.server_port}/v1"
        self.process = ctx.Process(target=server.serve_forever, daemon=True)
        self.process.start()
        server.server_close()

    def close(self):
        self.process.terminate()
        self.process.join(10)

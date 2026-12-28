import json
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agent import auxiliary_client as aux


@pytest.mark.parametrize("before_headers", [True, False])
def test_digest_timeout_preserves_sibling_and_retry(before_headers):
    entered = threading.Event()
    release = threading.Event()
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            label = data["input"][-1]["content"]
            received.append((label, self.headers["X-Fixture"], self.path))
            if label == "stall" and before_headers:
                release.wait(8)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if label == "stall":
                release.wait(8)
                return
            if label == "sibling":
                entered.set()
                release.wait(8)
            self.wfile.write(
                b'data: {"type":"response.output_text.delta","delta":"complete","item_id":"msg_1",'
                b'"content_index":0,"output_index":0,"sequence_number":1}\n\n'
                b'data: {"type":"response.completed","response":{"status":"completed","output":[]},'
                b'"sequence_number":2}\n\n'
            )

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        client = aux._create_openai_client(
            api_key="fixture", base_url=f"http://127.0.0.1:{server.server_port}/v1",
            default_headers={"X-Fixture": "digest"},
        )
        adapter = aux.CodexAuxiliaryClient(client, "gpt-5.4").chat.completions

        def call(label):
            result = adapter.create(
                messages=[{"role": "user", "content": label}], timeout=6,
                no_progress_timeout=0.4 if label == "stall" else 5,
            )
            return result.choices[0].message.content

        try:
            with ThreadPoolExecutor(1) as workers:
                sibling = workers.submit(call, "sibling")
                try:
                    assert entered.wait(3)
                    with pytest.raises(TimeoutError, match="no output"):
                        call("stall")
                finally:
                    release.set()
                assert not client.is_closed()
                assert sibling.result(timeout=5) == "complete"
                assert call("retry") == "complete"
                assert received == [(name, "digest", "/v1/responses") for name in ("sibling", "stall", "retry")]
        finally:
            client.close()
            server.shutdown()
            thread.join(3)

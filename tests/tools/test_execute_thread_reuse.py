"""Repeated short execute() calls reuse their wait and drain workers instead of starting threads each."""

import threading

from tools.environments.local import LocalEnvironment


def test_fifty_short_commands_start_only_a_few_threads(tmp_path, monkeypatch):
    monkeypatch.setattr("hermes_cli.process_identity._update_supervised_pgids", lambda verb, pgids: None)
    env = LocalEnvironment(cwd=str(tmp_path), timeout=30)
    env.execute("true")
    started = []
    original = threading.Thread.start

    def start(thread):
        started.append(thread.name)
        return original(thread)

    monkeypatch.setattr(threading.Thread, "start", start)
    outputs = [env.execute(f"printf 'n{i}'; exit {i % 3}") for i in range(50)]
    assert [(r["output"].strip(), r["returncode"]) for r in outputs] == [(f"n{i}", i % 3) for i in range(50)]
    pooled = [n for n in started if n.startswith(("deadline", "Thread-"))]
    assert len(pooled) <= 6, started[:12]

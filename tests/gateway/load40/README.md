# One-chat gateway load gate

From a checkout with this fixture, point at the **gateway checkout under test**, the Talaria `plugin/device` directory and a matching, populated Linux gateway/test venv. Use clean Git checkouts and the same fixture, plugin, venv and idle CPU set for all comparisons. No installs. Requires `taskset`, unprivileged `bwrap` with user namespaces, CPUs 9–16, and the Arch `/usr` layout. Only run via the wrapper:

```sh
for i in 1 2 3; do
  timeout 930 tests/gateway/load40/run.sh "$PWD" ../talaria/plugin/device "$VIRTUAL_ENV" > "run$i.json" || exit 1
done
python tests/gateway/load40/compare.py run{1,2,3}.json
```

Append `--big-parent` for the separate long-history arm. Use a 1,300 s timeout; allow 3,200 MiB for `/work` and 128 MiB for private `/tmp`. After `session.create` but before both viewers resume, the driver seeds the actual parent with 220,252 synthetic rows (~948 MiB across content, calls, reasoning and Codex items), including 512 live rows, plus ten additional 8,500–32,876-row sessions. The first model request must include the tail marker. History entries report [rows, active, compacted, summary markers, MiB]. Synthetic four-row exchanges use unique display identities and one summary marker per archive block, not an actual compressor replay or a measured distribution of protected-tail duplicates. Large archived tool outputs and short live rows keep the active context bounded. With the unchanged oldest-first polls, viewers can spend the whole measurement paging history instead of polling an empty suffix. `viewers[].transcript_rows` counts returned list elements during measurement, not SQL rows. Compare only like histories for the three-run gate.

Append `--smoke` to the wrapper for accelerated wiring checks only. The driver exits nonzero on invalid work. A valid measurement emits JSON even on a CPU miss. `compare.py` requires three valid full runs from one build, each mean and each aligned minute ≤200 mCPU and sample CV of mean mCPU <5%.

Each invocation uses an empty private home, private `/tmp`, private PID and loopback-only network namespaces, offline package settings, read-only inputs, synthetic credentials and an unattended scratch-only tool policy. `local_recovery_probe.daemon` launches `python -m gateway.run`. The driver runs the HTTP peers and two ticketed WebSocket clients separately from that PID. One protocol-v3 device connects and answers pings; tools use local scratch, not a remote daemon. Claude means Messages SSE, **not** a Claude CLI subprocess. No TLS or real accounts.

The model delegates one batch. All 40 first child requests must overlap before the clock starts. Every 30 s each child completes one response (20 Codex, 20 Claude; 100 reasoning and 120 text fragments plus tool arguments, 45 ms/frame), staggered to yield 80 rounds/minute. This approximates the high minute of 94 completions/45 workers, not the average. Tools rotate through terminal appends, file writes, reads, `execute_code` with a nested read, todo updates and Leftovers. The fixture seeds 210 inactive chats and uses the lane CPU guard’s 314-second poll mix plus catch-up every ~5 seconds per viewer.

After 120 s warmup, sample `/proc` once per second for 600 s **without draining**. Require every lane/round on the wire, its result on the next request, 40 distinct direct children in SQLite, durable results and physical writes. Counts exclude setup, parent, warmup and nested reads. CPU is gateway PID user + system only; per-model and per-tool divide the same CPU by alternative counts, per-completion by their sum. RSS uses least-squares slope. `sitecustomize` records gen2 pauses and main-loop heartbeat delays >1 s. Phase top 15 is the latest published window, not the full 600 s. Scratch disappears on exit. This is a fixed synthetic regression gate, not a production CPU forecast.

# One-chat gateway load gate

From a checkout with this fixture, point at the **gateway checkout under test**, the Talaria `plugin/device` directory and a matching, populated Linux gateway/test venv. Use clean Git checkouts and the same fixture, plugin, venv and idle CPU set for all comparisons. No installs. Requires `taskset`, unprivileged `bwrap` with user namespaces, CPUs 9–16, and the Arch `/usr` layout. Only run via the wrapper:

```sh
for i in 1 2 3; do
  timeout 930 tests/gateway/load40/run.sh "$PWD" ../talaria/plugin/device "$VIRTUAL_ENV" > "run$i.json" || exit 1
done
python tests/gateway/load40/compare.py run{1,2,3}.json
```

Append `--picker` for a separate viewer cadence arm on CPUs 9–12 (with `--big-parent`, also supply `--finished`). It seeds 15,896 sessions before the active wave: 210 CLI sessions, 1,809 ended and four open canonical chats with real receipts, and 13,873 internal rows. With the new parent there are 2,024 listing candidates. The synthetic chats have short histories; storage latency, live history lengths, and machine speed are not calibrated.

The two authenticated viewers keep their non-list polls. On the first socket, replace both list schedules with the hub request mix per 900 s: 237 stored/live pairs at 200, 25 pairs at 20,000, three targeted stored lookups, two live calls at 1,000, and two additional live calls at 200. A separate writer edits a visible title 73 times per 900 s to invalidate the picker; this models the measured miss cadence, not the causes or timing of production writes. The run uses the first 720 s of that schedule. `viewers[-1].pages` counts measured replies by kind, scope and returned size. Get worker mCPU and ms/job from `phase.rpc["gateway.rpc.session.list.worker"].cpu_ns / 1e6` divided by `phase.seconds` and that row's `count`, respectively. These cover the latest phase window, not the whole PID sample.

Add `--recent-ids` to model the upper bound when all deep calls were for exact recent IDs. This removes only the 25 deep pairs; a peer list, an older destination or a name/title lookup still needs the full list. The live trace does not identify that fraction. Compare the same arm and source pins, never pool these runs with the default gate.

Append `--checkpoint` for the workspace checkpoint arm. All 40 lanes alternate terminal directories on every append; at the first-request barrier each running child gets 512 archived messages. Without `--finished`, this also seeds 5,000 unrelated finished sessions. With `--finished`, the same 5,000 finished direct children serve both roles, avoiding a second population. The driver checks for absent `sqlite_stat1` before and after the measured workload, verifies archived rows, all terminal results, physical writes and the last durable cwd for each child. Serialized run sizes are logged. `--checkpoint --smoke` shortens diagnostic phase publication to 15 seconds. `LOAD40_CPUS=13-16` overrides the default contiguous CPU range.

For a combined gate use `--big-parent --finished --picker --checkpoint --plugins` together. The canonical picker receipts are created first; the catalog is filled only after parent, archive and closed-child creation to keep 15,896 sessions and 2,024 picker candidates. Unrelated archives and filler sessions are internal. Set `LOAD40_BUNDLE` to a pre-exported offline directory with `device/talaria`, `rootfs/opt/talaria-plugins/` and `rootfs/usr/local/bin/talaria-install-plugin{,s}`, and `LOAD40_COMMUNITY` to a directory containing `advanced-delegation/` and `hermes-mobile-app-connector/`. The optional plugin arm stages those from read-only mounts in the private profile, overriding the nominal device source argument. It checks enabled, nondeferred, error-free discovery for the seven plugins plus load40. Record image and community pins separately. No agent or plugin credentials are copied. The full phase window is separate from the 600 s PID measurement. Compare adjacent runs on the same CPU range with fresh homes.

Add `--live-providers` to `--plugins` for the offline provider-path comparison. This requires OpenSSL 3 and the pool and DirectSDK plugins above. It changes **child routes only**. Of 40 lanes, 36 use `openai-codex` Responses SSE (the official-origin zstd request path); four use `claude-pool` (process chat completions, real account selection, DirectSDK, admission and upstream Messages SSE). The split approximates 1,128:135 observed completions, not an observed session assignment. `claude` is a scripted stream-json process with synthetic status and usage; it forwards the plugin's generated history and tools through the actual admission relay. No real login, CLI, API or native CLI CPU. The two unmeasured parent requests retain the original fixture route.

Only the gateway's final address lookup for those two HTTPS origins is redirected to a loopback TLS listener in the isolated namespace. The wrapper clears inherited configuration, and the peer generates a disposable certificate trusted for that run. Do not run the plugin outside the wrapper. The peer verifies both TLS routes and compressed Codex bodies. The full gate and `--checkpoint --smoke` require nonzero send and receive counts for both providers. The per-lane text, reasoning and tool argument seeds stay fixed; provider envelope sizes and event counts differ. Compare `phase.raw_window` CPU against completions in the same interval, not all 800. The scripted provider and CLI are outside the gateway PID. No claim of live history lengths, packet coalescing, TLS latency or fleet-wide account pressure.

Add `--coalesce` to `--live-providers` to batch the unchanged Codex SSE frames into three HTTP writes (creation, through the reasoning item, then the remaining text, arguments and terminal). Each write uses the original deadline of its last frame. `shapes` counts writes, not SSE records or TCP reads. This approximates the sparse dispatch observed at t267: 19,629 parse spans / 916 Codex receive closes, or 19.21 spans across all 1,022 completions. These are **decoder phase visits**, not measurements of network packets. Unchanged structural events and the decoder's first-delta behavior put a floor on the replay count. Neither Claude nor the staggered completion schedule changes.

Add `--child-history` with `--checkpoint --live-providers --plugins` to seed continued children before the first request. The fixture wraps `_ChildRun.seed_workspace` in its delegation plugin only. Each child uses the store to compact its 512 checkpoint archive rows into a scripted summary and reply, then appends 112 complete four-row file-review exchanges. The same reader and `_delegate_continue_history` as `action=continue` hydrate the 450 active rows. This is real in-place store compaction with synthetic summary content, not a live summarizer call, gateway restart or a replay of the parent deciding to continue 40 jobs. Verification checks each child's summary, archive and historical tool IDs separately from all timed writes. Every child request must contain its summary and tail markers, exclude its archive marker and fall within 420–570 kB uncompressed.

The size target is a **proxy**, not observed live bytes. The contained t267 windows charged 2,104.43 ms / 906 Codex body compressions. The two short-history windows averaged 43,437 and 43,943 plain bytes over 360 Codex sends each, with 75.889 and 72.588 ms of compression CPU. Applying their pooled ns/byte to 2.323 ms gives about 492 kB. Zstd throughput depends on content, machine and fixed costs. Rows and text are synthetic; no prompt or response bodies were collected from live traffic. Pair with `--coalesce` for the combined calibration and report actual sizes from `shapes`.

Append `--big-parent` for the separate long-history arm. Use a 1,300 s timeout; allow 3,200 MiB for `/work` and 128 MiB for private `/tmp`. After `session.create` but before both viewers resume, the driver seeds the actual parent with 220,252 synthetic rows (~948 MiB across content, calls, reasoning and Codex items), including 512 live rows, plus ten additional 8,500–32,876-row sessions. The first model request must include the tail marker. History entries report [rows, active, compacted, summary markers, MiB]. Synthetic four-row exchanges use unique display identities and one summary marker per archive block, not an actual compressor replay or a measured distribution of protected-tail duplicates. Large archived tool outputs and short live rows keep the active context bounded. Each viewer models a deep saved-position lookup (`hub/internal/readpos/source.go`): start at latest and follow older cursors for at most 40 pages of 500, restarting at latest on exhaustion or the page cap. The first response reports reset normally; a reset on an older cursor fails the walk. The monitor keeps the same aggregate RPC schedule, not the burst timing of one lookup. This stresses deep positions; a reader near the tail usually needs just one or two pages. `viewers[].transcript_rows` counts returned list elements during measurement, not SQL rows. Compare only like histories for the three-run gate.

Append `--big-parent --finished` for the same history plus 5,000 closed direct subagents with 124 short user/assistant rows each. Seed 4,312 completed resumable records, 72 delivered async jobs (normal dispatch prunes old jobs), four unacknowledged receipts, and fill out the store to 15,896 sessions, 5,440 routes, 58,378 admissions and 47,845 metadata rows. This models counts, not actual child content sizes, worktree pins, or route distributions. Every `subagent.list` must return a finished page with total 5,000; final verification checks the finished sessions, messages and resumable records. Full runs include the latest published RPC and transcript details in `phase` when available.

`phase.raw_window` preserves the complete latest publication. For exact alignment use its `generated_at` and `window_s` with the scripted peer's `shapes` arrays [response end Unix seconds, lane, turn, provider, plain request bytes, received request bytes, input item count, SSE writes, tool result text bytes in the last three input items, tool name]. Input items are provider-specific, not stored history rows; the trailing three may include more than one result. `tool_closes` records when each child tool result was confirmed by the next model request, not the timestamp of the tool itself. Measurements exclude the scripted peer's CPU.

Append `--smoke` to the wrapper for accelerated wiring checks only. The driver exits nonzero on invalid work. A valid measurement emits JSON even on a CPU miss. `compare.py` requires three valid full runs from one build, each mean and each aligned minute ≤200 mCPU and sample CV of mean mCPU <5%.

Each invocation uses an empty private home, private `/tmp`, private PID and loopback-only network namespaces, offline package settings, read-only inputs, synthetic credentials and an unattended scratch-only tool policy. `local_recovery_probe.daemon` launches `python -m gateway.run`. The driver runs the HTTP peers and two ticketed WebSocket clients separately from that PID. One protocol-v3 device connects and answers pings; tools use local scratch, not a remote daemon. Without `--live-providers`, Claude means Messages SSE, **not** a Claude CLI subprocess, and neither route uses TLS. No real accounts.

The model delegates one batch. All 40 first child requests must overlap before the clock starts. Every 30 s each child completes one response (by default 20 Codex, 20 Claude; 100 reasoning and 120 text fragments plus tool arguments, 45 ms/frame), staggered to yield 80 rounds/minute. This approximates the high minute of 94 completions/45 workers, not the average. Tools rotate through terminal appends, file writes, reads, `execute_code` with a nested read, todo updates and Leftovers. The fixture seeds 210 inactive chats and uses the lane CPU guard’s 314-second poll mix plus catch-up every ~5 seconds per viewer.

After 120 s warmup, sample `/proc` once per second for 600 s **without draining**. Require every lane/round on the wire, its result on the next request, 40 distinct direct children in SQLite, durable results and physical writes. Counts exclude setup, parent, warmup and nested reads. CPU is gateway PID user + system only; per-model and per-tool divide the same CPU by alternative counts, per-completion by their sum. RSS uses least-squares slope. `sitecustomize` records gen2 pauses and main-loop heartbeat delays >1 s. Phase top 15 is the latest published window, not the full 600 s. Scratch disappears on exit. This is a fixed synthetic regression gate, not a production CPU forecast.

`--tool-mix` requires `--child-history`. It replaces the checkpoint arm’s all-terminal child script, not the viewer or model cadence. T267's aligned 1,022 completions had 474 execute_code dispatches and 2,052 programmatic calls. Each 400-response cycle drives 186 executions with 803 nested calls (one terminal and three or four reads per execution), 123 direct terminal writes, 86 reads, 37 todo updates, 30 process lists, 27 searches, 24 skill reads, 22 Leftovers lists, 17 delegation lists and 10 file writes. Two-call responses use two streamed function blocks, each with its own verified durable result. The extra calls are permuted independently. The gateway advertises the scripted tools eagerly and permits orchestration; lists do not spawn grandchildren. Nested tool identity, local output shapes and control actions are synthetic. No agent sends, browser, external search, or substitutions for other unmodeled tools. This covers 562 direct calls per 400 responses, below the observed 1,598 per 1,022. No attempt to match the live ledger size.

For this arm, `tool_count`, `tools`, `tool_closes`, per-tool rates and minute counts refer to **batches** by first tool, as confirmed on the next request. `dispatches` counts individual scripted top-level calls. A full run verifies 800 measured batches with 1,124 direct calls, 1,606 nested calls and 1,350 durable top-level tool rows including warmup. Direct terminals alternate directories per lane on each terminal call, not on each model response. The request-size ceiling allows growing histories up to 760,000 bytes.

`--inbound` requires `--tool-mix`. It replaces the ping-only device with three v3 loopback links, one bound to the parent through the real binding API. The fake computer runs real shell commands and streams duplex kernel traffic inside the disposable namespace; never run `device.py` outside `run.sh`. Confirm direct and nested terminal commands separately, and count all device outputs, protocol bytes (payload only) and exits. The other two devices supply keepalives. Terminal state setup, file probes, and persistent kernel frames are included. Nested batches replace one or two reads with verified file writes, keeping the same number of calls. The terminal output fixture uses 12, 18, 72 or 240 lines. `--large-output` quadruples the authored sample payload and output chunk limit, not protocol metadata or other control commands. The request ceiling for these growing histories is 1.3 MB. The accelerated inbound smoke uses a 10s period to allow real command execution.

This arm adds `/api/health` every second and `subagent.roster` every five seconds. With `--picker`, it adopts 1,024 existing synthetic sessions via `session.info` before the barrier, crossing two 512-session live listing batch boundaries. Pairing three facts jobs and one live page job with one stored job targets 2.5 worker jobs per list. The standard full picker arm makes 716 list calls in 600 s. These and ~4.5 device exits and ~15.5 output frames per response approximate a different observation window than the dispatch mix; they are not measured production payload sizes or a claim about actual session inventory. Output frames are not TCP receive callbacks. The device-side subprocesses and peer are outside the measured gateway PID.

`--busy` (Linux x86-64 with per-task perf access) reports per-CPU non-idle, non-iowait seconds from `/proc/stat`, subtracting inherited task clocks for the whole replay tree across the measured window. The remainder includes other processes and interrupt time; kernel accounting granularity may cause small discrepancies. This does not adjust PID mCPU.

## Standalone Leftovers replay

Use an existing private scratch directory for `TMPDIR`, a populated `VIRTUAL_ENV` and one checkout for `PYTHONPATH`. Run from the fixture checkout. Each invocation starts a network-isolated process on CPU 20 (`LOAD40_CPUS` overrides), creates a new private home under scratch, seeds it and removes it on exit. No gateway, credentials, plugin or provider required.

```sh
PYTHONPATH="$PWD" bash tests/gateway/load40/leftovers.sh
PYTHONPATH="$PWD" bash tests/gateway/load40/leftovers.sh --counts
```

`--smoke` reduces the ledger and lane widths; it does **not** overflow the command caches. The full run seeds 15,896 SQLite sessions, 5,278 direct siblings in the shared chat, and 640 other chat ledgers. `setup.ledger` measures the first shared read, `setup.foreign` the first cross-chat index check with that ledger loaded. One sparse turn primes the remaining paths. All timings are process CPU milliseconds, including worker threads and the in-process device stand-in. File operations use the real shell backend through command preparation, then return synthetic responses instead of running a shell.

The warm `sparse` and `broad` cases run seven lanes with 12 existing traces each and one lane with 40,000 distinct traces, respectively. Half the stored commands launch background jobs and one in ten sets `GOCACHE=/cc`. Each models seven outputs: create files, list, list again after another sibling writes and the backend's GOCACHE changes, attempt a final answer, bulk delete, keep and finish. The first list must settle a missing path. A foreign chat newly holding one target must prevent deletion of both that file and its containing directory. `tool_ms_per_call` divides CPU in four registered tool dispatches per lane by **all seven** scripted outputs per lane. `gate_ms_per_call` counts the two stop checks separately. Neither includes the creation, background edits or lifecycle marks. These are synthetic stress cases, not estimates of live tool frequency.

Use `--counts` separately for per-visit shlex constructions, non-EOF tokens, cache hit/miss deltas, Python `os.stat` calls, `stat_paths` calls and path counts, and background-rewrite inputs. Missing counters have no observations. Never compare instrumented CPU with the timing run.

## Disk footprint replay

With the same environment, run `PYTHONPATH=/checkout/to/test bash tests/gateway/load40/leftovers.sh --footprint` (optionally add `--smoke`). This isolates one shared chat on its bound computer. The full fixture models 4,760 lanes, 374,826 top-level ledger records and 388,832 packed descendants. Of 171,641 live entries only 7,357 are visible to lane totals, including 2,505 directories. Worktree names, contents and owner distribution are synthetic. No production paths or file contents are used.

Each row reports worker thread CPU in milliseconds for `refresh` (excluding creation of synthetic device replies), separate lane summary CPU, and actual scripted path and batch counts. The cases are cold start, identical newly allocated ledger, nested append, lane finish, second-batch failure after adding 300 files, and retry. The device stand-in returns stat and allocation data; this does not time filesystem traversal, transport or ledger hydration. The test checks the published root total on success and the prior snapshot identity on failure. Do not equate a single case with CPU per phase close: outstanding workers can contribute CPU before they close.

## One-chat active acceptance (offline only)

Use the plugin bundle and isolated venv described above. Pass the actual device
source revision as the second argument and independently check the device files
in the bundle: the bundle installer supersedes that argument. Use a fresh home
for each run. This fixture intentionally consumes several GiB of RAM.

```sh
unset HERMES_HOME
ulimit -n 8192
export LOAD40_CPUS=17-24 LOAD40_BUNDLE=/path/to/export LOAD40_COMMUNITY=/path/to/community
bash tests/gateway/load40/run.sh /path/to/agent /path/to/talaria/plugin/device /path/to/venv \
  --plugins --live-providers --checkpoint --busy --big-parent --finished --picker \
  --coalesce --child-history --tool-mix --inbound --acceptance >run.json
python tests/gateway/load40/score.py run.json
```

`score.py` scores only full runs. Its `passes` is the acceptance result;
the raw report's legacy `passes` is the minute gate. A nonzero `run.sh` exit
is not a valid measurement. Use `--control-20` only for a sensitivity control:
keep the viewer and probe schedules fixed, halve active children at unchanged
per-lane cadence. The first 20 routes are 10 Codex, 8 OpenRouter, 2 Claude;
the full 40 are 21, 16, 3 respectively. All model and catalog responses are
synthetic in loopback. No native CLI or remote service is benchmarked.

After all first requests, stagger response ends over seconds 3..27 of each
30-second round. Measure 600 seconds after 120 seconds warmup. Count only live
conversation invocations with distinct native threads, matched to durable running
child identities of the one parent each second. The client verifies history,
provider identity, tool results and file contents. The score counts confirmed
terminal and inbound programmatic write batches in each 10-second bin; a batch
may contain multiple writes. The tool denominator is individual direct tool
calls, not model responses or nested calls. Nearest-rank p95 and the elapsed
mean must both be at most 200 mCPU with 40 throughout. Compare external busy
and system load, not just PID CPU, before inferring a product effect.

The application process also handles a real dirty put and plugin ranking
(`refresh=False`, no sweep) every 120 seconds and a nested append, footprint
refresh and lane rebuild every 15 seconds using the scripted stat/du protocol.
Those historical ledgers are separate from the active wave. The observation
thread's cost is included, including synthesizing stat replies. Phase deltas
use open-span publications at the measurement edges. Generation-2 pauses
can overlap phases; the recorded scope is the collecting thread only, and
`gc.get_count()` records collector counters, not heap cardinality. Warmup-only
worker and phase traces diagnose a picker timeout without extending its deadline.
